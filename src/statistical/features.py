"""A 端特征构造与筛选。

公共约束（docs/实验协议与分工.md 第 3 节）：

- 输入是 data/word_cache 的公共 jieba 分词缓存，已经是词列表；向量器不得再次分词、
  不得转小写、不得去除标点。
- 词表、IDF、低频过滤与特征选择只在训练集拟合，验证集和测试集只调用 transform。
- 候选特征 = 训练集上 min_df=2 建立的向量器词表。模型自己的特征选择会产生更小的词表，
  这是研究变量本身。
- 词频筛选按训练集 token 总频次降序，频次相同时按词字符串升序。
- 卡方筛选按分数降序，分数相同时按词字符串升序。
- 候选特征少于 K 时使用全部候选，并记录实际使用的特征数量。
"""

import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.special import xlogy
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.feature_selection import chi2


def identity(tokens):
    """返回输入的具名函数。预分词列表必须原样交给向量器。"""
    return tokens


# tokenizer/preprocessor/token_pattern/lowercase 四项共同保证“不再分词、不转小写”。
VECTORIZER_KWARGS = {
    "tokenizer": identity,
    "preprocessor": None,
    "token_pattern": None,
    "lowercase": False,
}


def read_token_rows(path):
    """读取分词缓存 JSONL（sample_id, tokens），保持文件顺序。"""
    rows = []
    with Path(path).open(encoding="utf-8") as source:
        for line in source:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def aligned_tokens(rows, token_rows, split):
    """校验分词缓存与公共数据逐行对齐，返回与 rows 同序的词列表。"""
    if len(rows) != len(token_rows):
        raise ValueError(
            f"{split} 分词缓存行数 {len(token_rows)} 与公共数据 {len(rows)} 不一致"
        )
    tokens = []
    for row, token_row in zip(rows, token_rows):
        if row["sample_id"] != token_row["sample_id"]:
            raise ValueError(
                f"{split} 分词缓存顺序与公共数据不一致: "
                f"{token_row['sample_id']} vs {row['sample_id']}"
            )
        tokens.append(token_row["tokens"])
    return tokens


def build_vectorizer(representation, min_df):
    """按表示类型建立向量器。参数固定，不含任何可调搜索项。"""
    if representation == "count":
        return CountVectorizer(min_df=min_df, dtype=np.float32, **VECTORIZER_KWARGS)
    if representation == "tfidf":
        return TfidfVectorizer(
            min_df=min_df,
            norm="l2",
            sublinear_tf=False,
            use_idf=True,
            smooth_idf=True,
            dtype=np.float32,
            **VECTORIZER_KWARGS,
        )
    raise ValueError(f"未知输入表示: {representation}")


def training_term_counts(token_lists, candidates):
    """统计候选词在训练子集上的 token 总频次，顺序与 candidates 一致。"""
    wanted = set(candidates.tolist())
    counter = Counter()
    for tokens in token_lists:
        counter.update(token for token in tokens if token in wanted)
    return np.array([counter.get(term, 0) for term in candidates], dtype=np.int64)


def training_document_frequencies(token_lists, candidates):
    """统计候选词出现在多少个训练文档中（文档频率，与 token 总频次不同）。"""
    wanted = set(candidates.tolist())
    counter = Counter()
    for tokens in token_lists:
        counter.update(set(tokens) & wanted)
    return np.array([counter.get(term, 0) for term in candidates], dtype=np.int64)


def binary_document_counts(matrix, labels):
    """Count document presence by class without densifying document-feature data."""
    if not sparse.issparse(matrix) or matrix.ndim != 2:
        raise ValueError("Expected a sparse document-feature matrix")
    labels = np.asarray(labels)
    if labels.ndim != 1 or len(labels) != matrix.shape[0] or not len(labels):
        raise ValueError("Expected one label per document and a nonempty training set")
    binary = matrix.tocsr(copy=True)
    if not np.isfinite(binary.data).all() or np.any(binary.data < 0):
        raise ValueError("Feature values must be finite and nonnegative")
    binary.sum_duplicates()
    binary.eliminate_zeros()
    binary.data = np.ones(binary.nnz, dtype=np.int64)
    classes, indices, class_sizes = np.unique(labels, return_inverse=True, return_counts=True)
    indicator = sparse.csr_matrix(
        (np.ones(len(labels), dtype=np.int64), (indices, np.arange(len(labels)))),
        shape=(len(classes), len(labels)))
    # Only the small class-by-feature matrix is dense (10 rows in this experiment).
    present = (indicator @ binary).toarray()
    return classes, class_sizes, present


def information_gain(matrix, labels):
    """I(1[term present]; class) in bits, including both presence and absence."""
    _, sizes, present = binary_document_counts(matrix, labels)
    total = int(sizes.sum())
    scores = np.zeros(matrix.shape[1], dtype=np.float64)
    for joint in (present, sizes[:, None] - present):
        marginal = joint.sum(axis=0)
        expected = sizes[:, None] * (marginal[None, :] / total)
        ratio = np.divide(joint, expected, out=np.ones_like(expected), where=expected > 0)
        scores += xlogy(joint / total, ratio).sum(axis=0) / np.log(2)
    return np.maximum(scores, 0.0)


def select_features(matrix, labels, terms, selection, feature_count, token_lists=None,
                    term_counts=None, doc_counts=None):
    """按协议给定的稳定排序规则选择特征列，返回（列索引, 说明）。

    selection=None 表示不筛选，使用全部候选特征。词频／文档频率筛选需要训练子集上的
    统计量：可直接传入已算好的数组，或由 token_lists 现场统计。
    """
    candidate_count = len(terms)
    if selection is None:
        return np.arange(candidate_count), {
            "selection": None,
            "candidate_features": candidate_count,
            "requested_feature_count": None,
            "actual_feature_count": candidate_count,
            "truncated": False,
        }

    if selection == "frequency":
        if term_counts is None:
            if token_lists is None:
                raise ValueError("词频筛选需要 token_lists 或 term_counts")
            term_counts = training_term_counts(token_lists, terms)
        # 主键：频次降序；次键：词字符串升序。np.lexsort 以最后一个键为主键。
        order = np.lexsort((terms, -np.asarray(term_counts, dtype=np.int64)))
    elif selection == "doc_freq":
        if doc_counts is None:
            if token_lists is None:
                raise ValueError("文档频率筛选需要 token_lists 或 doc_counts")
            doc_counts = training_document_frequencies(token_lists, terms)
        order = np.lexsort((terms, -np.asarray(doc_counts, dtype=np.int64)))
    elif selection == "chi2":
        scores, _ = chi2(matrix, labels)
        order = np.lexsort((terms, -np.asarray(scores, dtype=np.float64)))
    elif selection == "ig":
        scores = information_gain(matrix, labels)
        order = np.lexsort((terms, -scores))
    elif selection == "f_classif":
        from sklearn.feature_selection import f_classif
        scores = np.nan_to_num(np.asarray(f_classif(matrix, labels)[0], dtype=np.float64),
                               nan=-1.0, posinf=-1.0, neginf=-1.0)
        order = np.lexsort((terms, -scores))
    else:
        raise ValueError(f"未知特征筛选方法: {selection}")

    if feature_count is None:
        raise ValueError("筛选方法需要同时给出特征数量 K")
    k = int(feature_count)
    if k <= 0:
        raise ValueError(f"特征数量必须为正整数: {k}")
    selected = order[: min(k, candidate_count)]
    # 列按特征索引升序切分，便于复现与检查；不影响模型结果。
    selected = np.sort(selected)
    return selected, {
        "selection": selection,
        "candidate_features": candidate_count,
        "requested_feature_count": k,
        "actual_feature_count": int(selected.size),
        "truncated": bool(k > candidate_count),
    }
