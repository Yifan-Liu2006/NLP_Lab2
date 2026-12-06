"""A 端统计模型训练入口。

一条命令完成：校验公共数据与分词缓存版本 → 在训练集上建立向量器 → 按配置做特征筛选
→ 拟合 NB／DT → 输出验证集预测并保存模型 → 记录产物 → 调用公共评测器。
测试必须使用 run_statistical_matrix.py 的冻结清单和独立测试阶段，不重新训练。

预测文件严格遵循公共格式 ``sample_id,pred_label_id``，真实标签只由 evaluate.py 从公共数据读取。

示例::

    python scripts/train_statistical.py --config configs/statistical/nb_count_full.json --evaluate

矩阵批量运行请使用 ``scripts/run_statistical_matrix.py``；它把向量化结果缓存在同一进程内，
但调用的是与本文件完全相同的函数，结果与逐条运行一致。
"""

import argparse
import csv
import importlib.metadata
import json
import pickle
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from common import ROOT, canonical_sha256, file_sha256, read_json, read_rows, write_json

sys.path.insert(0, str(ROOT))

from src.statistical.features import (
    aligned_tokens,
    build_vectorizer,
    read_token_rows,
    select_features,
    training_document_frequencies,
    training_term_counts,
)
from src.statistical.models import build_classifier, model_key

SPLITS = ("train", "val", "test")


def verify_public_data(data_dir, word_dir):
    """按 evaluate.py 的同一规则校验数据版本与产物摘要。"""
    manifest = read_json(data_dir / "manifest.json")
    identity = {key: manifest[key] for key in
                ("protocol", "source_sha256", "implementation_sha256", "artifacts_sha256")}
    if canonical_sha256(identity) != manifest["data_version"]:
        raise ValueError("公共数据 manifest 内容与 data_version 不符")
    for name in ("train.jsonl", "val.jsonl", "test.jsonl", "label_mapping.json"):
        if file_sha256(data_dir / name) != manifest["artifacts_sha256"][name]:
            raise ValueError(f"公共数据文件已改变: {name}")
    if word_dir is None:
        return manifest, None
    word_manifest = read_json(word_dir / "manifest.json")
    word_identity = {key: value for key, value in word_manifest.items() if key != "word_cache_version"}
    if canonical_sha256(word_identity) != word_manifest["word_cache_version"]:
        raise ValueError("分词缓存 manifest 内容与 word_cache_version 不符")
    if word_manifest["source_data_version"] != manifest["data_version"]:
        raise ValueError("分词缓存与公共数据版本不匹配")
    return manifest, word_manifest


def load_subset(fraction, data_dir):
    """按固定训练子集过滤训练集样本 ID；fraction=1.0 返回 None 表示全量。"""
    if fraction is None or abs(float(fraction) - 1.0) < 1e-9:
        return None
    wanted = set()
    with (data_dir / "train_subsets.csv").open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            if abs(float(row["fraction"]) - float(fraction)) < 1e-9:
                wanted.add(row["sample_id"])
    if not wanted:
        raise ValueError(f"训练子集 {fraction} 为空")
    return wanted


def write_predictions(path, sample_ids, predictions):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as target:
        target.write("sample_id,pred_label_id\n")
        for sample_id, label in zip(sample_ids, predictions):
            target.write(f"{sample_id},{int(label)}\n")


def package_version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _load_inputs(data_dir, word_dir, fraction, shared, splits=("train", "val")):
    """读取公共数据与分词缓存；批量运行时复用同一份对象。"""
    key = ("inputs", str(data_dir), str(word_dir), float(fraction), tuple(splits))
    if shared is not None and key in shared:
        return shared[key]
    rows = {split: list(read_rows(data_dir / f"{split}.jsonl")) for split in splits}
    tokens = {split: aligned_tokens(rows[split], read_token_rows(word_dir / f"{split}.tokens.jsonl"),
                                    split) for split in splits}
    train_rows = rows["train"]
    train_tokens = tokens["train"]
    subset = load_subset(fraction, data_dir)
    if subset is not None:
        kept = [index for index, row in enumerate(train_rows) if row["sample_id"] in subset]
        train_rows = [train_rows[index] for index in kept]
        train_tokens = [train_tokens[index] for index in kept]
    payload = {"rows": rows, "tokens": tokens, "train_rows": train_rows,
               "train_tokens": train_tokens,
               "train_labels": np.array([row["label_id"] for row in train_rows], dtype=np.int64)}
    if shared is not None:
        shared[key] = payload
    return payload


def _vectorize(representation, min_df, fraction, inputs, shared):
    """建立（或复用）训练集矩阵。词表与 IDF 只在当前训练子集上拟合。"""
    key = ("matrix", representation, int(min_df), float(fraction))
    if shared is not None and key in shared:
        return shared[key]
    mark = time.perf_counter()
    vectorizer = build_vectorizer(representation, min_df)
    matrix = vectorizer.fit_transform(inputs["train_tokens"])
    elapsed = time.perf_counter() - mark
    terms = vectorizer.get_feature_names_out()
    payload = {"vectorizer": vectorizer, "matrix": matrix, "terms": terms, "seconds": elapsed}
    if shared is not None:
        shared[key] = payload
    return payload


def _frequency_counts(terms, fraction, inputs, shared):
    key = ("counts", int(len(terms)), float(fraction))
    if shared is not None and key in shared:
        return shared[key]
    counts = training_term_counts(inputs["train_tokens"], terms)
    if shared is not None:
        shared[key] = counts
    return counts


def _document_frequency_counts(terms, fraction, inputs, shared):
    key = ("doccounts", int(len(terms)), float(fraction))
    if shared is not None and key in shared:
        return shared[key]
    counts = training_document_frequencies(inputs["train_tokens"], terms)
    if shared is not None:
        shared[key] = counts
    return counts


def describe_importance(classifier, key, terms, selected, labels_present):
    """记录可解释性摘要：NB 的每类高权重词、DT 的整体重要特征。"""
    selected_terms = terms[selected]
    if key == "nb":
        # feature_log_prob_ 越大表示该类下该词的条件概率越高；用相对全类均值突出类别特征词。
        log_prob = classifier.feature_log_prob_
        centered = log_prob - log_prob.mean(axis=0, keepdims=True)
        result = {}
        for class_index, label_id in enumerate(classifier.classes_):
            order = np.argsort(-centered[class_index])[:15]
            result[str(int(label_id))] = [str(selected_terms[index]) for index in order]
        return {"kind": "naive_bayes_class_log_prob_centered_top15", "per_class_top_terms": result}
    if key == "dt":
        importance = np.asarray(classifier.feature_importances_)
        nonzero = int(np.count_nonzero(importance))
        order = np.argsort(-importance)[:20]
        return {"kind": "decision_tree_feature_importance_top20",
                "depth": int(classifier.get_depth()), "leaves": int(classifier.get_n_leaves()),
                "nonzero_importance_features": nonzero,
                "top_features": [{"term": str(selected_terms[index]),
                                  "importance": float(importance[index])} for index in order]}
    return {}


def run(config_path, data_dir, word_dir, predictions_dir, record_dir, seed, do_evaluate,
        run_root, splits=("val",), shared=None, selected_terms_dir=None, artifact_dir=None):
    if tuple(splits) != ("val",):
        raise ValueError("训练入口只允许 val；测试须先冻结配置，再加载保存的模型")
    started = time.perf_counter()
    config_path = Path(config_path).resolve()
    config = read_json(config_path)
    import re
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", config["model_id"]):
        raise ValueError("非法 model_id")
    artifact_dir = artifact_dir or ROOT / "artifacts" / "statistical"
    bundle_path = artifact_dir / f"{config['model_id']}_s{seed}.pkl"
    record_path = record_dir / f"{config['model_id']}.json"
    if (bundle_path.exists() or record_path.exists()
            or (predictions_dir / f"{config['model_id']}_val.csv").exists()
            or (run_root / f"{config['model_id']}_s{seed}_val").exists()):
        raise FileExistsError("训练产物已存在；请使用新的 --workspace 或输出目录，不覆盖历史运行")
    manifest, word_manifest = verify_public_data(data_dir, word_dir)
    if config.get("word_cache_version") != word_manifest["word_cache_version"]:
        raise ValueError("配置与分词缓存版本不一致")
    for split in ("train", "val"):
        name = f"{split}.tokens.jsonl"
        if file_sha256(word_dir / name) != word_manifest["artifacts_sha256"][name]:
            raise ValueError(f"分词缓存摘要不一致: {name}")
    key = model_key(config["model_family"])
    representation = config["representation"]
    min_df = int(config.get("min_df", 2))
    selection = config.get("feature_selection")
    feature_count = config.get("feature_count")
    fraction = float(config.get("training_fraction", 1.0))

    inputs = _load_inputs(data_dir, word_dir, fraction, shared)
    rows = inputs["rows"]
    train_labels = inputs["train_labels"]

    built = _vectorize(representation, min_df, fraction, inputs, shared)
    vectorizer, train_matrix, terms = built["vectorizer"], built["matrix"], built["terms"]
    candidate_features = int(terms.size)

    mark = time.perf_counter()
    term_counts = None
    doc_counts = None
    if selection == "frequency":
        term_counts = _frequency_counts(terms, fraction, inputs, shared)
    elif selection == "doc_freq":
        doc_counts = _document_frequency_counts(terms, fraction, inputs, shared)
    selected, selection_info = select_features(
        train_matrix, train_labels, terms, selection, feature_count,
        inputs["train_tokens"], term_counts, doc_counts)
    train_matrix = train_matrix[:, selected]
    select_seconds = time.perf_counter() - mark

    mark = time.perf_counter()
    classifier = build_classifier(key, config["hyperparameters"])
    classifier.fit(train_matrix, train_labels)
    fit_seconds = time.perf_counter() - mark

    model_bytes = len(pickle.dumps(classifier, protocol=4))
    prediction_files = {}
    for split in splits:
        mark = time.perf_counter()
        matrix = vectorizer.transform(inputs["tokens"][split])[:, selected]
        guess = classifier.predict(matrix)
        predict_seconds = time.perf_counter() - mark
        path = predictions_dir / f"{config['model_id']}_{split}.csv"
        write_predictions(path, [row["sample_id"] for row in rows[split]], guess)
        prediction_files[split] = {"path": str(path.relative_to(ROOT)), "sha256": file_sha256(path),
                                   "rows": int(len(guess)), "predict_seconds": predict_seconds}

    importance = describe_importance(classifier, key, terms, selected, train_labels)
    record = {
        "model_id": config["model_id"],
        "experiment_id": config.get("experiment_id"),
        "config": str(Path(config_path).relative_to(ROOT)),
        "config_sha256": canonical_sha256(config),
        "data_version": manifest["data_version"],
        "word_cache_version": None if word_manifest is None else word_manifest["word_cache_version"],
        "training_fraction": fraction,
        "training_samples": int(len(inputs["train_rows"])),
        "split_samples": {split: int(len(rows[split])) for split in rows},
        "candidate_features": candidate_features,
        "selection": selection_info,
        "selected_terms_sha256": __import__("hashlib").sha256(
            "\n".join(terms[selected]).encode("utf-8")).hexdigest(),
        "model_bytes": model_bytes,
        "timings": {"vectorize_seconds": built["seconds"], "select_seconds": select_seconds,
                    "fit_seconds": fit_seconds,
                    **{f"predict_{split}_seconds": value["predict_seconds"]
                       for split, value in prediction_files.items()}},
        "total_seconds": time.perf_counter() - started,
        "importance": importance,
        "predictions": prediction_files,
        "seed": seed,
        "python_version": platform.python_version(),
        "package_versions": {name: package_version(name)
                             for name in ("numpy", "scipy", "scikit-learn", "jieba")},
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "command": sys.argv,
    }
    artifact_dir.mkdir(parents=True, exist_ok=True)
    bundle = {
        "config_sha256": record["config_sha256"],
        "data_version": record["data_version"],
        "word_cache_version": record["word_cache_version"],
        "seed": seed, "vectorizer": vectorizer, "selected": selected,
        "classifier": classifier,
    }
    with bundle_path.open("xb") as target:
        pickle.dump(bundle, target, protocol=4)
    record["model_artifact"] = str(bundle_path.relative_to(ROOT))
    record["model_artifact_sha256"] = file_sha256(bundle_path)
    record["evaluation_policy"] = "validation_only; frozen-artifact test in separate stage"
    record_dir.mkdir(parents=True, exist_ok=True)
    write_json(record_path, record)

    if config.get("record_selected_terms") and selected_terms_dir is not None:
        selected_terms_dir.mkdir(parents=True, exist_ok=True)
        write_json(selected_terms_dir / f"{config['model_id']}.json", {
            "model_id": config["model_id"],
            "selection": selection_info,
            "terms": [str(term) for term in terms[selected]],
        })

    print(json.dumps({name: record[name] for name in
                      ("model_id", "training_samples", "candidate_features", "selection",
                       "timings", "total_seconds")}, ensure_ascii=False), flush=True)
    print(json.dumps({name: record[name] for name in ("importance",)}, ensure_ascii=False)[:800],
          flush=True)

    if do_evaluate:
        evaluate_splits(config, prediction_files, data_dir, config_path, run_root, seed, splits,
                        predictions_dir)
    return record


def predict_saved(config_path, artifact_path, expected_sha256, data_dir, word_dir,
                  predictions_dir, run_root, seed):
    """只加载本机可信训练产物；冻结清单的摘要校验不能替代 pickle 来源信任。"""
    config = read_json(config_path)
    manifest, word_manifest = verify_public_data(data_dir, word_dir)
    if file_sha256(artifact_path) != expected_sha256:
        raise ValueError("冻结后的模型产物已改变")
    output = run_root / f"{config['model_id']}_s{seed}_test"
    path = predictions_dir / f"{config['model_id']}_test.csv"
    if output.exists() or path.exists():
        raise FileExistsError("测试产物已存在，拒绝覆盖")
    with Path(artifact_path).open("rb") as source:
        bundle = pickle.load(source)
    expected = {"config_sha256": canonical_sha256(config), "data_version": manifest["data_version"],
                "word_cache_version": word_manifest["word_cache_version"], "seed": seed}
    if any(bundle.get(key) != value for key, value in expected.items()):
        raise ValueError("模型与冻结配置、数据、词表或种子不一致")
    if config.get("word_cache_version") != word_manifest["word_cache_version"]:
        raise ValueError("配置与分词缓存版本不一致")
    if file_sha256(word_dir / "test.tokens.jsonl") != word_manifest["artifacts_sha256"]["test.tokens.jsonl"]:
        raise ValueError("测试分词缓存摘要不一致")
    rows = list(read_rows(data_dir / "test.jsonl"))
    tokens = aligned_tokens(rows, read_token_rows(word_dir / "test.tokens.jsonl"), "test")
    matrix = bundle["vectorizer"].transform(tokens)[:, bundle["selected"]]
    guess = bundle["classifier"].predict(matrix)
    write_predictions(path, [row["sample_id"] for row in rows], guess)
    files = {"test": {"path": str(path.relative_to(ROOT)), "sha256": file_sha256(path)}}
    evaluate_splits(config, files, data_dir, config_path, run_root, seed, ("test",), predictions_dir)


def evaluate_splits(config, prediction_files, data_dir, config_path, run_root, seed, splits,
                    predictions_dir):
    """调用公共评测器，输出到 results/runs/<run_id>/。"""
    from evaluate import evaluate
    for split in splits:
        run_id = f"{config['model_id']}_s{seed}_{split}"
        arguments = argparse.Namespace(
            data_dir=data_dir, split=split,
            predictions=ROOT / prediction_files[split]["path"],
            run_id=run_id, model_id=config["model_id"], seed=seed,
            run_config=Path(config_path), output_root=run_root,
        )
        evaluate(arguments)


def main():
    parser = argparse.ArgumentParser(description="A 端统计模型：NB／DT 训练与公共评测")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--word-dir", type=Path, default=ROOT / "data" / "word_cache")
    parser.add_argument("--predictions-dir", type=Path, default=ROOT / "results" / "predictions")
    parser.add_argument("--record-dir", type=Path, default=ROOT / "results" / "statistical_runs")
    parser.add_argument("--selected-terms-dir", type=Path,
                        default=ROOT / "results" / "feature_selection")
    parser.add_argument("--run-root", type=Path, default=ROOT / "results" / "runs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--splits", default="val", choices=("val",))
    parser.add_argument("--evaluate", action="store_true")
    arguments = parser.parse_args()
    run(arguments.config, arguments.data_dir, arguments.word_dir, arguments.predictions_dir,
        arguments.record_dir, arguments.seed, arguments.evaluate, arguments.run_root,
        tuple(part.strip() for part in arguments.splits.split(",") if part.strip()),
        selected_terms_dir=arguments.selected_terms_dir)


if __name__ == "__main__":
    main()
