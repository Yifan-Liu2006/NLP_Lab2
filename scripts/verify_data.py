import argparse
import csv
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

from common import ROOT, canonical_sha256, compact_text, file_sha256, normalize_text, read_json, read_rows, write_json


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(data_dir, word_dir=None):
    manifest = read_json(data_dir / "manifest.json")
    identity = {key: manifest[key] for key in ("protocol", "source_sha256", "implementation_sha256", "artifacts_sha256")}
    require(canonical_sha256(identity) == manifest["data_version"], "数据版本摘要不一致")
    require(manifest["protocol"] == read_json(ROOT / "protocol.json"), "当前协议与生成数据时的协议不同")
    for name, expected in manifest["artifacts_sha256"].items():
        require(file_sha256(data_dir / name) == expected, f"数据文件摘要不一致: {name}")
    for name, expected in manifest["source_sha256"].items():
        require(file_sha256(ROOT / manifest["protocol"]["source_dir"] / name) == expected, f"原始文件已改变: {name}")
    for name, expected in manifest["implementation_sha256"].items():
        require(file_sha256(ROOT / "scripts" / name) == expected, f"处理代码已改变: {name}")
    labels = manifest["protocol"]["labels"]
    mapping = read_json(data_dir / "label_mapping.json")
    require(mapping["label_to_id"] == {label: index for index, label in enumerate(labels)}, "标签映射不一致")
    hashes = set()
    ids = set()
    split_rows = {}
    for split in ("train", "val", "test"):
        members = list(read_rows(data_dir / f"{split}.jsonl"))
        require(bool(members), f"集合为空: {split}")
        for row in members:
            require(row["sample_id"] not in ids, "样本 ID 重复或跨集合重叠")
            ids.add(row["sample_id"])
            require(row["split"] == split, "样本集合归属错误")
            require(row["sample_id"] == f"{split}-{row['source_line']:06d}", "样本 ID 与原始行号不匹配")
            require(labels[row["label_id"]] == row["label"], "标签名称与 ID 不一致")
            require(row["text"] and normalize_text(row["text"]) == row["text"], "规范化不幂等或文本为空")
            require(len(row["text"]) == row["char_length"], "文本长度记录错误")
            digest = hashlib.sha256(compact_text(row["text"]).encode("utf-8")).hexdigest()
            require(digest == row["text_sha256"], "文本内容摘要不匹配")
            require(digest not in hashes, "存在规范化后完全重复文本")
            hashes.add(digest)
        split_rows[split] = members
    with (data_dir / "removed_samples.csv").open(encoding="utf-8-sig", newline="") as source:
        removed = list(csv.DictReader(source))
    for row in removed:
        require(row["sample_id"] not in ids, "被移除样本仍出现在公共数据中")
        if row["kept_sample_id"]:
            require(row["kept_sample_id"] in ids, "去重保留样本不存在")
    with (data_dir / "near_duplicate_matches.csv").open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            require(not (row["left_id"] in ids and row["right_id"] in ids), "已识别近重复对仍被同时保留")
    train_ids = {row["sample_id"] for row in split_rows["train"]}
    train_labels = {row["sample_id"]: row["label_id"] for row in split_rows["train"]}
    subsets = defaultdict(set)
    with (data_dir / "train_subsets.csv").open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            fraction, sample_id = float(row["fraction"]), row["sample_id"]
            require(sample_id in train_ids, "训练子集包含验证集或测试集样本")
            require(sample_id not in subsets[fraction], "同一子集中样本重复")
            require(train_labels[sample_id] == int(row["label_id"]), "子集标签不一致")
            subsets[fraction].add(sample_id)
    fractions = sorted(manifest["protocol"]["training_fractions"])
    require(set(subsets) == set(fractions), "训练子集比例不完整")
    for smaller, larger in zip(fractions, fractions[1:]):
        require(subsets[smaller] <= subsets[larger], "训练子集没有嵌套")
    require(subsets[1.0] == train_ids, "100% 子集与完整训练集不同")
    train_counts = Counter(train_labels.values())
    for fraction, members in subsets.items():
        actual = Counter(train_labels[sample_id] for sample_id in members)
        require(actual == Counter({label: max(1, int(count * fraction)) for label, count in train_counts.items()}),
                f"训练子集未按类别分层: {fraction}")
    result = {"data_version": manifest["data_version"], "status": "passed",
              "split_counts": {split: len(members) for split, members in split_rows.items()},
              "subset_counts": {str(fraction): len(members) for fraction, members in subsets.items()},
              "exact_duplicate_check": "passed",
              "identified_near_duplicate_check": "passed",
              "near_duplicate_exhaustiveness": "heuristic; not exhaustive"}
    if word_dir is not None:
        word_manifest = read_json(word_dir / "manifest.json")
        word_identity = {key: value for key, value in word_manifest.items() if key != "word_cache_version"}
        require(canonical_sha256(word_identity) == word_manifest["word_cache_version"], "分词缓存版本摘要不符")
        require(word_manifest["source_data_version"] == manifest["data_version"], "分词缓存的数据版本不符")
        for name, expected in word_manifest["artifacts_sha256"].items():
            require(file_sha256(word_dir / name) == expected, f"分词文件摘要不符: {name}")
        counts = Counter()
        for split, members in split_rows.items():
            token_rows = read_rows(word_dir / f"{split}.tokens.jsonl")
            for row in members:
                token_row = next(token_rows, None)
                require(token_row is not None and token_row["sample_id"] == row["sample_id"], "分词缓存 ID 或顺序不一致")
                require(bool(token_row["tokens"]) and all(token.strip() for token in token_row["tokens"]), "存在空 token")
                require(compact_text("".join(token_row["tokens"])) == compact_text(row["text"]), "分词遗漏或改变字符")
                if split == "train":
                    counts.update(token_row["tokens"])
            require(next(token_rows, None) is None, "分词缓存存在多余样本")
        settings = manifest["protocol"]["word_tokenization"]
        words = [word for word, count in sorted(counts.items(), key=lambda item: (-item[1], item[0]))
                 if count >= settings["neural_min_count"] and word not in ("[PAD]", "[UNK]")]
        words = words[:settings["neural_max_words"]]
        expected = {"[PAD]": 0, "[UNK]": 1, **{word: index + 2 for index, word in enumerate(words)}}
        vocabulary = read_json(word_dir / "neural_word_vocab.json")
        require(vocabulary["word_to_id"] == expected, "神经网络词表不是仅由训练集按规则建立")
        require(vocabulary["train_frequency"] == {word: counts[word] for word in words}, "词频记录不一致")
        result["word_cache_version"] = word_manifest["word_cache_version"]
        result["train_only_vocabulary_check"] = "passed"
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="检查公共数据完整性、去重、标签、训练子集和分词缓存")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--word-dir", type=Path)
    parser.add_argument("--report", type=Path, default=ROOT / "results" / "verification.json")
    arguments = parser.parse_args()
    result = verify(arguments.data_dir, arguments.word_dir)
    arguments.report.parent.mkdir(parents=True, exist_ok=True)
    write_json(arguments.report, result)
    print(result)
