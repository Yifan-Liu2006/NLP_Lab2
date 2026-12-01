import argparse
import csv
import hashlib
import itertools
import json
import random
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

from common import ROOT, canonical_sha256, compact_text, file_sha256, length_statistics
from common import normalize_text, read_json, write_json


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def prepare(source_dir, output_dir, protocol_path):
    protocol = read_json(protocol_path)
    if protocol["protocol_version"] != "1.0":
        raise ValueError("不支持的协议版本")
    if protocol["normalization"] != "NFKC; remove U+200B/U+FEFF; collapse whitespace; strip":
        raise ValueError("修改规范化方法时必须同步更新代码和协议版本")
    if protocol["split_policy"] != "preserve_source_membership":
        raise ValueError("仅支持保留原始集合归属")
    output_dir.mkdir(parents=True, exist_ok=True)
    label_to_id = {label: index for index, label in enumerate(protocol["labels"])}
    if len(label_to_id) != len(protocol["labels"]):
        raise ValueError("标签列表包含重复项")
    rows = []
    invalid = []
    source_hashes = {}
    raw_counts = {}
    raw_lengths = {}
    for split in ("train", "val", "test"):
        path = source_dir / f"cnews.{split}.txt"
        source_hashes[path.name] = file_sha256(path)
        counts = Counter()
        lengths = []
        with path.open(encoding="utf-8-sig", errors="strict") as source:
            for line_number, line in enumerate(source, 1):
                sample_id = f"{split}-{line_number:06d}"
                label, separator, raw_text = line.rstrip("\r\n").partition("\t")
                if not separator:
                    invalid.append({"sample_id": sample_id, "reason": "missing_tab"})
                    continue
                if label not in label_to_id:
                    raise ValueError(f"{path.name}:{line_number} 未登记标签 {label!r}")
                counts[label] += 1
                lengths.append(len(raw_text))
                text = normalize_text(raw_text)
                if not text:
                    invalid.append({"sample_id": sample_id, "reason": "empty_text"})
                    continue
                compact = compact_text(text)
                rows.append({"sample_id": sample_id, "split": split, "source_line": line_number,
                             "text": text, "label": label, "label_id": label_to_id[label],
                             "char_length": len(text), "raw_char_length": len(raw_text),
                             "text_sha256": hashlib.sha256(compact.encode("utf-8")).hexdigest()})
        raw_counts[split] = dict(counts)
        raw_lengths[split] = length_statistics(lengths)
    vocabulary_path = source_dir / "cnews.vocab.txt"
    if vocabulary_path.exists():
        source_hashes[vocabulary_path.name] = file_sha256(vocabulary_path)
    parents = list(range(len(rows)))

    def find_root(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def union(left, right):
        left_root, right_root = find_root(left), find_root(right)
        if left_root != right_root:
            parents[max(left_root, right_root)] = min(left_root, right_root)

    priority = {split: index for index, split in enumerate(protocol["dedup_priority"])}
    if set(priority) != {"train", "val", "test"}:
        raise ValueError("去重优先级必须包含三个集合")

    def preference(index):
        row = rows[index]
        return priority[row["split"]], row["source_line"]

    exact_groups = defaultdict(list)
    for index, row in enumerate(rows):
        exact_groups[row["text_sha256"]].append(index)
    representatives = []
    for members in exact_groups.values():
        representatives.append(min(members, key=preference))
        for index in members[1:]:
            union(members[0], index)
    exact_duplicate_groups = sum(len(members) > 1 for members in exact_groups.values())
    exact_cross_split_groups = sum(len({rows[index]["split"] for index in members}) > 1
                                   for members in exact_groups.values())
    settings = protocol["near_duplicate"]
    near_matches = []
    candidates = set()
    if settings["enabled"]:
        if settings["anchors"] != ["prefix", "middle", "suffix"]:
            raise ValueError("不支持的近重复候选规则")
        anchors = defaultdict(list)
        width = settings["anchor_characters"]
        for index in representatives:
            text = compact_text(rows[index]["text"])
            if len(text) < settings["minimum_compact_characters"]:
                continue
            fragments = {text[:width], text[-width:], text[len(text) // 2:len(text) // 2 + width]}
            for fragment in fragments:
                anchors[fragment].append(index)
        for members in anchors.values():
            for left, right in itertools.combinations(members, 2):
                candidates.add((min(left, right), max(left, right)))

        @lru_cache(maxsize=512)
        def shingles(index):
            text = compact_text(rows[index]["text"])
            size = settings["character_ngram"]
            return frozenset(text[position:position + size] for position in range(len(text) - size + 1))

        threshold = settings["minimum_jaccard"]
        if not 0 < threshold <= 1:
            raise ValueError("近重复阈值必须位于 (0, 1]")
        for left, right in sorted(candidates):
            left_shingles, right_shingles = shingles(left), shingles(right)
            if min(len(left_shingles), len(right_shingles)) < threshold * max(len(left_shingles), len(right_shingles)):
                continue
            intersection = len(left_shingles & right_shingles)
            similarity = intersection / (len(left_shingles) + len(right_shingles) - intersection)
            if similarity >= threshold:
                union(left, right)
                near_matches.append({"left_id": rows[left]["sample_id"], "right_id": rows[right]["sample_id"],
                                     "left_split": rows[left]["split"], "right_split": rows[right]["split"],
                                     "jaccard": similarity})
        shingles.cache_clear()
    groups = defaultdict(list)
    for index in range(len(rows)):
        groups[find_root(index)].append(index)
    kept = {split: [] for split in ("train", "val", "test")}
    audit = []
    conflict_groups = 0
    for members in groups.values():
        conflict = len({rows[index]["label_id"] for index in members}) > 1
        if conflict:
            conflict_groups += 1
            keeper = None
        else:
            keeper = min(members, key=preference)
            kept[rows[keeper]["split"]].append(rows[keeper])
        for index in members:
            if index == keeper:
                continue
            row = rows[index]
            if conflict:
                reason = "label_conflict"
            elif row["text_sha256"] == rows[keeper]["text_sha256"]:
                reason = "exact_duplicate"
            else:
                reason = "near_duplicate_component"
            audit.append({"sample_id": row["sample_id"], "split": row["split"], "label": row["label"],
                          "reason": reason, "kept_sample_id": rows[keeper]["sample_id"] if keeper is not None else "",
                          "component_id": rows[min(members)]["sample_id"]})
    for split, members in kept.items():
        members.sort(key=lambda row: row["source_line"])
        if {row["label"] for row in members} != set(protocol["labels"]):
            raise ValueError(f"清洗后 {split} 缺失类别")
        with (output_dir / f"{split}.jsonl").open("w", encoding="utf-8", newline="\n") as target:
            for row in members:
                target.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    mapping = {"label_to_id": label_to_id, "id_to_label": {str(index): label for label, index in label_to_id.items()}}
    write_json(output_dir / "label_mapping.json", mapping)
    write_csv(output_dir / "removed_samples.csv",
              ["sample_id", "split", "label", "reason", "kept_sample_id", "component_id"], audit)
    write_csv(output_dir / "invalid_samples.csv", ["sample_id", "reason"], invalid)
    write_csv(output_dir / "near_duplicate_matches.csv",
              ["left_id", "right_id", "left_split", "right_split", "jaccard"], near_matches)
    shuffled = {}
    for label_id in range(len(label_to_id)):
        members = [row["sample_id"] for row in kept["train"] if row["label_id"] == label_id]
        random.Random(protocol["subset_seed"] + label_id).shuffle(members)
        shuffled[label_id] = members
    subset_rows = []
    for fraction in protocol["training_fractions"]:
        if not 0 < fraction <= 1:
            raise ValueError("训练子集比例必须位于 (0, 1]")
        for label_id, members in shuffled.items():
            for sample_id in members[:max(1, int(len(members) * fraction))]:
                subset_rows.append({"fraction": fraction, "sample_id": sample_id, "label_id": label_id})
    write_csv(output_dir / "train_subsets.csv", ["fraction", "sample_id", "label_id"], subset_rows)
    report = {
        "raw_counts": raw_counts, "raw_lengths": raw_lengths,
        "processed_counts": {split: dict(Counter(row["label"] for row in members)) for split, members in kept.items()},
        "processed_lengths": {split: length_statistics([row["char_length"] for row in members]) for split, members in kept.items()},
        "invalid_rows": len(invalid), "removed_rows": len(audit), "conflicting_components": conflict_groups,
        "removal_reasons": dict(Counter(row["reason"] for row in audit)),
        "removed_by_split": dict(Counter(row["split"] for row in audit)),
        "exact_duplicate_groups": exact_duplicate_groups, "exact_cross_split_groups": exact_cross_split_groups,
        "near_candidate_pairs": len(candidates), "verified_near_pairs": len(near_matches),
        "near_cross_split_pairs": sum(row["left_split"] != row["right_split"] for row in near_matches),
        "near_duplicate_limit": "启发式候选召回，不保证发现所有近重复；以固定锚点召回并用字符5-gram集合Jaccard验证。连通分量去重存在传递性。",
    }
    write_json(output_dir / "data_report.json", report)
    artifact_names = ["train.jsonl", "val.jsonl", "test.jsonl", "label_mapping.json", "removed_samples.csv",
                      "invalid_samples.csv", "near_duplicate_matches.csv", "train_subsets.csv", "data_report.json"]
    artifacts = {name: file_sha256(output_dir / name) for name in artifact_names}
    implementation_hashes = {name: file_sha256(ROOT / "scripts" / name) for name in ("prepare_data.py", "common.py")}
    identity = {"protocol": protocol, "source_sha256": source_hashes, "implementation_sha256": implementation_hashes,
                "artifacts_sha256": artifacts}
    manifest = {**identity, "data_version": canonical_sha256(identity)}
    write_json(output_dir / "manifest.json", manifest)
    print(json.dumps({"data_version": manifest["data_version"],
                      "counts": {split: len(members) for split, members in kept.items()},
                      "removed": len(audit), "invalid": len(invalid),
                      "verified_near_pairs": len(near_matches)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="生成双方共用的清洗数据、标签、子集及审计文件")
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--protocol", type=Path, default=ROOT / "protocol.json")
    arguments = parser.parse_args()
    configuration = read_json(arguments.protocol)
    prepare(arguments.source or ROOT / configuration["source_dir"], arguments.output, arguments.protocol)
