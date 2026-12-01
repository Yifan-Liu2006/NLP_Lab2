import argparse
import csv
import statistics
from collections import defaultdict
from pathlib import Path

from common import ROOT, canonical_sha256, read_json


METRICS = ("macro_precision", "macro_recall", "macro_f1", "accuracy", "weighted_f1")


def summarize(run_root, output):
    groups = defaultdict(list)
    for path in sorted(run_root.glob("*/metrics.json")):
        result = read_json(path)
        metadata = result["metadata"]
        evaluator_version = canonical_sha256(metadata["evaluator_sha256"])
        key = (metadata["data_version"], metadata["split"], metadata["model_id"], metadata["config_sha256"], evaluator_version)
        groups[key].append(result)
    if not groups:
        raise ValueError("没有找到 metrics.json，请先运行统一评测")
    for key, results in groups.items():
        seeds = [result["metadata"]["seed"] for result in results]
        if len(seeds) != len(set(seeds)):
            raise ValueError(f"同一配置包含重复种子，不应当作独立重复实验: {key[:4]}")
    fields = ["data_version", "split", "model_id", "config_sha256", "evaluator_sha256", "runs", "seeds", "run_ids"]
    fields.extend(field for metric in METRICS for field in (f"{metric}_mean", f"{metric}_std"))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8-sig", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=fields)
        writer.writeheader()
        for key, results in sorted(groups.items()):
            seeds = [result["metadata"]["seed"] for result in results]
            row = dict(zip(fields[:5], key))
            row.update(runs=len(results), seeds=";".join(map(str, seeds)),
                       run_ids=";".join(result["metadata"]["run_id"] for result in results))
            for metric in METRICS:
                values = [result["metrics"][metric] for result in results]
                row[f"{metric}_mean"] = statistics.mean(values)
                row[f"{metric}_std"] = statistics.stdev(values) if len(values) > 1 else ""
            writer.writerow(row)
    print(f"已汇总 {sum(map(len, groups.values()))} 次运行、{len(groups)} 组配置：{output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="按数据版本、集合、模型、配置和评测器版本汇总；标准差为样本标准差")
    parser.add_argument("--run-root", type=Path, default=ROOT / "results" / "runs")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "summary.csv")
    arguments = parser.parse_args()
    summarize(arguments.run_root, arguments.output)
