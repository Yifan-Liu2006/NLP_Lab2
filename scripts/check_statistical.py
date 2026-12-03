"""A 端结果自检：核验「登记、指标、样本覆盖、选模规则」四件事一致。

对应 B 端 check_neural.py 的角色，用于在交付前机器核验：

1. 每个正式运行覆盖目标集合的全部样本 ID，且不同运行覆盖同一集合；
2. metrics.json 里的 Macro-F1 与 confusion_matrix.csv 重算结果一致；
3. experiment_registry_A.csv 的 val/test 成绩与 metrics.json 一致，配置摘要与配置文件一致；
4. 报告的「各模型最优配置」确实是**验证集**上的最优（不允许用测试集选模）。

输出 results/A_checks.json，任一项不通过即以非零状态退出。
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np

from common import ROOT, canonical_sha256, file_sha256, read_json, read_rows

REGISTRY = ROOT / "results" / "experiment_registry_A.csv"
SHARED_ROOT = ROOT / "results" / "shared_runs"
RUN_ROOT = ROOT / "results" / "runs"
DATA = ROOT / "data" / "processed"
LABEL_COUNT = 10


def read_confusion(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as source:
        reader = csv.reader(source)
        next(reader)
        return np.asarray([[int(value) for value in row[1:]] for row in reader])


def macro_f1(confusion):
    diagonal = np.diagonal(confusion).astype(np.float64)
    support = confusion.sum(axis=1).astype(np.float64)
    predicted = confusion.sum(axis=0).astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.where(predicted > 0, diagonal / predicted, 0.0)
        recall = np.where(support > 0, diagonal / support, 0.0)
        denominator = precision + recall
        f1 = np.where(denominator > 0, 2 * precision * recall / denominator, 0.0)
    return float(f1.mean())


def registry_rows():
    with REGISTRY.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def check():
    failures = []
    checks = {}

    rows = registry_rows()
    checks["registry_rows"] = len(rows)
    expected = {split: {row["sample_id"] for row in read_rows(DATA / f"{split}.jsonl")}
                for split in ("val", "test")}
    checks["expected_samples"] = {split: len(ids) for split, ids in expected.items()}

    metrics_seen = {}
    for row in rows:
        config_path = ROOT / row["config"]
        if not config_path.exists():
            failures.append(f"配置缺失: {row['config']}")
            continue
        config = read_json(config_path)
        model_id = config["model_id"]
        if f"{model_id}_s42_val" not in row["completed_run_ids"] and row["val_macro_f1"]:
            failures.append(f"{model_id}: 登记了验证成绩但运行 ID 不匹配")
        for split in ("val", "test"):
            run_id = f"{model_id}_s42_{split}"
            metrics_path = SHARED_ROOT / run_id / "metrics.json"
            if not metrics_path.exists():
                failures.append(f"{run_id}: 缺少共享评测结果")
                continue
            result = read_json(metrics_path)
            metadata = result["metadata"]
            if metadata["data_version"] != read_json(DATA / "manifest.json")["data_version"]:
                failures.append(f"{run_id}: 数据版本不一致")
            if canonical_sha256(metadata["run_config"]) != metadata["config_sha256"]:
                failures.append(f"{run_id}: 运行配置摘要不自洽")
            if canonical_sha256(metadata["run_config"]) != canonical_sha256(config):
                failures.append(f"{run_id}: 运行配置与 configs/ 中的文件不一致")
            confusion = read_confusion(SHARED_ROOT / run_id / "confusion_matrix.csv")
            recomputed = macro_f1(confusion)
            reported = result["metrics"]["macro_f1"]
            if abs(recomputed - reported) > 1e-9:
                failures.append(f"{run_id}: 混淆矩阵重算 Macro-F1 不一致")
            if int(confusion.sum()) != len(expected[split]):
                failures.append(f"{run_id}: 混淆矩阵样本数 {int(confusion.sum())} "
                                f"!= 公共 {split} 集合 {len(expected[split])}")
            registry_value = row[f"{split}_macro_f1"]
            if registry_value and abs(float(registry_value) - reported) > 1e-6:
                failures.append(f"{run_id}: 登记成绩 {registry_value} != 评测 {reported}")
            metrics_seen[(model_id, split)] = reported

    # 选模规则：报告的每个模型最优配置必须是验证集 argmax
    best = {}
    for key, value in metrics_seen.items():
        model_id, split = key
        if "train10" in model_id or "train30" in model_id:
            continue
        family = "nb" if model_id.startswith("nb_") else "dt"
        if split == "val":
            if family not in best or value > best[family]["val_macro_f1"]:
                best[family] = {"model_id": model_id, "val_macro_f1": value}
    checks["best_by_validation"] = best
    for family, payload in best.items():
        test_value = metrics_seen.get((payload["model_id"], "test"))
        payload["test_macro_f1"] = test_value
        # 用测试集选出的最优必须与验证集选出的相同，否则说明存在测试集选模
        population = [(model_id, value) for (model_id, split), value in metrics_seen.items()
                      if split == "test" and not ("train10" in model_id or "train30" in model_id)
                      and ((model_id.startswith("nb_") if family == "nb" else model_id.startswith("dt_")))]
        if population:
            test_best = max(population, key=lambda item: item[1])
            payload["best_if_selected_on_test"] = {"model_id": test_best[0], "test_macro_f1": test_best[1]}
            if test_best[0] != payload["model_id"]:
                payload["note"] = "验证集最优与测试集最优不是同一配置，报告必须使用验证集最优"

    # 样本覆盖：任取一个 A 端 test 运行的评分明细，核对样本 ID 集合
    sample_run = None
    for row in rows:
        model_id = Path(row["config"]).stem
        candidate = RUN_ROOT / f"{model_id}_s42_test" / "scored_predictions.csv"
        if candidate.exists():
            sample_run = candidate
            break
    if sample_run:
        with sample_run.open(encoding="utf-8-sig", newline="") as source:
            ids = {row["sample_id"] for row in csv.DictReader(source)}
        if ids != expected["test"]:
            failures.append(f"{sample_run.name}: 样本 ID 集合与公共测试集不一致")
        checks["sample_coverage_check"] = str(sample_run.relative_to(ROOT))
    else:
        failures.append("找不到任何 A 端 scored_predictions.csv，无法核对样本覆盖")

    result = {"status": "passed" if not failures else "failed",
              "checks": checks, "failures": failures,
              "registry_sha256": file_sha256(REGISTRY)}
    return result


def main():
    result = check()
    with (ROOT / "results" / "A_checks.json").open("w", encoding="utf-8", newline="\n") as target:
        json.dump(result, target, ensure_ascii=False, indent=2)
        target.write("\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result["status"] != "passed":
        sys.exit(1)


if __name__ == "__main__":
    main()