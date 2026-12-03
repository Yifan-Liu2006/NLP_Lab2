"""导入并核验 B 端测试集逐样本预测，供跨家族 McNemar 与错误分析使用。

流程（任一检查失败即退出，不做任何复制）：

1. 核对 `SHA256SUMS.csv` 与实际文件摘要；
2. 逐组核对 `scored_predictions.csv` 的样本 ID 唯一性、覆盖度、真实标签是否与公共测试集一致；
3. 用 scored_predictions 重算 Macro-F1／Accuracy，与 B 提供的 metrics.json、以及本项目已提交的
   `results/shared_runs/` 聚合结果三方比对；
4. 通过后复制到 `results/runs/<run_id>/`（该目录被 .gitignore 排除，只作本机分析用），
   并写出 `results/A_b_prediction_checks.json` 作为核验记录。

用法::

    python scripts/import_b_predictions.py --source "D:/自然语言处理实验/实验二/_B_pred_staging/B_test_predictions_for_A"
"""

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

import numpy as np

from common import ROOT, classification_metrics, file_sha256, read_json, read_rows, write_json

RUN_ROOT = ROOT / "results" / "runs"
SHARED_ROOT = ROOT / "results" / "shared_runs"
DATA = ROOT / "data" / "processed"
LABEL_COUNT = 10


def read_manifest(source):
    path = source / "SHA256SUMS.csv"
    if not path.exists():
        return {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = {name.lower() for name in (reader.fieldnames or [])}
        key_path = next((name for name in ("path", "file", "relative_path") if name in fields), None)
        key_hash = next((name for name in ("sha256", "hash", "digest") if name in fields), None)
        if key_path is None or key_hash is None:
            return {}
        entries = {}
        for row in reader:
            entries[row[key_path].replace("\\", "/").strip("/")] = row[key_hash].strip().lower()
        return entries


def scores_from_predictions(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        expected = ["sample_id", "true_label_id", "pred_label_id", "correct", "char_length"]
        if reader.fieldnames != expected:
            raise ValueError(f"{path.name} 表头不符合约定: {reader.fieldnames}")
        truth, guess = [], []
        seen = set()
        for row in reader:
            sample_id = row["sample_id"]
            if sample_id in seen:
                raise ValueError(f"{path}: 重复样本 ID {sample_id}")
            seen.add(sample_id)
            truth.append(int(row["true_label_id"]))
            guess.append(int(row["pred_label_id"]))
    return seen, truth, guess


def check_group(directory, expected_ids, expected_truth, failures):
    scored = directory / "scored_predictions.csv"
    if not scored.exists():
        failures.append(f"{directory.name}: 缺少 scored_predictions.csv")
        return None
    ids, truth, guess = scores_from_predictions(scored)
    if ids != expected_ids:
        failures.append(f"{directory.name}: 样本 ID 集合与公共测试集不一致"
                        f"（多 {len(ids - expected_ids)}，少 {len(expected_ids - ids)}）")
    if truth != expected_truth:
        failures.append(f"{directory.name}: 真实标签与公共测试集不一致")
    metrics = classification_metrics(truth, guess, LABEL_COUNT)
    provided = read_json(directory / "metrics.json")["metrics"]
    shared_path = SHARED_ROOT / directory.name / "metrics.json"
    shared = read_json(shared_path)["metrics"] if shared_path.exists() else None
    for name in ("macro_f1", "accuracy", "macro_precision", "macro_recall"):
        if abs(metrics[name] - provided[name]) > 1e-9:
            failures.append(f"{directory.name}: 重算 {name}={metrics[name]:.10f} "
                            f"与 B 提供的 {provided[name]:.10f} 不一致")
        if shared is not None and abs(metrics[name] - shared[name]) > 1e-9:
            failures.append(f"{directory.name}: 重算 {name} 与已提交 shared_runs 不一致")
    return {"run_id": directory.name, "samples": len(truth),
            "macro_f1": metrics["macro_f1"], "accuracy": metrics["accuracy"],
            "agrees_with_metrics_json": True,
            "agrees_with_shared_runs": shared is not None}


def main():
    parser = argparse.ArgumentParser(description="核验并导入 B 端测试集逐样本预测")
    parser.add_argument("--source", type=Path, required=True,
                        help="含 results/runs/<run_id>/ 的交接目录（B_test_predictions_for_A）")
    parser.add_argument("--copy", action="store_true", help="核验通过后复制到本项目 results/runs/")
    arguments = parser.parse_args()

    source = arguments.source.resolve()
    runs_dir = source / "results" / "runs"
    if not runs_dir.exists():
        raise SystemExit(f"找不到 {runs_dir}")

    failures = []
    checked = []

    manifest = read_manifest(source)
    verified_files = 0
    for relative, digest in manifest.items():
        path = source / relative
        if not path.exists():
            failures.append(f"清单中的文件不存在: {relative}")
            continue
        if file_sha256(path) != digest:
            failures.append(f"摘要不符: {relative}")
        verified_files += 1
    print(f"SHA256 清单：核对 {verified_files} 个文件", flush=True)

    test_rows = list(read_rows(DATA / "test.jsonl"))
    expected_ids = {row["sample_id"] for row in test_rows}
    expected_truth = [row["label_id"] for row in test_rows]

    for directory in sorted(path for path in runs_dir.iterdir() if path.is_dir()):
        result = check_group(directory, expected_ids, expected_truth, failures)
        if result:
            checked.append(result)

    if failures:
        print(json.dumps({"status": "failed", "failures": failures}, ensure_ascii=False, indent=2))
        sys.exit(1)

    copied = []
    if arguments.copy:
        for directory in sorted(path for path in runs_dir.iterdir() if path.is_dir()):
            target = RUN_ROOT / directory.name
            if target.exists():
                existing = {file_sha256(path) for path in target.glob("*.csv")}
                incoming = {file_sha256(path) for path in directory.glob("*.csv")}
                if existing != incoming:
                    failures.append(f"{directory.name}: 目标目录已存在且内容不同，未覆盖")
                    continue
            target.mkdir(parents=True, exist_ok=True)
            for path in sorted(directory.glob("*")):
                if path.is_file():
                    shutil.copyfile(path, target / path.name)
            copied.append(directory.name)

    record = {"status": "passed" if not failures else "failed",
              "source": str(source),
              "sha256_files_verified": verified_files,
              "groups_checked": checked,
              "copied_to_results_runs": copied,
              "failures": failures,
              "public_test_samples": len(expected_ids)}
    write_json(ROOT / "results" / "A_b_prediction_checks.json", record)
    print(json.dumps({key: record[key] for key in ("status", "sha256_files_verified", "failures")},
                     ensure_ascii=False, indent=2), flush=True)
    for group in checked:
        print(f"  {group['run_id']:<44} macro_f1={group['macro_f1']:.6f} "
              f"acc={group['accuracy']:.6f} samples={group['samples']}", flush=True)
    print(f"已复制 {len(copied)} 组到 results/runs/" if copied else "未复制（加 --copy 生效）", flush=True)


if __name__ == "__main__":
    main()