"""Reproduce A9 tables from archived evaluations without training or selection."""

import argparse
import csv
import math
import statistics
import subprocess
from pathlib import Path

from check_p0_readiness import EXPECTED_SEEDS, MODELS
from common import ROOT, canonical_sha256, classification_metrics, file_sha256, read_json, write_json
from summarize_results import METRICS, summarize


NAMES = dict(zip(MODELS, (
    "TextCNN 随机", "TextCNN fastText 冻结", "TextCNN fastText 更新",
    "BiLSTM 随机", "BiLSTM fastText 冻结", "BiLSTM fastText 更新",
)))


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def close(actual, expected, context):
    if not math.isfinite(float(actual)) or not math.isclose(
            float(actual), expected, rel_tol=0, abs_tol=1e-10):
        raise ValueError(f"Inconsistent metric: {context}")


def validate_evaluation(path, result):
    """Recompute metrics from counts; this does not verify absent raw predictions."""
    meta, metrics = result["metadata"], result["metrics"]
    if canonical_sha256(meta["run_config"]) != meta["config_sha256"]:
        raise ValueError(f"Config hash mismatch: {path}")
    if meta["run_id"] != path.parent.name:
        raise ValueError(f"Run directory mismatch: {path}")
    cm = metrics["confusion_matrix"]
    if len(cm) != 10 or any(len(row) != 10 for row in cm):
        raise ValueError(f"Expected ten labels: {path}")
    if any(type(count) is not int or count < 0 for row in cm for count in row):
        raise ValueError(f"Invalid confusion counts: {path}")
    expected_count = {"val": 4970, "test": 9952}[meta["split"]]
    if sum(map(sum, cm)) != expected_count or metrics["sample_count"] != expected_count:
        raise ValueError(f"Sample count mismatch: {path}")
    truth, predicted = [], []
    for i, row in enumerate(cm):
        for j, count in enumerate(row):
            truth.extend([i] * count)
            predicted.extend([j] * count)
    recalculated = classification_metrics(truth, predicted, 10)
    for metric in (*METRICS, "micro_f1"):
        close(metrics[metric], recalculated[metric], f"{path}:{metric}")
    classes = metrics["per_class"]
    sidecar = read_csv(path.parent / "per_class.csv")
    if len(classes) != 10 or len(sidecar) != 10:
        raise ValueError(f"Missing per-class rows: {path}")
    for i, (row, archived) in enumerate(zip(classes, sidecar)):
        if row["label_id"] != i or archived["label"] != row["label"]:
            raise ValueError(f"Label mismatch: {path}")
        for field, value in recalculated["per_class"][i].items():
            close(row[field], value, f"{path}:per_class:{field}")
            close(archived[field], value, f"{path}:sidecar:{field}")
    with (path.parent / "confusion_matrix.csv").open(
            encoding="utf-8-sig", newline="") as source:
        matrix = list(csv.reader(source))
    labels = [row["label"] for row in classes]
    if (len(matrix) != 11 or matrix[0][1:] != labels
            or [row[0] for row in matrix[1:]] != labels
            or [[int(count) for count in row[1:]] for row in matrix[1:]] != cm):
        raise ValueError(f"Confusion CSV mismatch: {path}")


def collect(run_root, plan):
    entries, groups = [], {}
    planned = {row["run_id"]: row for row in plan["runs"]}
    for path in sorted(run_root.glob("*/metrics.json")):
        result = read_json(path)
        meta = result["metadata"]
        if meta["model_id"] not in MODELS or meta["split"] not in ("val", "test"):
            continue
        validate_evaluation(path, result)
        config = meta["run_config"]
        identity = (meta["data_version"], meta["config_sha256"],
                    canonical_sha256(meta["evaluator_sha256"]))
        group = groups.setdefault((meta["model_id"], meta["split"]), [])
        if any(entry["metadata"]["seed"] == meta["seed"] for _, entry in group):
            raise ValueError(f"Duplicate seed: {meta['run_id']}")
        group.append((path, result))
        if len({(r["metadata"]["data_version"], r["metadata"]["config_sha256"],
                 canonical_sha256(r["metadata"]["evaluator_sha256"])) for _, r in group}) > 1:
            raise ValueError(f"Mixed versions: {meta['model_id']}/{meta['split']}")
        if meta["seed"] not in EXPECTED_SEEDS:
            raise ValueError(f"Unexpected seed: {meta['run_id']}")
        reference = planned.get(f"{meta['model_id']}_s2026")
        if reference is None or identity != (
                reference["data_version"], reference["config_sha256"],
                canonical_sha256(reference["evaluator_sha256"])):
            raise ValueError(f"Plan version mismatch: {meta['run_id']}")
        if config["word_cache_version"] != reference["word_cache_version"]:
            raise ValueError(f"Word cache mismatch: {meta['run_id']}")
        if (config.get("embedding_source") or {}).get("embedding_version") != reference["embedding_version"]:
            raise ValueError(f"Embedding mismatch: {meta['run_id']}")
        if meta["seed"] != 42:
            expected = planned.get(f"{meta['model_id']}_s{meta['seed']}")
            if expected is None or any(expected[key] != reference[key] for key in (
                    "config_sha256", "data_version", "evaluator_sha256",
                    "word_cache_version", "embedding_version")):
                raise ValueError(f"Missing or inconsistent plan entry: {meta['run_id']}")
        entries.append((path, result))
    for model in MODELS:
        for split in ("val", "test"):
            seeds = {r["metadata"]["seed"] for _, r in groups.get((model, split), [])}
            if seeds != EXPECTED_SEEDS:
                raise ValueError(f"Missing seeds: {model}/{split}: {EXPECTED_SEEDS - seeds}")
    if len({r["metadata"]["data_version"] for _, r in entries}) != 1:
        raise ValueError("Mixed data versions across models")
    if len({canonical_sha256(r["metadata"]["evaluator_sha256"]) for _, r in entries}) != 1:
        raise ValueError("Mixed evaluator versions across models")
    for split in ("val", "test"):
        supports = {tuple(row["support"] for row in r["metrics"]["per_class"])
                    for _, r in entries if r["metadata"]["split"] == split}
        if len(supports) != 1:
            raise ValueError(f"Inconsistent label supports: {split}")
    return sorted(entries, key=lambda item: (
        MODELS.index(item[1]["metadata"]["model_id"]),
        item[1]["metadata"]["split"], item[1]["metadata"]["seed"]))


def paired_differences(entries):
    values = {(r["metadata"]["model_id"], r["metadata"]["split"],
               r["metadata"]["seed"]): r["metrics"]["macro_f1"] for _, r in entries}
    comparisons = [
        (f"{family}_random_d300_l512", f"{family}_{other}_d300_l512")
        for family in ("textcnn", "bilstm")
        for other in ("fasttext_frozen", "fasttext_trainable")
    ] + [("textcnn_random_d300_l512", "bilstm_random_d300_l512")]
    rows = []
    for split in ("val", "test"):
        for a, b in comparisons:
            deltas = [values[a, split, seed] - values[b, split, seed]
                      for seed in sorted(EXPECTED_SEEDS)]
            rows.append(dict(
                split=split, model_a=a, model_b=b, runs=3,
                **{f"seed_{seed}_delta_pp": 100 * delta
                   for seed, delta in zip(sorted(EXPECTED_SEEDS), deltas)},
                delta_mean_pp=100 * statistics.mean(deltas),
                delta_std_pp=100 * statistics.stdev(deltas)))
    return rows


def render_report(summary, entries, differences, output_dir, handoff=None):
    def cell(row, metric):
        mean, std = float(row[f"{metric}_mean"]), row[f"{metric}_std"]
        return f"{mean * 100:.4f}" + (f" ± {float(std) * 100:.4f}" if std else "")

    lines = [
        "# A9 三种子均值与标准差汇总", "",
        "日期：2026-12-06。仅汇总已归档结果，不重新训练，不按测试成绩调参或重新选模。", "",
        "## 1. 统计口径", "",
        "- 六组词级网络均使用种子 42、2026、3407，分别汇总 val/test，共 36 份评测（18 次训练）。",
        "- P、R、F1 均为 Macro 指标，各自在三个种子上取算术平均；标准差为样本标准差（ddof=1）。",
        "- 表中均值单位为 %，标准差与差值单位为百分点；CSV 原始指标使用 [0,1]，差值表使用百分点。",
        "- 不以平均 P/R 的调和均值替代平均 F1，不合并三次预测或混淆矩阵计算主指标。",
        "- 每次验证集 4,970 篇，测试集 9,952 篇；重复使用同一划分，不能把 3×9,952 当独立文档数。",
        "- NB、DT、Qwen 等单种子结果保留 n=1，标准差留空而不是写 0。", "",
    ]
    for split, title in (("test", "测试集"), ("val", "验证集")):
        lines += [f"## {'2' if split == 'test' else '3'}. {title}", "",
                  "| 模型 | n | Macro-P | Macro-R | Macro-F1 |",
                  "| --- | ---: | ---: | ---: | ---: |"]
        for model in MODELS:
            row = next(r for r in summary if r["model_id"] == model and r["split"] == split)
            lines.append(f"| {NAMES[model]} | {row['runs']} | " +
                         " | ".join(cell(row, metric) for metric in METRICS[:3]) + " |")
        lines.append("")
    lines += ["## 4. 逐种子测试 F1", "",
              "| 模型 | seed=42 | seed=2026 | seed=3407 |",
              "| --- | ---: | ---: | ---: |"]
    for model in MODELS:
        values = {r["metadata"]["seed"]: r["metrics"]["macro_f1"] for _, r in entries
                  if r["metadata"]["model_id"] == model and r["metadata"]["split"] == "test"}
        lines.append(f"| {NAMES[model]} | " +
                     " | ".join(f"{values[s] * 100:.4f}" for s in sorted(EXPECTED_SEEDS)) + " |")
    lines += ["", "## 5. 同种子差值（仅描述性）", "",
              "先在相同种子下计算 A-B，再汇总三个差值。n=3，不据此宣称显著性或等价。", "",
              "| A - B（测试集） | 平均差值 | 差值样本标准差 |",
              "| --- | ---: | ---: |"]
    for row in differences:
        if row["split"] == "test":
            lines.append(f"| {NAMES[row['model_a']]} - {NAMES[row['model_b']]} | "
                         f"{row['delta_mean_pp']:+.4f} | {row['delta_std_pp']:.4f} |")
    lines += ["", "## 6. 可用于报告的结论", ""]
    test = {r["model_id"]: r for r in summary if r["split"] == "test" and r["model_id"] in MODELS}
    best = max(test, key=lambda model: float(test[model]["macro_f1_mean"]))
    lstm_delta = next(row for row in differences if row["split"] == "test"
                      and row["model_a"] == "bilstm_random_d300_l512"
                      and row["model_b"] == "bilstm_fasttext_trainable_d300_l512")
    lines += [
        f"- 六组网络中，{NAMES[best]}的测试 Macro-F1 均值最高，为 {cell(test[best], 'macro_f1')}；"
        "这是事后描述，不是依据测试集重新选择主模型。",
        f"- BiLSTM 更新相对随机的平均差值为 {-lstm_delta['delta_mean_pp']:+.4f} 个百分点，"
        "不能据此声称更新具有稳定优势。",
        "- 本轮变动是训练随机性；此前 seed=42 的配对 bootstrap 是固定模型的样本不确定性，两者不可互换。",
        "- fastText 使用固定的预训练矩阵（含固定 seed=42 的 OOV 初始化）；"
        "本结果不涵盖外部词向量或 OOV 初始矩阵变化带来的方差。", "",
        "## 7. 可追溯性与限制", "",
        "- 已核对 36 份网络评测的配置摘要、数据版本、分词版本、词向量版本、评测器版本和三个种子覆盖。",
        "- 已从混淆计数重算 P/R/F1、Accuracy、Weighted-F1，并核对 per_class.csv 与 confusion_matrix.csv。",
        *([
            "- B_multiseed_for_A.zip 已完成 366 个文件摘要、24 组原始/带标签预测、"
            "179,064 条记录与公共样本的对齐复算，以及 12 次训练的源码快照、最佳轮次与早停规则核验。",
            "- 三次训练达到 12 轮上限，不视为已经收敛；详情见 training_audit.csv。",
            "- 包中不含 best.pt；只能核对训练/测试记录的权重摘要一致，不能重跑前向推理。"
            "逐样本数据已齐，本轮不额外扩大探索性检验族，原有配对检验仍仅代表 seed=42。",
        ] if handoff else [
            "- 尚未执行交接 ZIP 的完整核验；计数一致性不等于逐样本复算或训练记录审计。",
        ]),
        "- 补种子计划在查看历史测试结果之后登记；本轮属于固定配置的事后稳健性补充。",
        "- A9 与 A10 分别生成；本汇总未覆盖 results/p0/ 和历史 results/summary.csv。", "",
        "## 8. 文件与复现", "",
        "- `summary.csv`：全部已提交模型与配置，验证/测试分开，含单种子结果。",
        "- `test_summary.csv`、`val_summary.csv`：完整分集合汇总。",
        "- `seed_metrics.csv`：36 份网络逐种子指标及源文件摘要。",
        "- `seed_differences.csv`：同种子配对 F1 差值，单位为百分点。",
        "- `manifest.json`：输入文件摘要、版本、核验范围和原始预测缺失清单。", "",
        "```bash", "python scripts/audit_multiseed_handoff.py --import-files",
        "python scripts/aggregate_a9.py",
        "python -m unittest discover -s tests -v", "```", "",
    ]
    (output_dir / "A9_summary.md").write_text("\n".join(lines), encoding="utf-8")


def aggregate(run_root, plan_path, output_dir):
    entries = collect(run_root, read_json(plan_path))
    output_dir.mkdir(parents=True, exist_ok=True)
    summarize(run_root, output_dir / "summary.csv")
    summary = read_csv(output_dir / "summary.csv")
    for split in ("test", "val"):
        write_csv(output_dir / f"{split}_summary.csv", [r for r in summary if r["split"] == split])
    seeds, inputs = [], {}
    for path, result in entries:
        meta = result["metadata"]
        row = {key: meta[key] for key in ("model_id", "split", "seed", "run_id",
                                         "data_version", "config_sha256")}
        row.update(evaluator_sha256=canonical_sha256(meta["evaluator_sha256"]),
                   word_cache_version=meta["run_config"]["word_cache_version"],
                   embedding_version=(meta["run_config"].get("embedding_source") or {}).get(
                       "embedding_version", ""),
                   sample_count=result["metrics"]["sample_count"])
        row.update({key: result["metrics"][key] for key in METRICS})
        row.update(source_path=path.relative_to(run_root).as_posix(), source_sha256=file_sha256(path))
        seeds.append(row)
    # Fingerprint every input to the full summary, including single-seed baselines.
    for path in sorted(run_root.glob("*/metrics.json")):
        inputs[path.relative_to(run_root).as_posix()] = file_sha256(path)
    for path, _ in entries:
        for filename in ("per_class.csv", "confusion_matrix.csv"):
            sidecar = path.parent / filename
            inputs[sidecar.relative_to(run_root).as_posix()] = file_sha256(sidecar)
    write_csv(output_dir / "seed_metrics.csv", seeds)
    differences = paired_differences(entries)
    write_csv(output_dir / "seed_differences.csv", differences)
    handoff_path = output_dir / "handoff_audit.json"
    handoff = read_json(handoff_path) if handoff_path.exists() else None
    if handoff:
        archive = ROOT / "results/handoffs/B_multiseed_for_A.zip"
        if (handoff["status"] != "passed" or not archive.exists()
                or handoff["archive_sha256"] != file_sha256(archive)
                or handoff["implementation_sha256"] != file_sha256(ROOT / "scripts/audit_multiseed_handoff.py")):
            raise ValueError("Handoff audit is stale; rerun scripts/audit_multiseed_handoff.py")
    render_report(summary, entries, differences, output_dir, handoff)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                            capture_output=True, text=True, check=True).stdout.strip()
    write_json(output_dir / "manifest.json", {
        "status": "A9_aggregation_complete", "source_commit": commit,
        "expected_seeds": sorted(EXPECTED_SEEDS), "std_ddof": 1,
        "metric_units": "proportion", "difference_units": "percentage points",
        "all_metric_files": len(list(run_root.glob("*/metrics.json"))),
        "all_summary_groups": len(summary), "validated_neural_evaluations": len(entries),
        "validated_neural_groups": 12, "plan_sha256": file_sha256(plan_path),
        "data_version": seeds[0]["data_version"], "input_sha256": inputs,
        "analysis_sha256": {name: file_sha256(ROOT / "scripts" / name)
                            for name in ("aggregate_a9.py", "summarize_results.py",
                                         "check_p0_readiness.py", "common.py")},
        "missing_neural_scored_predictions": [
            r["metadata"]["run_id"] for path, r in entries
            if not (ROOT / "results/runs" / path.parent.name / "scored_predictions.csv").exists()],
        "handoff_audit_sha256": file_sha256(handoff_path) if handoff else None,
        "validation_scope": "36 neural metric/config/sidecar checks; 24 new-seed raw/scored "
                            "prediction pairs and 12 training histories audited separately"
                            if handoff else "36 neural metric/config/sidecar consistency checks only",
        "single_seed_policy": "sample standard deviation blank, never imputed as zero",
        "selection_policy": "descriptive aggregation only; no test-based reselection",
    })
    print(f"A9 complete: {len(entries)} neural evaluations; {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=ROOT / "results/shared_runs")
    parser.add_argument("--plan", type=Path, default=ROOT / "results/p0/B_multiseed_plan.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/a9_multiseed")
    args = parser.parse_args()
    aggregate(args.run_root, args.plan, args.output_dir)
