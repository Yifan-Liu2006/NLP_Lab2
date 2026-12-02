import argparse
import csv
import json
import math

from analyze_neural_baselines import export_artifact_index
from common import ROOT, canonical_sha256, file_sha256, read_json, write_json


def load_run(run_id):
    directory = ROOT / "artifacts" / "neural" / run_id
    training = read_json(directory / "training.json")
    config = read_json(directory / "config.json")
    result = read_json(ROOT / "results" / "shared_runs" / f"{run_id}_val" / "metrics.json")
    with (directory / "history.jsonl").open(encoding="utf-8") as source:
        history = [json.loads(line) for line in source]
    if training["status"] != "completed" or "purpose" in config:
        raise ValueError(f"Run is incomplete or diagnostic: {run_id}")
    metadata = result["metadata"]
    if metadata["split"] != "val" or metadata["seed"] != 42 or training["seed"] != 42:
        raise ValueError("This report compares only the registered seed-42 validation runs")
    if canonical_sha256(config) != training["config_sha256"] or metadata["config_sha256"] != training["config_sha256"]:
        raise ValueError(f"Configuration mismatch: {run_id}")
    if metadata["data_version"] != training["data_version"]:
        raise ValueError(f"Training/evaluation data version mismatch: {run_id}")
    selected = max(history, key=lambda row: row["val_macro_f1"])
    if selected["epoch"] != training["best_epoch"] or not math.isclose(selected["val_macro_f1"], result["metrics"]["macro_f1"], abs_tol=1e-12):
        raise ValueError(f"Checkpoint selection/public evaluation mismatch: {run_id}")
    for relative, expected in training["source_sha256"].items():
        if file_sha256(directory / "source" / relative) != expected:
            raise ValueError(f"Source snapshot mismatch: {run_id}, {relative}")
    for name, expected in metadata["evaluator_sha256"].items():
        if training["source_sha256"][f"scripts/{name}"] != expected:
            raise ValueError(f"Evaluator/source snapshot mismatch: {run_id}")
    prediction_path = ROOT / "results" / "predictions" / run_id / "val.csv"
    if file_sha256(prediction_path) != metadata["prediction_sha256"]:
        raise ValueError(f"Prediction checksum mismatch: {run_id}")
    if file_sha256(directory / "best.pt") != training["checkpoint_sha256"]:
        raise ValueError(f"Checkpoint checksum mismatch: {run_id}")
    return {"id": run_id, "directory": directory, "training": training, "config": config, "result": result, "history": history}


def analyze():
    modes = ("random", "fasttext_frozen", "fasttext_trainable")
    runs = [load_run(f"{family}_{mode}_d300_l512_s42") for family in ("textcnn", "bilstm") for mode in modes]
    if len({(run["training"]["data_version"], run["config"]["word_cache_version"],
             canonical_sha256(run["result"]["metadata"]["evaluator_sha256"])) for run in runs}) != 1:
        raise ValueError("Cannot compare runs from different data, tokenizer or evaluator versions")
    resource = read_json(ROOT / "results" / "embedding_resources" / "fasttext-wiki-zh-300d" / "manifest.json")
    coverage = read_json(ROOT / "results" / "embedding_resources" / "fasttext-wiki-zh-300d" / "coverage.json")
    pair_checks = []
    for offset in (0, 3):
        baseline, frozen, updated = runs[offset:offset + 3]
        base_config = baseline["config"]
        for run in (frozen, updated):
            config = run["config"]
            for field in ("hyperparameters", "max_tokens", "embedding_dimension", "training_fraction", "truncation", "selection_metric", "selected_checkpoint_rule"):
                if config[field] != base_config[field]:
                    raise ValueError(f"Controlled variable changed: {run['id']}, {field}")
            if run["training"]["embedding_version"] != resource["embedding_version"]:
                raise ValueError("External vector resource differs between runs")
        for field in ("initial_embedding_sha256", "initial_non_embedding_sha256"):
            if frozen["training"][field] != updated["training"][field]:
                raise ValueError(f"Frozen/trainable initialization differs: {field}")
        if frozen["training"]["embedding_delta_l2"] != 0 or frozen["training"]["initial_embedding_sha256"] != frozen["training"]["selected_embedding_sha256"]:
            raise ValueError("Frozen embeddings changed")
        if updated["training"]["embedding_delta_l2"] <= 0:
            raise ValueError("Trainable embeddings did not change")
        for run in (frozen, updated):
            saved_manifest = read_json(run["directory"] / "embedding_manifest.json")
            if saved_manifest != resource:
                raise ValueError(f"Run used a different external embedding manifest: {run['id']}")
        pair_checks.append({"model": base_config["model_family"], "initial_embeddings_identical": True,
                            "initial_non_embedding_parameters_identical": True,
                            "frozen_embedding_delta_l2": frozen["training"]["embedding_delta_l2"],
                            "updated_embedding_delta_l2": updated["training"]["embedding_delta_l2"],
                            "network_and_training_hyperparameters_match_random_baseline": True})
    fields = ["run_id", "model", "embedding_mode", "seed", "macro_precision", "macro_recall", "macro_f1", "accuracy",
              "weighted_f1", "delta_macro_f1_vs_random_pp", "best_epoch", "epochs_completed", "total_seconds", "embedding_delta_l2"]
    rows = []
    for index, run in enumerate(runs):
        baseline = runs[(index // 3) * 3]
        training = run["training"]
        metrics = run["result"]["metrics"]
        rows.append({"run_id": run["id"], "model": run["config"]["model_family"], "embedding_mode": modes[index % 3],
                     "seed": training["seed"], **{name: metrics[name] for name in fields[4:9]},
                     "delta_macro_f1_vs_random_pp": (metrics["macro_f1"] - baseline["result"]["metrics"]["macro_f1"]) * 100,
                     "best_epoch": training["best_epoch"], "epochs_completed": training["epochs_completed"],
                     "total_seconds": training["total_seconds"], "embedding_delta_l2": training.get("embedding_delta_l2", "")})
    with (ROOT / "results" / "embedding_ablation_validation.csv").open("w", encoding="utf-8-sig", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plot

    colors = ["#365e80", "#c1803b", "#318675"]
    figure_root = ROOT / "results" / "figures"
    figure_root.mkdir(parents=True, exist_ok=True)
    figure, axes = plot.subplots(1, 2, figsize=(11.5, 4.4), layout="constrained")
    for offset, axis in zip((0, 3), axes):
        for index, run in enumerate(runs[offset:offset + 3]):
            axis.plot([item["epoch"] for item in run["history"]],
                      [item["val_macro_f1"] * 100 for item in run["history"]], marker="o", markersize=4,
                      color=colors[index], label=modes[index].replace("fasttext_", "fastText "))
            axis.scatter(run["training"]["best_epoch"], run["result"]["metrics"]["macro_f1"] * 100,
                         marker="*", s=150, color=colors[index], zorder=4)
        axis.set(title=runs[offset]["config"]["model_family"], xlabel="Epoch", ylabel="Validation Macro-F1 (%)")
        axis.grid(alpha=0.2)
        axis.legend(fontsize=8)
        axis.spines[["top", "right"]].set_visible(False)
    figure.savefig(figure_root / "embedding_ablation_training.png", dpi=180)
    figure.savefig(figure_root / "embedding_ablation_training.svg")
    plot.close(figure)
    lines = ["# 外部词向量冻结／更新消融：验证阶段", "",
             "本阶段完成种子 42 的四组外部向量实验，与已有随机向量基线共同形成六组对照。全部使用完整公共验证集 4,970 条。",
             "单次运行结果没有跨种子标准差，不代表正式测试成绩。", "",
             "## 外部资源与覆盖率", "",
             "使用 fastText 官方 Wikipedia 中文 skip-gram 300 维向量（wiki.zh.vec），CC BY-SA 3.0。",
             f"原始文件 {resource['source_bytes']:,} 字节，{resource['source_rows']:,} 个词；SHA256：`{resource['source_sha256']}`。", "",
             f"公共普通词表覆盖 {coverage['covered_vocabulary_words']:,} / {coverage['vocabulary_size_excluding_specials']:,} 个词，覆盖率 {coverage['vocabulary_coverage']:.2%}。",
             "精确匹配公共 jieba token；不转换简繁体、不归一化向量、不为未登录词合成子词向量。未覆盖词与 UNK 使用固定 seed=42 的 uniform(-0.05,0.05)，PAD 为零。", "",
             "| 集合 | 进入公共词表且加载外部向量的 token 比例（截断前） |", "| --- | ---: |"]
    lines.extend(f"| {split} | {group['effective_token_coverage']:.2%} |" for split, group in coverage["splits"].items())
    lines.extend(["", "该覆盖率把公共 UNK 计为未覆盖，与词表覆盖率、公共词表 OOV 比例含义不同。外部语料的分词和简繁体分布可能与当前任务不同，不能将不匹配直接等同于语言本身缺少该词。", "",
                  "## 统一结果", "", "| 模型 | 词表示 | Macro-P | Macro-R | Macro-F1 | Accuracy | 相对随机基线 ΔF1（百分点） | 最佳/实际轮次 |",
                  "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
    names = {"random": "随机并更新", "fasttext_frozen": "fastText 冻结", "fasttext_trainable": "fastText 更新"}
    for row in rows:
        lines.append(f"| {row['model']} | {names[row['embedding_mode']]} | {row['macro_precision']:.2%} | {row['macro_recall']:.2%} | "
                     f"{row['macro_f1']:.2%} | {row['accuracy']:.2%} | {row['delta_macro_f1_vs_random_pp']:+.3f} | {row['best_epoch']}/{row['epochs_completed']} |")
    lines.extend(["", "![验证训练曲线](../results/figures/embedding_ablation_training.png)", "", "## 对照完整性", "",
                  "公共数据、词表、512 词截断、300 维表示、网络结构、优化器、学习率、batch size、dropout、最大轮数与早停规则均保持一致。",
                  "冻结/更新两组初始词向量及非词向量参数逐字节相同。冻结整个 embedding 层（包括随机初始化的未覆盖词与 UNK），更新组则训练整个层；PAD 均保持零。", "",
                  "| 模型 | 冻结组词向量变化 L2 | 更新组词向量变化 L2 |", "| --- | ---: | ---: |"])
    lines.extend(f"| {item['model']} | {item['frozen_embedding_delta_l2']:.6f} | {item['updated_embedding_delta_l2']:.6f} |" for item in pair_checks)
    lines.extend(["", "训练轮数随相同早停规则而变化，不能将运行耗时直接解释为相同训练步数的速度差异。",
                  "随机基线与外部向量的差异包含外部预训练、覆盖率与初始数值尺度；冻结/更新对照更直接反映当前适配方式的作用。", "",
                  "## 冻结→更新的观察", ""])
    for offset in (0, 3):
        frozen, updated = rows[offset + 1:offset + 3]
        delta = (updated["macro_f1"] - frozen["macro_f1"]) * 100
        lines.append(f"- {frozen['model']}：更新相对冻结的验证 Macro-F1 变化为 {delta:+.3f} 个百分点。")
    lines.extend(["", "上述变化仅对应 seed=42 和这份外部资源；需要后续固定配置的三个种子实验验证稳定性。", "",
                  "达到预先登记的 12 轮上限不等于模型已经收敛；本表反映相同训练预算和早停策略下的结果。若扩展轮数或调整学习率，必须另登记配置，不能替换本轮记录。", "",
                  "## 每类验证 F1", ""])
    for offset in (0, 3):
        family_runs = runs[offset:offset + 3]
        lines.extend([f"### {family_runs[0]['config']['model_family']}", "",
                      "| 类别 | support | 随机并更新 | fastText 冻结 | fastText 更新 |", "| --- | ---: | ---: | ---: | ---: |"])
        for index, item in enumerate(family_runs[0]["result"]["metrics"]["per_class"]):
            scores = " | ".join(f"{run['result']['metrics']['per_class'][index]['f1']:.2%}" for run in family_runs)
            lines.append(f"| {item['label']} | {item['support']} | {scores} |")
        lines.append("")
    lines.extend([
                  "## 复现与产物", "", "配置位于 `configs/neural/*_fasttext_*.json`。运行命令见 `B端训练使用说明.md`。",
                  "所有运行保存源码快照、训练日志、最佳权重、配置与完整预测，并使用公共 evaluate.py 评测。",
                  "小体积指标位于 `results/shared_runs/`；完整产物摘要在 `results/artifact_index.csv`。本阶段没有生成测试集预测。", ""])
    (ROOT / "docs" / "词向量消融验证结果.md").write_text("\n".join(lines), encoding="utf-8")
    report = {"status": "passed", "run_ids": [run["id"] for run in runs], "pair_checks": pair_checks,
              "embedding_version": resource["embedding_version"], "test_evaluation_performed": False}
    write_json(ROOT / "results" / "embedding_ablation_checks.json", report)
    export_artifact_index(runs)
    index_path = ROOT / "results" / "artifact_index.csv"
    with index_path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        index_fields = reader.fieldnames
        index_rows = {(row["run_id"], row["location"]): row for row in reader}
    resource_directory = ROOT / runs[1]["config"]["embedding_source"]["manifest"]
    resources = [(ROOT / resource["source_file"], "external_vector_source")]
    resources.extend((resource_directory.parent / name, f"external_embedding_{name}") for name in (
        "manifest.json", "matrix.npy", "covered.npy", "coverage.json"
    ))
    for path, purpose in resources:
        location = path.relative_to(ROOT).as_posix()
        index_rows[resource["resource_id"], location] = {
            "run_id": resource["resource_id"], "location": location, "sha256": file_sha256(path),
            "bytes": path.stat().st_size, "purpose": purpose, "sharing_status": "local_only"
        }
    with index_path.open("w", encoding="utf-8-sig", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=index_fields)
        writer.writeheader()
        writer.writerows(index_rows.values())
    print(json.dumps({"status": "passed", "report": "docs/词向量消融验证结果.md", "rows": rows}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    argparse.ArgumentParser(description="Verify six controlled embedding experiments and report validation ablation results").parse_args()
    analyze()
