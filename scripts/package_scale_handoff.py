import csv
import hashlib
import json
import shutil
import zipfile

from common import ROOT, file_sha256, read_json, write_json


def package():
    analysis_root = ROOT / "results/p1_B"
    checks = read_json(analysis_root / "checks.json")
    if checks["status"] != "passed" or checks["analysis_sha256"] != file_sha256(ROOT / "scripts/analyze_scale_experiment.py"):
        raise ValueError("Run current analysis before packaging")
    destination = ROOT / "handoff/B_P1_scale_for_A"
    archive = ROOT / "results/handoffs/B_P1_scale_for_A.zip"
    if destination.exists() or archive.exists():
        raise FileExistsError("P1 handoff already exists; do not overwrite archived evidence")
    files = set(path for path in analysis_root.rglob("*") if path.is_file())
    files.update(ROOT / name for name in (
        "docs/P1_B词向量尺度实验.md", "docs/P1_B尺度实验结果.md",
        "configs/p1/textcnn_fasttext_scaled_trainable.json", "configs/neural/textcnn_random.json",
        "configs/neural/textcnn_fasttext_trainable.json", "scripts/prepare_scaled_embeddings.py",
        "scripts/scale_embedding_utils.py", "scripts/run_scale_experiment.py", "scripts/verify_scale_controls.py",
        "scripts/analyze_scale_experiment.py", "scripts/package_scale_handoff.py", "tests/test_scale_embeddings.py",
    ))
    with (analysis_root / "training_audit.csv").open(encoding="utf-8-sig", newline="") as source:
        runs = list(csv.DictReader(source))
    missing_historical_test_logs = []
    for item in runs:
        run_id = item["run_id"]
        output = ROOT / "artifacts/neural" / run_id
        files.update(path for path in output.rglob("*") if path.is_file() and path.suffix in (".json", ".jsonl", ".py", ".txt") and "__pycache__" not in path.parts)
        for split in ("val", "test"):
            evaluation_id = f"{run_id}_{split}"
            for name in ("metrics.json", "per_class.csv", "confusion_matrix.csv", "scored_predictions.csv"):
                files.add(ROOT / "results/runs" / evaluation_id / name)
            for name in ("metrics.json", "per_class.csv", "confusion_matrix.csv"):
                files.add(ROOT / "results/shared_runs" / evaluation_id / name)
            files.add(ROOT / "results/predictions" / run_id / f"{split}.csv")
        prefix = "p1" if item["condition"] == "scaled" else "p0"
        for stage in ("train", "test"):
            log = ROOT / "artifacts/logs" / f"{run_id}_{prefix}_{stage}.log"
            if not log.exists() and item["seed"] == "42" and stage == "train":
                log = ROOT / "artifacts/logs" / f"{run_id}.log"
            if log.exists() and log.stat().st_size:
                files.add(log)
            elif item["condition"] == "scaled" or stage == "train" or item["seed"] != "42":
                raise FileNotFoundError(f"Required log missing: {log}")
            else:
                missing_historical_test_logs.append(run_id)
    source = ROOT / "artifacts/embeddings/fasttext_wiki_zh_300d_scaled_s42"
    files.update(source / name for name in ("manifest.json", "coverage.json"))
    payload = []
    for path in sorted(files):
        relative = path.relative_to(ROOT)
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        digest = file_sha256(path)
        if file_sha256(target) != digest:
            raise ValueError(f"Copy checksum mismatch: {path}")
        payload.append({"path": relative.as_posix(), "sha256": digest, "bytes": path.stat().st_size})
    with (destination / "SHA256SUMS.csv").open("w", encoding="utf-8-sig", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=("path", "sha256", "bytes"))
        writer.writeheader()
        writer.writerows(payload)
    write_json(destination / "handoff_checks.json", {
        "status": "passed", "runs": 9, "new_runs": 3, "scored_prediction_files": 18,
        "raw_prediction_files": 18, "files_verified": len(payload),
        "historical_seed42_test_stdout_not_available": missing_historical_test_logs,
        "historical_test_record_and_predictions_included": True,
        "no_weights_or_matrices_included": True,
    })
    (destination / "README.md").write_text(
        "# P1-B：尺度匹配交接\n\n"
        "已完成 B5–B8 核心任务；三条件 random / original fastText / scaled fastText，各 seed=42/2026/3407，共九次运行，缩放条件为三次新增运行。\n\n"
        "建议先阅读 docs/P1_B尺度实验结果.md 与 results/p1_B/summary.csv；比较方向固定为 scaled-original、scaled-random，seed_differences.csv 的差值单位为百分点。\n\n"
        "将 results/runs/ 与 results/predictions/ 按原结构合并即可配对分析。每组 val=4970、test=9952，scored_predictions.csv 保留真实类别、预测类别与 sample_id，不能只用 correct。按同一 seed 和 sample_id 对齐，不合并成 3×9952 个独立样本。新增比较需由 A 明确检验族、方向和多重比较口径；已有 P0 检验不自动代表本轮。\n\n"
        "包内包含全部九次运行配置、源码快照、逐轮 history、训练/测试记录、可获得日志与 18 组公共指标和预测，以及两张图的 PNG/SVG。新增条件的六份训练/测试日志齐全。旧随机与原始 fastText 的 seed=42 测试 stdout 当时未单独保存，保留 test_evaluation.json 和完整预测，不补造日志。\n\n"
        "SHA256SUMS.csv 登记全部复制文件；handoff_checks.json 记录交接范围，results/p1_B/checks.json 与 final_controls.json 记录实验核验范围。\n\n"
        "本包不含 best.pt、matrix.npy、covered.npy 或原始语料；B 本机保留。固定资源摘要和缩放生成程序已包含，配对分析不需权重。重新推理需固定权重及资源。\n\n"
        "核心结论：缩放测试 F1=96.1751±0.3225%，原始=95.4226±0.4385%，随机=96.4501±0.2015%；缩放相对原始平均+0.7526个百分点，三个种子测试均改善，但 seed=2026 验证略降；不能宣称排除覆盖率/领域因素或证明等价。\n\n"
        "P0 四页报告保持原样。本包供 A 将 P1 结果与其 IG 工作合并，之后需重新排版和 B 交叉复核。\n",
        encoding="utf-8",
    )
    archive.parent.mkdir(parents=True, exist_ok=True)
    shutil.make_archive(str(archive.with_suffix("")), "zip", destination.parent, destination.name)
    with zipfile.ZipFile(archive) as compressed:
        for row in payload:
            value = compressed.read(f"{destination.name}/{row['path']}")
            if hashlib.sha256(value).hexdigest() != row["sha256"]:
                raise ValueError(f"ZIP payload mismatch: {row['path']}")
    write_json(ROOT / "results/handoffs/B_P1_scale_for_A_manifest.json", {
        "status": "passed", "archive": archive.relative_to(ROOT).as_posix(),
        "sha256": file_sha256(archive), "bytes": archive.stat().st_size, "verified_payload_files": len(payload),
        "runs": 9, "new_runs": 3, "new_seeds": [42, 2026, 3407],
    })
    print(json.dumps({"archive": str(archive), "files_verified": len(payload), "bytes": archive.stat().st_size}, ensure_ascii=True))


if __name__ == "__main__":
    package()
