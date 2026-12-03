"""跨家族错误分析（协议第 8 节的三类错误抽样）。

使用 B 端交接的测试集逐样本预测（`scripts/import_b_predictions.py` 已核验），
统计“所有模型都错”“统计模型正确而神经网络错”“神经网络正确而统计模型错”三类的规模、
类别分布与文本长度，并导出可回查的代表性样本。

输出：
  results/A_error_overlap.csv        三类错误的规模、类别分布与长度
  results/A_error_overlap.json       汇总
  results/A_cross_family_error_samples.csv  样本级清单（含 sample_id，可回查公共数据）
  results/figures/A_error_overlap.png / .svg
"""

import argparse
import csv
import statistics
import sys
from pathlib import Path

from common import ROOT, read_json, read_rows, write_json

RUN_ROOT = ROOT / "results" / "runs"
SHARED_ROOT = ROOT / "results" / "shared_runs"
DATA = ROOT / "data" / "processed"
LABELS = ["体育", "娱乐", "家居", "房产", "教育", "时尚", "时政", "游戏", "科技", "财经"]

A_BEST = {"nb": "nb_count_chi2_k20000", "dt": "dt_count_frequency_k5000"}
B_MODELS = ["textcnn_random_d300_l512", "textcnn_fasttext_frozen_d300_l512",
            "textcnn_fasttext_trainable_d300_l512", "bilstm_random_d300_l512",
            "bilstm_fasttext_frozen_d300_l512", "bilstm_fasttext_trainable_d300_l512",
            "qwen25_05b_instruct_lora_r8_l512"]


def run_id_map(split):
    """model_id -> run_id，以 shared_runs 里 metrics.json 的元数据为准（Qwen 的目录名与 model_id 不同）。"""
    mapping = {}
    for path in sorted(SHARED_ROOT.glob("*/metrics.json")):
        metadata = read_json(path)["metadata"]
        if metadata["split"] == split:
            mapping[metadata["model_id"]] = metadata["run_id"]
    return mapping


def load_scores(model_id, split="test"):
    """读取逐样本结果，返回 {sample_id: (true, pred, correct)}。"""
    run_id = run_id_map(split).get(model_id, f"{model_id}_s42_{split}")
    path = RUN_ROOT / run_id / "scored_predictions.csv"
    if not path.exists():
        raise SystemExit(f"缺少 {path}，请先运行 scripts/import_b_predictions.py --copy")
    scores = {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            scores[row["sample_id"]] = (int(row["true_label_id"]), int(row["pred_label_id"]),
                                        row["correct"] == "1")
    return scores


def length_bin(length, bounds=(256, 512, 1024)):
    lower = 0
    for index, upper in enumerate(bounds):
        if lower < length <= upper:
            return f"{lower + 1}-{upper}"
        lower = upper
    return f"{bounds[-1] + 1}+"


def describe(ids, rows, extra=None):
    if not ids:
        return {"sample_count": 0}
    lengths = [rows[sample_id]["char_length"] for sample_id in ids]
    class_counts = {}
    for sample_id in ids:
        label = rows[sample_id]["label_id"]
        class_counts[label] = class_counts.get(label, 0) + 1
    ordered = sorted(class_counts.items(), key=lambda item: -item[1])
    bins = {}
    for sample_id in ids:
        key = length_bin(rows[sample_id]["char_length"])
        bins[key] = bins.get(key, 0) + 1
    payload = {
        "sample_count": len(ids),
        "share_of_test": len(ids) / len(rows),
        "median_char_length": statistics.median(lengths),
        "mean_char_length": statistics.mean(lengths),
        "top_true_classes": "; ".join(f"{LABELS[label]}:{count}" for label, count in ordered[:3]),
        "length_bins": bins,
    }
    if extra:
        payload.update(extra)
    return payload


def plot(groups, plt, path_png, path_svg):
    keys = ["all_wrong", "nb_right_neural_wrong", "neural_right_nb_wrong"]
    titles = {"all_wrong": "所有 9 组模型都错", "nb_right_neural_wrong": "NB 对、7 组神经网络全错",
              "neural_right_nb_wrong": "NB 错、7 组神经网络全对"}
    colors = {"all_wrong": "#7f7f7f", "nb_right_neural_wrong": "#1f4e79",
              "neural_right_nb_wrong": "#c0504d"}
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.8), sharey=True)
    for axis, key in zip(axes, keys):
        counts = [groups[key]["class_counts"].get(index, 0) for index in range(10)]
        axis.bar(range(10), counts, color=colors[key])
        axis.set_title(f"{titles[key]}\n共 {groups[key]['sample_count']} 篇"
                       f"（{groups[key]['share_of_test'] * 100:.2f}%）", fontsize=9)
        axis.set_xticks(range(10))
        axis.set_xticklabels(LABELS, rotation=45, ha="right", fontsize=7)
        axis.grid(axis="y", linestyle=":", alpha=0.5)
    axes[0].set_ylabel("样本数")
    fig.suptitle("测试集跨家族错误重叠的类别分布", fontsize=11)
    fig.tight_layout()
    fig.savefig(path_png, dpi=200)
    fig.savefig(path_svg)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="跨家族错误重叠分析")
    parser.add_argument("--split", default="test")
    arguments = parser.parse_args()

    rows = {row["sample_id"]: row for row in read_rows(DATA / f"{arguments.split}.jsonl")}
    nb = load_scores(A_BEST["nb"], arguments.split)
    dt = load_scores(A_BEST["dt"], arguments.split)
    neural = {model: load_scores(model, arguments.split) for model in B_MODELS}
    ids = set(rows)
    for name, scores in [("nb", nb), ("dt", dt), *neural.items()]:
        if set(scores) != ids:
            raise SystemExit(f"{name} 的样本集合与公共 {arguments.split} 集合不一致")

    neural_wrong_all = {sample_id for sample_id in ids
                        if all(not scores[sample_id][2] for scores in neural.values())}
    neural_right_all = {sample_id for sample_id in ids
                        if all(scores[sample_id][2] for scores in neural.values())}
    qwen = neural["qwen25_05b_instruct_lora_r8_l512"]

    groups = {
        "all_wrong": {sample_id for sample_id in ids
                      if not nb[sample_id][2] and not dt[sample_id][2]
                      and sample_id in neural_wrong_all},
        "nb_right_neural_wrong": {sample_id for sample_id in ids
                                  if nb[sample_id][2] and sample_id in neural_wrong_all},
        "neural_right_nb_wrong": {sample_id for sample_id in ids
                                  if not nb[sample_id][2] and sample_id in neural_right_all},
        "qwen_wrong_nb_right": {sample_id for sample_id in ids
                                if qwen[sample_id][2] is False and nb[sample_id][2]},
        "nb_wrong_qwen_right": {sample_id for sample_id in ids
                                if not nb[sample_id][2] and qwen[sample_id][2]},
        "all_correct": {sample_id for sample_id in ids
                        if nb[sample_id][2] and dt[sample_id][2] and sample_id in neural_right_all},
    }
    summary = {}
    for name, sample_ids in groups.items():
        class_counts = {}
        for sample_id in sample_ids:
            label = rows[sample_id]["label_id"]
            class_counts[label] = class_counts.get(label, 0) + 1
        payload = describe(sample_ids, rows)
        payload["class_counts"] = class_counts
        summary[name] = payload

    csv_rows = []
    for name, payload in summary.items():
        csv_rows.append({"group": name, "sample_count": payload["sample_count"],
                         "share_of_test": round(payload["share_of_test"] * 100, 3),
                         "median_char_length": payload["median_char_length"],
                         "top_true_classes": payload["top_true_classes"],
                         "length_bins": "; ".join(f"{key}:{value}"
                                                  for key, value in sorted(payload["length_bins"].items()))})
    with (ROOT / "results" / "A_error_overlap.csv").open("w", encoding="utf-8-sig",
                                                         newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)

    # 样本级清单：优先给“NB 对、Qwen 错”，便于报告中举例并回查原文
    samples = []
    for group, ordering in (("nb_right_neural_wrong", "length"),
                            ("neural_right_nb_wrong", "length"),
                            ("all_wrong", "length")):
        for sample_id in sorted(groups[group], key=lambda item: rows[item]["char_length"]):
            samples.append({
                "group": group,
                "sample_id": sample_id,
                "true_label": LABELS[rows[sample_id]["label_id"]],
                "nb_prediction": LABELS[nb[sample_id][1]],
                "dt_prediction": LABELS[dt[sample_id][1]],
                "qwen_prediction": LABELS[qwen[sample_id][1]],
                "char_length": rows[sample_id]["char_length"],
                "text_prefix_120": rows[sample_id]["text"][:120].replace("\n", " "),
            })
    with (ROOT / "results" / "A_cross_family_error_samples.csv").open(
            "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(samples[0]))
        writer.writeheader()
        writer.writerows(samples)

    write_json(ROOT / "results" / "A_error_overlap.json", {
        "split": arguments.split,
        "a_best": A_BEST,
        "b_models": B_MODELS,
        "groups": {name: {key: value for key, value in payload.items()}
                   for name, payload in summary.items()},
        "note": "按协议第 8 节的三类错误抽样；样本可通过 sample_id 回查 data/processed/test.jsonl。",
    })

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib import font_manager
        for name in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC"):
            if any(name.lower() in font.name.lower() for font in font_manager.fontManager.ttflist):
                plt.rcParams["font.sans-serif"] = [name]
                break
        plt.rcParams["axes.unicode_minus"] = False
        figure_dir = ROOT / "results" / "figures"
        plot(summary, plt, figure_dir / "A_error_overlap.png", figure_dir / "A_error_overlap.svg")
        print("图已输出: results/figures/A_error_overlap.png", flush=True)
    except Exception as error:
        print(f"绘图跳过: {error}", flush=True)

    for name, payload in summary.items():
        print(f"{name:<26} n={payload['sample_count']:>5} "
              f"({payload['share_of_test'] * 100:5.2f}%)  中位长度={payload['median_char_length']:>6}  "
              f"{payload['top_true_classes']}", flush=True)


if __name__ == "__main__":
    main()