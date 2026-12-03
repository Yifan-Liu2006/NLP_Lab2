"""A 端补充分析：MultinomialNB 平滑参数 alpha × 输入表示的交互。

动机（验证集观察到的现象）：默认 alpha=1.0 时 TF-IDF 明显劣于 Count，这与常见经验相反。
MultinomialNB 的对数计数与 L2 归一化的 TF-IDF 存在尺度不匹配，alpha 同时充当平滑与尺度
校正。本脚本在两个表示上扫 alpha，把“表示差异”拆成“表示本身的差异”和“平滑参数的交互”，
避免把超参数不匹配误读成特征表示的结论。

同时把 alpha 搜索在原登记空间（0.1–2.0）边界处向左扩展（0.01/0.02/0.05），验证是否继续提升。

输出：
  results/A_alpha_sweep.csv
  results/figures/A_alpha_curve.png / .svg
"""

import argparse
import csv
import sys
import time
from pathlib import Path

from common import ROOT, read_json, write_json

sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

import train_statistical as ts
from run_statistical_matrix import CONFIG_DIR, LOG_PATH, RECORD_DIR, RUN_ROOT, SEED, make_config, write_config

SWEEP_DIR = CONFIG_DIR / "sweep"
ALPHAS_COUNT = (0.01, 0.02, 0.05)
ALPHAS_INTERACTION = {"count": (0.01, 0.02, 0.05, 0.1, 1.0),
                      "tfidf": (0.01, 0.05, 0.1, 0.3, 1.0)}


def run_point(representation, alpha, force):
    model_id = f"sweep_nb_{representation}_alpha{alpha:g}"
    path = SWEEP_DIR / f"{model_id}.json"
    write_config(path, make_config(
        model_id, "A10", "nb", representation, {"alpha": alpha, "fit_prior": True},
        description=(f"平滑参数×表示交互：MultinomialNB alpha={alpha:g}，{representation}，无筛选"),
        search_space="alpha sweep; validation only, no test evaluation"))
    run_id = f"{model_id}_s{SEED}_val"
    metrics_path = RUN_ROOT / run_id / "metrics.json"
    if metrics_path.exists() and not force:
        return read_json(metrics_path)["metrics"], read_json(RECORD_DIR / f"{model_id}.json")
    record, metrics = None, None
    record = ts.run(path, ROOT / "data" / "processed", ROOT / "data" / "word_cache",
                    ROOT / "results" / "predictions", RECORD_DIR, SEED, True, RUN_ROOT,
                    ("val",), shared=None, selected_terms_dir=ROOT / "results" / "feature_selection")
    metrics = read_json(RUN_ROOT / run_id / "metrics.json")["metrics"]
    return metrics, record


def main():
    parser = argparse.ArgumentParser(description="alpha × 表示交互分析")
    parser.add_argument("--force", action="store_true")
    arguments = parser.parse_args()
    rows = []
    started = time.perf_counter()
    for representation, alphas in ALPHAS_INTERACTION.items():
        for alpha in alphas:
            metrics, _ = run_point(representation, alpha, arguments.force)
            rows.append({"representation": representation, "alpha": alpha,
                         "val_macro_f1": metrics["macro_f1"],
                         "val_accuracy": metrics["accuracy"],
                         "val_macro_precision": metrics["macro_precision"],
                         "val_macro_recall": metrics["macro_recall"]})
            print(f"{representation:<6} alpha={alpha:<5g} val_macro_f1={metrics['macro_f1']:.6f}",
                  flush=True)
    path = ROOT / "results" / "A_alpha_sweep.csv"
    with path.open("w", encoding="utf-8-sig", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"已写入 {path}，用时 {time.perf_counter() - started:.1f}s", flush=True)
    plot(rows)
    decision = decide(rows)
    write_json(ROOT / "results" / "A_alpha_decision.json", decision)
    print(decision, flush=True)


def decide(rows):
    """给出是否需要在 0.1 以下重新冻结 alpha 的建议。"""
    count_rows = sorted([row for row in rows if row["representation"] == "count"],
                        key=lambda row: row["val_macro_f1"], reverse=True)
    best = count_rows[0]
    baseline = next(row for row in count_rows if abs(row["alpha"] - 0.1) < 1e-9) \
        if any(abs(row["alpha"] - 0.1) < 1e-9 for row in count_rows) else None
    gain = None if baseline is None else best["val_macro_f1"] - baseline["val_macro_f1"]
    return {"best_count_alpha": best["alpha"], "best_count_val_macro_f1": best["val_macro_f1"],
            "alpha_0.1_val_macro_f1": None if baseline is None else baseline["val_macro_f1"],
            "gain_over_0.1": gain,
            "refreeze_rule": "gain_over_0.1 > 0.003 时重新冻结并重跑 NB 消融组"}


def plot(rows):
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
        fig, axis = plt.subplots(figsize=(6.6, 4.2))
        for representation, color in (("count", "#1f4e79"), ("tfidf", "#c0504d")):
            points = sorted([row for row in rows if row["representation"] == representation],
                            key=lambda row: row["alpha"])
            axis.plot([row["alpha"] for row in points], [row["val_macro_f1"] * 100 for row in points],
                      marker="o", color=color, label=representation.upper())
        axis.set_xscale("log")
        axis.set_xlabel("MultinomialNB alpha（对数刻度）")
        axis.set_ylabel("验证集 Macro-F1 (%)")
        axis.set_title("平滑参数与输入表示的交互")
        axis.grid(linestyle=":", alpha=0.5)
        axis.legend()
        fig.tight_layout()
        figure_dir = ROOT / "results" / "figures"
        figure_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(figure_dir / "A_alpha_curve.png", dpi=200)
        fig.savefig(figure_dir / "A_alpha_curve.svg")
        plt.close(fig)
        print("图已输出: results/figures/A_alpha_curve.png", flush=True)
    except Exception as error:
        print(f"绘图跳过: {error}", flush=True)


if __name__ == "__main__":
    main()