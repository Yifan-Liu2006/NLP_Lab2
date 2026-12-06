"""Plot the question-driven report framework without modifying frozen scripts."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, Rectangle

from common import ROOT


def draw():
    font = Path("C:/Windows/Fonts/simsun.ttc")
    font_manager.fontManager.addfont(str(font))
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams["svg.fonttype"] = "path"
    fig, ax = plt.subplots(figsize=(12, 3.35))
    fig.subplots_adjust(left=0.008, right=0.992, top=0.98, bottom=0.03)
    ax.set(xlim=(0, 120), ylim=(0, 34))
    ax.axis("off")

    def box(x, y, w, h, text, color="#F2F5F6"):
        ax.add_patch(Rectangle((x, y), w, h, facecolor=color, edgecolor="#52606A", linewidth=1))
        ax.text(x+w/2, y+h/2, text, ha="center", va="center", fontsize=13, linespacing=1.45)

    def arrow(a, b):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=12, color="#52606A"))

    box(1, 24, 118, 9, "统一新闻样本与标签 → 训练集拟合 → 验证集选模 → 冻结后测试 → 统一 Macro-P / R / F1")
    labels = [
        "问题1：性能与可靠性\nNB / DT / TextCNN\nBiLSTM / Qwen；三种子与配对",
        "问题2：稀疏特征取舍\n词频 / χ² / IG；特征数 K\n分类表现、特征分布与成本",
        "问题3：外部向量为何退步\n随机 / 冻结 / 更新\n尺度控制：只改全局范数",
        "问题4：粒度与输入预算\n词 / 字符 / BPE；TextCNN\n512 token 对照同一原文前缀",
    ]
    for i, text in enumerate(labels):
        x = 1 + 30*i
        box(x, 5, 28, 15, text, ["#EFF6F1", "#F3F3FA", "#FFF5EA", "#EEF5FA"][i])
        arrow((x+14, 24), (x+14, 20))
        if i < 3:
            arrow((x+28, 12.5), (x+30, 12.5))
    ax.text(60, 1.6, "后续实验解释基线现象，不重新选择主模型；历史测试已查看，拓展均为探索性分析。",
            ha="center", va="center", fontsize=12)
    out = ROOT / "docs/figures"
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(out / f"research_framework.{ext}", dpi=260, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    draw()
