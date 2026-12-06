"""Draw the implemented experiment and its revised evaluation workflow."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, Rectangle

from common import ROOT


def draw():
    font_path = Path("C:/Windows/Fonts/msyh.ttc")
    if font_path.exists():
        font_manager.fontManager.addfont(str(font_path))
        plt.rcParams["font.family"] = font_manager.FontProperties(
            fname=str(font_path)).get_name()
    else:
        plt.rcParams["font.family"] = ["Noto Sans CJK SC", "DejaVu Sans"]
    plt.rcParams["svg.fonttype"] = "path"
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(figsize=(9.3, 7.1))
    fig.subplots_adjust(left=0.012, right=0.988, top=0.99, bottom=0.01)
    ax.set(xlim=(0, 100), ylim=(116, 0))
    ax.axis("off")
    ink = "#23333F"
    line = "#637583"

    def text(x, y, value, size=12, weight="normal", color=ink):
        ax.text(x, y, value, ha="center", va="center", fontsize=size,
                fontweight=weight, color=color, linespacing=1.55)

    def box(x, y, width, height, face="#F4F7F9", edge="#9AAAB5"):
        ax.add_patch(Rectangle((x, y), width, height, facecolor=face,
                               edgecolor=edge, linewidth=1.1))

    def arrow(start, end):
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>",
                                    mutation_scale=12, linewidth=1.1,
                                    color=line))

    def connector(points):
        xs, ys = zip(*points)
        ax.plot(xs, ys, color=line, linewidth=1.1)

    box(1, 1, 98, 13)
    text(50, 4.6, "统一数据：cnews 中文新闻（10 类）", 14, "bold")
    text(50, 9.9, "65,000 篇 → NFKC / 空白清洗、去重、标签冲突隔离 → 64,560 篇", 11.8)
    arrow((50, 14), (50, 18))

    box(1, 18, 98, 12)
    text(50, 21.7, "保留原始划分与统一 sample_id / data_version", 13, "bold")
    text(50, 26.4, "训练集 49,638     验证集 4,970     测试集 9,952", 12)
    connector([(50, 30), (50, 33), (17, 33)])
    connector([(50, 33), (83, 33)])
    for center in (17, 50, 83):
        arrow((center, 33), (center, 37))

    branches = [
        (1, "#EFF7F3", "#559179", "统计模型",
         ["jieba 分词 → Count / TF-IDF",
          "Count 上比较词频 / χ²",
          "文档频率 / ANOVA F / IG 筛选",
          "Multinomial NB / CART"]),
        (34, "#F0F5FB", "#6488B3", "词级神经网络",
         ["jieba 词表 50,002；截断 512 词",
          "300 维：随机 / fastText",
          "fastText 冻结或更新",
          "TextCNN / BiLSTM"]),
        (67, "#FBF5EA", "#B39857", "预训练模型",
         ["原生 Qwen tokenizer",
          "截断 512 个原生 token",
          "Qwen2.5-0.5B-Instruct",
          "LoRA（r=8）+ 分类头"]),
    ]
    for x, face, edge, title, rows in branches:
        box(x, 37, 32, 26, face, edge)
        text(x + 16, 41, title, 13.5, "bold")
        for y, row in zip((46.5, 51, 55.5, 60), rows):
            text(x + 16, y, row, 10.6)
        connector([(x + 16, 63), (x + 16, 66)])
    connector([(17, 66), (83, 66)])
    arrow((50, 66), (50, 70))

    box(1, 70, 98, 14)
    text(50, 73.8, "训练与选择：仅训练集拟合，按验证集 Macro-F1 选配置 / checkpoint", 12.4, "bold")
    text(50, 79.7, "冻结配置与模型 → 独立测试；词级网络运行种子 42 / 2026 / 3407", 11.8)
    arrow((50, 84), (50, 88))

    box(1, 88, 98, 23)
    text(50, 92, "统一评测与深入分析", 13.5, "bold")
    text(50, 97.5, "按 sample_id 对齐预测 → Macro-P / R / F1、Accuracy、Weighted-F1", 11.8)
    text(50, 102.5, "特征 / 词表示消融；词级网络三种子均值 ± 样本标准差；每类与长度分析", 11.3)
    text(50, 107.3, "固定 seed=42：配对 bootstrap / 预测交换检验、McNemar + Holm、错误分析", 11)
    text(50, 114.1, "注：图示为修订后的执行流程；历史测试提前评测的限制见正文。", 10, color="#566673")

    output = ROOT / "docs/figures"
    output.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "svg"):
        target = output / f"experiment_framework.{extension}"
        fig.savefig(target, dpi=320, facecolor="white")
        print(target)
    plt.close(fig)


if __name__ == "__main__":
    draw()
