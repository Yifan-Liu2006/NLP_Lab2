"""长度分箱表现分析（协议第 7 节）。

输入为公共评测器已经生成的 scored_predictions.csv（含 char_length），
不读取真实标签以外的任何信息，也不重新评价或选择配置。
分箱固定为 1-256 / 257-512 / 513-1024 / 1025+，每箱对全部 10 类求宏平均，
零分母记为 0，与公共评测口径一致。
"""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BINS = ((1, 256), (257, 512), (513, 1024), (1025, None))
BIN_LABELS = ("1-256", "257-512", "513-1024", "1025+")
N_CLASSES = 10


def bin_index(char_length):
    for idx, (low, high) in enumerate(BINS):
        if high is None or char_length <= high:
            return idx
    return len(BINS) - 1


def macro_metrics(truth, pred):
    tp = [0] * N_CLASSES
    fp = [0] * N_CLASSES
    fn = [0] * N_CLASSES
    for t, p in zip(truth, pred):
        if t == p:
            tp[t] += 1
        else:
            fp[p] += 1
            fn[t] += 1
    precision, recall, f1 = [], [], []
    for i in range(N_CLASSES):
        p = tp[i] / (tp[i] + fp[i]) if tp[i] + fp[i] else 0.0
        r = tp[i] / (tp[i] + fn[i]) if tp[i] + fn[i] else 0.0
        f = 2 * p * r / (p + r) if p + r else 0.0
        precision.append(p)
        recall.append(r)
        f1.append(f)
    return (sum(precision) / N_CLASSES, sum(recall) / N_CLASSES,
            sum(f1) / N_CLASSES)


def main():
    registry_path = ROOT / "results" / "experiment_registry_A.csv"
    with registry_path.open(encoding="utf-8-sig", newline="") as source:
        registry = list(csv.DictReader(source))

    rows = []
    coverage = []
    for entry in registry:
        run_id = entry["completed_run_ids"].split(";")[-1]
        if not run_id.endswith("_test"):
            continue
        path = ROOT / "results" / "runs" / run_id / "scored_predictions.csv"
        with path.open(encoding="utf-8-sig", newline="") as source:
            records = list(csv.DictReader(source))
        grouped = [[] for _ in BINS]
        for record in records:
            grouped[bin_index(int(record["char_length"]))].append(
                (int(record["true_label_id"]), int(record["pred_label_id"])))

        for idx, label in enumerate(BIN_LABELS):
            group = grouped[idx]
            truth = [item[0] for item in group]
            pred = [item[1] for item in group]
            macro_p, macro_r, macro_f1 = macro_metrics(truth, pred)
            rows.append({
                "model_id": entry["config"].split("/")[-1].replace(".json", ""),
                "run_id": run_id,
                "length_bin": label,
                "samples": len(group),
                "classes_present": len(set(truth)),
                "macro_precision": round(macro_p, 6),
                "macro_recall": round(macro_r, 6),
                "macro_f1": round(macro_f1, 6),
            })
        coverage.append({"run_id": run_id, "samples": len(records),
                         "bin_counts": [len(g) for g in grouped]})

    out_csv = ROOT / "results" / "A_length_bins.csv"
    with out_csv.open("w", encoding="utf-8-sig", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "status": "passed",
        "bins": list(BIN_LABELS),
        "configs": len(registry),
        "total_rows": len(rows),
        "coverage": coverage,
        "note": "宏平均对全部 10 类计算，零分母为 0；本表仅为描述性分析，不用于选模。",
    }
    (ROOT / "results" / "A_length_bins_summary.json").write_text(
        json.dumps(summary, ensure_ascii=True, indent=2), encoding="utf-8")

    focus = ("nb_count_chi2_k20000", "nb_count_full", "dt_count_frequency_k5000",
             "dt_count_full", "nb_tfidf_full_default")
    series_by_model = {
        model_id: [row for row in rows if row["model_id"] == model_id]
        for model_id in focus
    }
    series_by_model = {k: v for k, v in series_by_model.items() if v}

    fig_path = write_svg(series_by_model)
    print(json.dumps({"status": "passed", "csv": str(out_csv),
                      "figure": str(fig_path), "rows": len(rows)},
                     ensure_ascii=True))


def write_svg(series_by_model):
    """零依赖 SVG 折线图：收紧纵轴、图例外置、形状区分、端点标注。"""
    styles = (
        ("#185FA5", "circle"),
        ("#0F6E56", "square"),
        ("#D85A30", "triangle"),
        ("#BA7517", "diamond"),
        ("#7F77DD", "cross"),
    )
    left, right, top, bottom = 82, 600, 94, 330
    y_min, y_max = 78.0, 96.0

    def x_pos(i):
        return left + (right - left) * i / (len(BIN_LABELS) - 1)

    def y_pos(value):
        return bottom - (bottom - top) * (value - y_min) / (y_max - y_min)

    def marker(cx, cy, shape, color):
        size = 5
        if shape == "circle":
            return (f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{size}" fill="{color}"/>')
        if shape == "square":
            return (f'<rect x="{cx-size:.1f}" y="{cy-size:.1f}" width="{2*size}" '
                    f'height="{2*size}" rx="1" fill="{color}"/>')
        if shape == "triangle":
            return (f'<path d="M{cx:.1f},{cy-size-1:.1f} L{cx+size+1:.1f},'
                    f'{cy+size:.1f} L{cx-size-1:.1f},{cy+size:.1f} Z" fill="{color}"/>')
        if shape == "diamond":
            return (f'<path d="M{cx:.1f},{cy-size-1:.1f} L{cx+size+1:.1f},{cy:.1f} '
                    f'L{cx:.1f},{cy+size+1:.1f} L{cx-size-1:.1f},{cy:.1f} Z" '
                    f'fill="{color}"/>')
        return (f'<path d="M{cx-size:.1f},{cy-size:.1f} L{cx+size:.1f},{cy+size:.1f} '
                f'M{cx+size:.1f},{cy-size:.1f} L{cx-size:.1f},{cy+size:.1f}" '
                f'stroke="{color}" stroke-width="2" fill="none"/>')

    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 680 460" '
        'width="100%" role="img" font-family="system-ui, -apple-system, '
        "'Segoe UI', sans-serif\">",
        '<title>Macro-F1 by text length bin</title>',
        '<desc>Macro-F1 across four cleaned character length bins for five '
        'representative statistical models on the public test set.</desc>',
        '<rect x="40" y="12" width="600" height="436" rx="12" fill="#FAFAF8" '
        'stroke="#E5E3DC" stroke-width="0.5"/>',
        '<text x="60" y="38" font-size="15" font-weight="500" fill="#2C2C2A">'
        '文本长度分组表现</text>',
        '<text x="60" y="58" font-size="12" fill="#5F5E5A">'
        '测试集 · 10 类宏平均 Macro-F1 · 零分母为 0</text>',
    ]

    for tick in range(78, 97, 3):
        y = y_pos(tick)
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{right}" y2="{y:.1f}" '
                     f'stroke="#E5E3DC" stroke-width="0.5"/>')
        parts.append(f'<text x="{left - 10}" y="{y + 4:.1f}" text-anchor="end" '
                     f'font-size="11" fill="#5F5E5A">{tick}</text>')
    parts.append(f'<line x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}" '
                 f'stroke="#B4B2A9" stroke-width="0.5"/>')
    parts.append(f'<text x="60" y="{top - 12}" font-size="11" fill="#888780">'
                 'Macro-F1 (%)</text>')

    for i, label in enumerate(BIN_LABELS):
        parts.append(f'<text x="{x_pos(i):.1f}" y="{bottom + 20}" '
                     f'text-anchor="middle" font-size="12" fill="#5F5E5A">{label}</text>')
    parts.append(f'<text x="364" y="{bottom + 40}" text-anchor="middle" '
                 f'font-size="11" fill="#888780">清洗后字符数分箱</text>')

    for (color, shape), (model_id, series) in zip(styles, series_by_model.items()):
        points = " ".join(f"{x_pos(i):.1f},{y_pos(row['macro_f1'] * 100):.1f}"
                          for i, row in enumerate(series))
        parts.append(f'<polyline points="{points}" fill="none" stroke="{color}" '
                     f'stroke-width="2" stroke-linejoin="round"/>')
        for i, row in enumerate(series):
            cx, cy = x_pos(i), y_pos(row["macro_f1"] * 100)
            parts.append(marker(cx, cy, shape, color))

    label_specs = []
    for (color, shape), (model_id, series) in zip(styles, series_by_model.items()):
        last = series[-1]
        label_specs.append({
            "y": y_pos(last["macro_f1"] * 100),
            "text": f'{last["macro_f1"]*100:.2f}',
            "color": color,
        })
    label_specs.sort(key=lambda item: item["y"])
    placed = []
    for spec in label_specs:
        y = spec["y"]
        if placed and y - placed[-1] < 13:
            y = placed[-1] + 13
        placed.append(y)
    for spec, y in zip(label_specs, placed):
        parts.append(f'<line x1="{right + 4:.1f}" y1="{spec["y"]:.1f}" '
                     f'x2="{right + 10:.1f}" y2="{y:.1f}" stroke="{spec["color"]}" '
                     f'stroke-width="0.8"/>')
        parts.append(f'<text x="{right + 13:.1f}" y="{y + 3.5:.1f}" '
                     f'font-size="10.5" fill="{spec["color"]}">{spec["text"]}</text>')

    legend_rows = (
        ("nb_count_chi2_k20000", "NB 卡方 K=20000"),
        ("nb_count_full", "NB 无筛选"),
        ("dt_count_frequency_k5000", "DT 词频 K=5000"),
        ("dt_count_full", "DT 无筛选"),
        ("nb_tfidf_full_default", "NB TF-IDF 基线"),
    )
    for row, (model_id, legend_text) in enumerate(legend_rows):
        if model_id not in series_by_model:
            continue
        color, shape = styles[row]
        lx = 64 + (row % 3) * 190
        ly = 398 + (row // 3) * 22
        parts.append(marker(lx + 6, ly - 4, shape, color))
        parts.append(f'<text x="{lx + 18}" y="{ly}" font-size="11" '
                     f'fill="#444441">{legend_text}</text>')

    parts.append('</svg>')
    fig_path = ROOT / "results" / "figures" / "A_length_bins.svg"
    fig_path.write_text("\n".join(parts), encoding="utf-8")
    return fig_path


if __name__ == "__main__":
    main()
