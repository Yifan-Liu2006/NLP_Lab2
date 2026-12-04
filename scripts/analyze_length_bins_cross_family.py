"""跨家族长度分箱对比（协议第 7 节补充）。

B 端逐样本预测交接后，把长度分组表现从 A 端 30 个配置扩展到
A 端两个最优统计模型 + B 端七组模型，共 9 个模型在同一批 9,952 条
测试样本上的对比。仍为描述性分析，不参与选模。

口径与 analyze_length_bins.py 完全一致：固定四个字符数分箱，
每箱对全部 10 类求宏平均，零分母记为 0。
"""

import csv
import json
from pathlib import Path

from analyze_length_bins import ROOT, BIN_LABELS, bin_index, macro_metrics

MODELS = (
    ("nb_count_chi2_k20000_s42_test", "NB 卡方 K=20000（A 最优）", "#185FA5", "circle"),
    ("dt_count_frequency_k5000_s42_test", "DT 词频 K=5000（A 最优）", "#BA7517", "diamond"),
    ("textcnn_random_d300_l512_s42_test", "TextCNN 随机向量", "#0F6E56", "square"),
    ("textcnn_fasttext_frozen_d300_l512_s42_test", "TextCNN 外部向量冻结", "#85B7EB", "square"),
    ("textcnn_fasttext_trainable_d300_l512_s42_test", "TextCNN 外部向量更新", "#378ADD", "square"),
    ("bilstm_random_d300_l512_s42_test", "BiLSTM 随机向量", "#993C1D", "triangle"),
    ("bilstm_fasttext_frozen_d300_l512_s42_test", "BiLSTM 外部向量冻结", "#F0997B", "triangle"),
    ("bilstm_fasttext_trainable_d300_l512_s42_test", "BiLSTM 外部向量更新", "#D85A30", "triangle"),
    ("qwen05_lora_r8_l512_s42_test", "Qwen2.5-0.5B LoRA", "#534AB7", "cross"),
)

FOCUS = (
    "nb_count_chi2_k20000_s42_test",
    "dt_count_frequency_k5000_s42_test",
    "textcnn_random_d300_l512_s42_test",
    "bilstm_fasttext_trainable_d300_l512_s42_test",
    "qwen05_lora_r8_l512_s42_test",
)


def collect():
    rows = []
    bin_counts = None
    for run_id, label, color, shape in MODELS:
        path = ROOT / "results" / "runs" / run_id / "scored_predictions.csv"
        with path.open(encoding="utf-8-sig", newline="") as source:
            records = list(csv.DictReader(source))
        grouped = [[] for _ in BIN_LABELS]
        for record in records:
            grouped[bin_index(int(record["char_length"]))].append(
                (int(record["true_label_id"]), int(record["pred_label_id"])))
        if bin_counts is None:
            bin_counts = [len(g) for g in grouped]
        for idx, name in enumerate(BIN_LABELS):
            group = grouped[idx]
            macro_p, macro_r, macro_f1 = macro_metrics(
                [item[0] for item in group], [item[1] for item in group])
            rows.append({
                "run_id": run_id,
                "model_label": label,
                "length_bin": name,
                "samples": len(group),
                "classes_present": len({item[0] for item in group}),
                "macro_precision": round(macro_p, 6),
                "macro_recall": round(macro_r, 6),
                "macro_f1": round(macro_f1, 6),
            })
    return rows, bin_counts


def marker(cx, cy, shape, color):
    size = 5
    if shape == "circle":
        return f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{size}" fill="{color}"/>'
    if shape == "square":
        return (f'<rect x="{cx-size:.1f}" y="{cy-size:.1f}" width="{2*size}" '
                f'height="{2*size}" rx="1" fill="{color}"/>')
    if shape == "triangle":
        return (f'<path d="M{cx:.1f},{cy-size-1:.1f} L{cx+size+1:.1f},{cy+size:.1f} '
                f'L{cx-size-1:.1f},{cy+size:.1f} Z" fill="{color}"/>')
    if shape == "diamond":
        return (f'<path d="M{cx:.1f},{cy-size-1:.1f} L{cx+size+1:.1f},{cy:.1f} '
                f'L{cx:.1f},{cy+size+1:.1f} L{cx-size-1:.1f},{cy:.1f} Z" fill="{color}"/>')
    return (f'<path d="M{cx-size:.1f},{cy-size:.1f} L{cx+size:.1f},{cy+size:.1f} '
            f'M{cx+size:.1f},{cy-size:.1f} L{cx-size:.1f},{cy+size:.1f}" '
            f'stroke="{color}" stroke-width="2" fill="none"/>')


def write_svg(rows):
    left, right, top, bottom = 82, 590, 100, 336
    y_min, y_max = 76.0, 100.0
    x_pos = lambda i: left + (right - left) * i / (len(BIN_LABELS) - 1)
    y_pos = lambda v: bottom - (bottom - top) * (v - y_min) / (y_max - y_min)

    meta = {run_id: (label, color, shape) for run_id, label, color, shape in MODELS}
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 680 470" width="100%" '
        'role="img" font-family="system-ui, -apple-system, \'Segoe UI\', sans-serif">',
        '<title>Cross-family Macro-F1 by text length bin</title>',
        '<desc>Nine models compared across four cleaned character length bins '
        'on the public test set.</desc>',
        '<rect x="40" y="12" width="600" height="446" rx="12" fill="#FAFAF8" '
        'stroke="#E5E3DC" stroke-width="0.5"/>',
        '<text x="60" y="38" font-size="15" font-weight="500" fill="#2C2C2A">'
        '跨家族长度分组表现</text>',
        '<text x="60" y="58" font-size="12" fill="#5F5E5A">'
        '测试集 · 同一批 9,952 篇 · 10 类宏平均 Macro-F1 · 零分母为 0</text>',
    ]
    for tick in range(76, 101, 4):
        y = y_pos(tick)
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{right}" y2="{y:.1f}" '
                     f'stroke="#E5E3DC" stroke-width="0.5"/>')
        parts.append(f'<text x="{left-10}" y="{y+4:.1f}" text-anchor="end" '
                     f'font-size="11" fill="#5F5E5A">{tick}</text>')
    parts.append(f'<line x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}" '
                 f'stroke="#B4B2A9" stroke-width="0.5"/>')
    parts.append(f'<text x="60" y="{top-12}" font-size="11" fill="#888780">'
                 'Macro-F1 (%)</text>')
    for i, name in enumerate(BIN_LABELS):
        parts.append(f'<text x="{x_pos(i):.1f}" y="{bottom+20}" text-anchor="middle" '
                     f'font-size="12" fill="#5F5E5A">{name}</text>')
    parts.append(f'<text x="364" y="{bottom+40}" text-anchor="middle" '
                 f'font-size="11" fill="#888780">清洗后字符数分箱</text>')

    for run_id in FOCUS:
        series = [r for r in rows if r["run_id"] == run_id]
        label, color, shape = meta[run_id]
        points = " ".join(f"{x_pos(i):.1f},{y_pos(r['macro_f1']*100):.1f}"
                          for i, r in enumerate(series))
        parts.append(f'<polyline points="{points}" fill="none" stroke="{color}" '
                     f'stroke-width="2" stroke-linejoin="round"/>')
        for i, r in enumerate(series):
            parts.append(marker(x_pos(i), y_pos(r["macro_f1"] * 100), shape, color))

    specs = []
    for run_id in FOCUS:
        series = [r for r in rows if r["run_id"] == run_id]
        label, color, shape = meta[run_id]
        specs.append({"y": y_pos(series[-1]["macro_f1"] * 100),
                      "text": f'{series[-1]["macro_f1"]*100:.2f}',
                      "color": color, "label": label})
    specs.sort(key=lambda s: s["y"])
    placed = []
    for s in specs:
        y = s["y"]
        if placed and y - placed[-1] < 13:
            y = placed[-1] + 13
        placed.append(y)
    for s, y in zip(specs, placed):
        parts.append(f'<line x1="{right+4}" y1="{s["y"]:.1f}" x2="{right+10}" '
                     f'y2="{y:.1f}" stroke="{s["color"]}" stroke-width="0.8"/>')
        parts.append(f'<text x="{right+13}" y="{y+3.5:.1f}" font-size="10.5" '
                     f'fill="{s["color"]}">{s["text"]}</text>')

    for idx, run_id in enumerate(FOCUS):
        label, color, shape = meta[run_id]
        lx = 60 + (idx % 3) * 195
        ly = 398 + (idx // 3) * 22
        parts.append(marker(lx + 6, ly - 4, shape, color))
        parts.append(f'<text x="{lx+18}" y="{ly}" font-size="10.5" '
                     f'fill="#444441">{label}</text>')
    parts.append('</svg>')
    path = ROOT / "results" / "figures" / "A_length_bins_cross_family.svg"
    path.write_text("\n".join(parts), encoding="utf-8")
    return path


def main():
    rows, bin_counts = collect()
    out = ROOT / "results" / "A_length_bins_cross_family.csv"
    with out.open("w", encoding="utf-8-sig", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    by_run = {}
    for r in rows:
        by_run.setdefault(r["run_id"], []).append(r["macro_f1"] * 100)
    summary = {
        "status": "passed",
        "models": len(MODELS),
        "rows": len(rows),
        "bins": list(BIN_LABELS),
        "bin_sample_counts": bin_counts,
        "per_model_macro_f1_percent": {
            r: [round(v, 2) for v in vals] for r, vals in by_run.items()
        },
        "note": "描述性分析，不参与选模；B 端词级模型为 512 词前缀截断、Qwen 为 512 token 前缀截断，长文本箱存在输入覆盖差异。",
    }
    (ROOT / "results" / "A_length_bins_cross_family_summary.json").write_text(
        json.dumps(summary, ensure_ascii=True, indent=2), encoding="utf-8")
    figure = write_svg(rows)
    print(json.dumps({"status": "passed", "csv": str(out),
                      "figure": str(figure), "rows": len(rows)}, ensure_ascii=True))


if __name__ == "__main__":
    main()
