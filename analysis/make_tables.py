"""Generate LaTeX tables from downloaded results/*.json -> paper/tab/*.tex."""
import glob
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
OUT = os.path.join(HERE, "..", "paper", "tab")
CLASSES = ["Normal", "Talking", "Yawning"]

MAIN_ROWS = [
    ("Frame-CNN~(B1)", "none", "appearance", ["frame_cnn"]),
    ("Mean-Pool~(B2)", "orderless", "appearance", ["mean_pool"]),
    ("CNN+LSTM~(B3)", "causal", "appearance", ["cnn_lstm"]),
    ("CNN+TCN~(B4)", "causal", "appearance", ["cnn_tcn"]),
    ("Geo-TCN~(B5)", "causal", "geometry", ["geo_tcn"]),
    ("App-Attn~(B6)", "causal", "appearance", ["app_attn"]),
    ("GTF-Net$^\\dagger$", "causal", "appearance+geometry", ["gtfnet"]),
]

ABLATION_ROWS = [
    ("Gated fusion (full, $T{=}30$)", None, ["gtfnet"]),
    ("\\quad Concat fusion", None, ["gtfnet_concat"]),
    ("\\quad Sum fusion", None, ["gtfnet_sum"]),
    ("\\quad Bidirectional attention", None, ["gtfnet_bi"]),
    ("\\quad Window $T{=}15$", None, ["gtfnet_T15"]),
    ("\\quad Geometry: EAR only", None, ["gtfnet_geo_ear"]),
]


def load_runs(prefix):
    paths = sorted(glob.glob(os.path.join(RES, prefix + "_s[0-9].json")))
    return [json.load(open(p)) for p in paths]


def fmt(xs, pct=True, prec=1):
    if len(xs) == 0:
        return "--"
    m = 100 * np.mean(xs) if pct else np.mean(xs)
    if len(xs) == 1:
        return "%.1f" % m
    s = 100 * np.std(xs, ddof=1) if pct else np.std(xs, ddof=1)
    return "%.1f$\\pm$%.1f" % (m, s)


def run_metrics(runs):
    acc = [r["test"]["acc"] for r in runs]
    f1 = [r["test"]["macro_f1"] for r in runs]
    vac = [r["test_video"]["video_acc"] for r in runs]
    yawn_rec = [r["test"]["per_class"]["2"]["recall"] for r in runs]
    return acc, f1, vac, yawn_rec


def best_bold(runs_list, key):
    vals = []
    for runs in runs_list:
        vals.append(np.mean([r["test"][key] for r in runs]) if runs else -1.0)
    return int(np.argmax(vals))


def main_table():
    data = []
    for disp, temporal, stream, prefixes in MAIN_ROWS:
        runs = load_runs(prefixes[0])
        data.append((disp, temporal, stream, runs))
    # bold best macro-F1 & acc among all
    fi = best_bold([d[3] for d in data], "macro_f1")
    ai = best_bold([d[3] for d in data], "acc")
    yawn_vals = [np.mean([r["test"]["per_class"]["2"]["recall"] for r in d[3]])
                 if d[3] else -1.0 for d in data]
    yi = int(np.argmax(yawn_vals))
    lines = [
        "\\begin{tabular}{@{}lcccc@{}}",
        "\\toprule",
        "Method & Acc & Macro-F1 & Video Acc & Yawn Rec \\\\",
        "\\midrule",
    ]
    for i, (disp, temporal, stream, runs) in enumerate(data):
        acc, f1, vac, yr = run_metrics(runs)
        acc_s = fmt(acc)
        f1_s = fmt(f1)
        vac_s = fmt(vac)
        yr_s = fmt(yr)
        if i == ai:
            acc_s = "\\textbf{%s}" % acc_s
        if i == fi:
            f1_s = "\\textbf{%s}" % f1_s
        if i == yi:
            yr_s = "\\textbf{%s}" % yr_s
        lines.append("%s & %s & %s & %s & %s \\\\" % (disp, acc_s, f1_s, vac_s, yr_s))
    lines += ["\\bottomrule", "\\end{tabular}"]
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "main.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")

    # summary json for prose
    summary = {}
    for disp, temporal, stream, runs in data:
        if not runs:
            continue
        acc, f1, vac, yr = run_metrics(runs)
        summary[disp] = {
            "acc": float(np.mean(acc)), "acc_std": float(np.std(acc, ddof=1)) if len(acc) > 1 else 0.0,
            "f1": float(np.mean(f1)), "f1_std": float(np.std(f1, ddof=1)) if len(f1) > 1 else 0.0,
            "video_acc": float(np.mean(vac)),
            "yawn_recall": float(np.mean(yr)),
            "n_seeds": len(runs),
        }
    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)


def ablation_table():
    lines = [
        "\\begin{tabular}{@{}lcc@{}}",
        "\\toprule",
        "Variant & Acc & Macro-F1 \\\\",
        "\\midrule",
    ]
    for disp, _, prefixes in ABLATION_ROWS:
        runs = []
        if prefixes is None:
            continue
        for p in prefixes:
            for path in sorted(glob.glob(os.path.join(RES, p + "_s[0-9].json"))):
                runs.append(json.load(open(path)))
        if not runs:
            lines.append("%s & -- & -- \\\\" % disp)
            continue
        acc = [r["test"]["acc"] for r in runs]
        f1 = [r["test"]["macro_f1"] for r in runs]
        lines.append("%s & %s & %s \\\\" % (disp, fmt(acc), fmt(f1)))
    lines += ["\\bottomrule", "\\end{tabular}"]
    with open(os.path.join(OUT, "ablation.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")


def efficiency_table():
    path = os.path.join(RES, "efficiency.json")
    if not os.path.exists(path):
        return
    eff = json.load(open(path))
    order = ["frame_cnn", "mean_pool", "cnn_lstm", "cnn_tcn", "geo_tcn",
             "app_attn", "gtfnet"]
    names = {
        "frame_cnn": "Frame-CNN", "mean_pool": "Mean-Pool", "cnn_lstm": "CNN+LSTM",
        "cnn_tcn": "CNN+TCN", "geo_tcn": "Geo-TCN", "app_attn": "App-Attn",
        "gtfnet": "GTF-Net$^\\dagger$",
    }
    lines = [
        "\\begin{tabular}{@{}lcccc@{}}",
        "\\toprule",
        "Method & Params (M) & MACs (G) & Latency (ms) & FPS \\\\",
        "\\midrule",
    ]
    for k in order:
        if k not in eff:
            continue
        e = eff[k]
        lines.append("%s & %.1f & %.1f & %.1f & %.0f \\\\" % (
            names[k], e["params"] / 1e6, e["macs"] / 1e9, e["window_ms"],
            e["fps"]))
    lines += ["\\bottomrule", "\\end{tabular}"]
    with open(os.path.join(OUT, "efficiency.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main_table()
    ablation_table()
    efficiency_table()
    print("tables written to", OUT)
