"""Build the results table (results_table.md) and bar chart (results_bars.png) from logs/evalB_<tag>.csv.
No Unity needed.

  python make_results_table.py
  python make_results_table.py --tags random static a_v4 b1 b1_demoroom --labels "Random" "Static" "PPO A" "PPO B" "PPO B (demo room)"

Cells are mean +/- 95% confidence half-width over episodes (1.96 * std / sqrt(n)).
"""
import argparse
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def pm(series, scale=1.0, digits=1):
    s = series.dropna() * scale
    if len(s) == 0:
        return "n/a"
    return f"{s.mean():.{digits}f} ± {1.96 * s.std() / np.sqrt(len(s)):.{digits}f}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tags", nargs="+", default=["random", "static", "a_v4", "b1"])
    p.add_argument("--labels", nargs="+",
                   default=["Random", "Static camera", "PPO reward A (ground truth)", "PPO reward B (YOLO)"])
    a = p.parse_args()

    data = {}
    for tag, label in zip(a.tags, a.labels):
        path = f"logs/evalB_{tag}.csv"
        if os.path.exists(path):
            data[label] = pd.read_csv(path)
        else:
            print("missing:", path)
    if not data:
        return

    lines = ["| Policy | Episodes | GT visible (%) | YOLO detected (%) | Mean conf | False hits (%) | "
             "Steps to first detection (detected eps) |",
             "|---|---|---|---|---|---|---|"]
    for label, d in data.items():
        k = int(d["steps_to_first_detection"].notna().sum())
        lines.append(f"| {label} | {len(d)} | {pm(d['gt_visible_frac'], 100)} | {pm(d['detected_frac'], 100)} | "
                     f"{pm(d['mean_conf'], 1, 3)} | {pm(d['false_hit_frac'], 100)} | "
                     f"{pm(d['steps_to_first_detection'])} ({k}/{len(d)}) |")
    table = "\n".join(lines)
    with open("results_table.md", "w", encoding="utf-8") as f:
        f.write(table + "\n")
    print(table)

    labels = list(data)
    x, w = np.arange(len(labels)), 0.38
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for k, (col, name) in enumerate([("gt_visible_frac", "Target truly visible (ground truth)"),
                                     ("detected_frac", "YOLO detected (conf >= 0.5)")]):
        m = [100 * data[l][col].mean() for l in labels]
        e = [100 * 1.96 * data[l][col].std() / np.sqrt(len(data[l])) for l in labels]
        ax.bar(x + (k - 0.5) * w, m, w, yerr=e, capsize=3, label=name)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("% of steps")
    ax.set_ylim(0, 100)
    ax.set_title("Fraction of steps with the target visible / detected (50 episodes per policy)")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig("results_bars.png", dpi=200)
    print("Saved results_table.md and results_bars.png")


if __name__ == "__main__":
    main()
