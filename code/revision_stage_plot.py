"""Plot decision attribution for representative exact two-cut workflows."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


BLUE = "#1373A6"
ORANGE = "#B85123"
GREEN = "#448375"
GRAY = "#595C63"


def plot(results, destination):
    data = results["two_cut_cases"]
    examples = [
        ("sipu-compound", "MST/D-WCNN25", "Compound\nWCNN25"),
        ("fcps-target", "ITM", "Target\nITM"),
        ("glass", "MST/D-WCNN25 min1", "Glass\nWCNN25, $b=1$"),
        ("milaan9-zoo", "MST/D-WCNN25 min1", "Zoo\nWCNN25, $b=1$"),
    ]
    matplotlib.rcParams.update({"font.family": "Times New Roman", "font.size": 9,
                               "axes.linewidth": .55, "pdf.fonttype": 42})
    figure, axes = plt.subplots(1, figsize=(157/25.4, 50/25.4))
    figure.subplots_adjust(left=.17, right=.983, bottom=.255, top=.80)
    entries = [
        ("any_parent", BLUE, "o", "Any parent"),
        ("same_parent", ORANGE, "s", "Actual parent"),
        ("after_observed_cut", GREEN, "v", "Actual edge"),
        ("actual_f1", GRAY, "D", "Final outcome"),
    ]
    for i, (dataset, method, _) in enumerate(examples):
        row = next(x for x in data if x["dataset"] == dataset and x["method"] == method)
        xs = [row[key] for key, *_ in entries]
        ys = [i + offset for offset in (-.24, -.08, .08, .24)]
        axes.plot(xs, ys, color="#989DA2", lw=.8, zorder=2)
        for (key, color, marker, _), y in zip(entries, ys, strict=True):
            axes.scatter(row[key], y, s=17, color=color, marker=marker,
                         linewidth=.45, edgecolor="white", zorder=3)
    legend = [Line2D([0], [0], color=c, marker=m, markersize=4, lw=0, label=label)
              for _, c, m, label in entries]
    axes.legend(handles=legend, ncol=4, frameon=False, borderpad=0, columnspacing=1.1,
                loc="lower center", bbox_to_anchor=(.5, 1.03), handlelength=1)
    axes.set(yticks=range(len(examples)), yticklabels=[lab for _, _, lab in examples],
             ylim=(len(examples)-.48, -.55), xlim=(-.018, .84),
             xticks=[0,.1,.2,.3,.4,.5,.6,.7,.8], xlabel="Minority F1")
    for x in [0,.1,.2,.3,.4,.6,.7,.8]:
        axes.axvline(x, zorder=0, lw=.45, color="#D8DCE0")
    axes.axvline(.5, zorder=1, lw=.65, color="#787C80", linestyle=(0,(3,2)))
    axes.spines[["top","right","left"]].set_visible(False)
    axes.tick_params(axis="y", length=0, pad=5)
    axes.tick_params(axis="x", length=2.5)
    for extension in ("pdf", "png"):
        figure.savefig(destination.with_suffix(f".{extension}"), dpi=300)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    plot(json.loads(args.results.read_text()), args.destination)
