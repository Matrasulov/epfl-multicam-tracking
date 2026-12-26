"""Draw docs/benchmark-{light,dark}.svg from BENCHMARK.md."""
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
TITLE = "Three of the four setups reach 97% IDF1 with no ID switches"
DEFAULT = ("yolo11s", "msmt17")
NAMES = {"yolo11s": "YOLO11s", "yolo26m": "YOLO26m",
         "msmt17": "MSMT17", "imagenet": "ImageNet"}
PANELS = [("IDF1", "higher is better"), ("MOTA", "higher is better"),
          ("Precision", "higher is better"), ("Recall", "higher is better"),
          ("ID switches", "lower is better"), ("IDs", "6 is correct")]
# background, text, secondary text, grid, default setup, other setups
THEMES = {"light": ("#ffffff", "#191919", "#666666", "#e7e7e7", "#257de0", "#9a9a9a"),
          "dark": ("#191919", "#efefef", "#9c9c9c", "#303030", "#338ced", "#7d7d7d")}


def read_rows():
    """Rows of the accuracy table as dicts, best IDF1 first."""
    text = (HERE.parent / "BENCHMARK.md").read_text().split("## Accuracy")[1]
    table = re.findall(r"^\|(.+)\|$", text.split("\n## ")[0], re.M)
    cells = [[c.strip(" *") for c in line.split("|")] for line in table]
    rows = [dict(zip(cells[0], c)) for c in cells[2:]]
    return sorted(rows, key=lambda r: -float(r["IDF1"].rstrip("%")))


def draw(rows, theme):
    bg, ink, muted, grid, accent, gray = THEMES[theme]
    fig, axes = plt.subplots(1, 6, figsize=(11, 3.9), facecolor=bg)
    fig.subplots_adjust(left=.175, right=.985, top=.68, bottom=.13, wspace=.16)
    for ax, (metric, note) in zip(axes, PANELS):
        percent = "%" in rows[0][metric]
        if percent:
            ax.set_xlim(68, 104)
            ax.set_xticks([70, 80, 90, 100])
        elif metric == "IDs":
            ax.set_xlim(4.5, 9)
            ax.set_xticks([5, 6, 7, 8])
            ax.axvline(6, color=muted, lw=1, zorder=1)
        else:
            ax.set_xlim(-.9, 8)
            ax.set_xticks([0, 3, 6])
        ax.set_ylim(len(rows) - .5, -.6)
        ax.set_yticks([])
        ax.set_facecolor(bg)
        ax.tick_params(length=0, labelsize=9, colors=muted)
        ax.spines[:].set_visible(False)
        for y, row in enumerate(rows):
            is_default = (row["Detector"], row["OSNet weights"]) == DEFAULT
            weight = "bold" if is_default else "normal"
            x = float(row[metric].rstrip("%"))
            ax.axhline(y, color=grid, lw=1, zorder=0)
            ax.plot(x, y, "o", ms=10, color=accent if is_default else gray,
                    mec=bg, mew=1.5, zorder=3)
            ax.text(x, y - .24, row[metric], ha="center", va="bottom", fontsize=10.5,
                    color=ink, fontweight=weight, zorder=4,
                    bbox={"fc": bg, "ec": "none", "pad": 1.5})
            if ax is axes[0]:
                side = {"transform": ax.get_yaxis_transform(), "ha": "right",
                        "va": "center"}
                ax.text(-.08, y, f"{NAMES[row['Detector']]} + "
                        f"{NAMES[row['OSNet weights']]}", fontsize=11, color=ink,
                        fontweight=weight, **side)
                if is_default:
                    ax.text(-.08, y + .3, "default", fontsize=9.5, color=muted, **side)
        ax.text(0, 1.15, "Global IDs" if metric == "IDs" else metric,
                transform=ax.transAxes, fontsize=12, fontweight="bold", color=ink)
        ax.text(0, 1.06, note, transform=ax.transAxes, fontsize=9.5, color=muted)
    fig.text(.015, .93, TITLE, fontsize=15, fontweight="bold", color=ink)
    fig.text(.015, .865, "EPFL Laboratory, 6-person sequence, on an Apple M1 Pro. "
             "Percentage axes start at 68%.", fontsize=10.5, color=muted)
    fig.savefig(HERE / f"benchmark-{theme}.svg", facecolor=bg, metadata={"Date": None})
    plt.close(fig)


if __name__ == "__main__":
    plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"],
                         "svg.hashsalt": "benchmark"})
    data = read_rows()
    for name in THEMES:
        draw(data, name)
