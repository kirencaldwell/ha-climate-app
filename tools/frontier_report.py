"""Plots and a table for tools/frontier.py's results: reviews/frontier.pdf.

    ~/.local/share/room-climate-watch/analysis-venv/bin/python tools/frontier_report.py
"""
import json, math, os, statistics
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

HERE = os.path.dirname(os.path.abspath(__file__))
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3de"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
LABEL = {"oracle": ("Coordinate-descent planner, true plant", BLUE), "joint-oracle": ("Joint run/fan planner, true plant", ORANGE),
         "all": ("Realistic planner (nominal model + observer + gate)", AQUA)}
ROOMS = [("bedroom_3", "Bedroom 3"), ("primary_bedroom", "Primary bedroom"), ("kitchen", "Kitchen"), ("living_room", "Living room"),
         ("dining_area", "Dining area"), ("bedroom_1", "Bedroom 1"), ("bedroom_2", "Bedroom 2")]
plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "font.size": 9,
                     "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": GRID,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5})


def load():
    rows = [json.loads(x) for x in open(os.path.join(HERE, "..", "reviews", "frontier.jsonl"))]
    by = defaultdict(list)
    for r in rows:
        by[(r["variant"], r["W"])].append(r)
    # paired: only draws every weight and variant has
    common = set.intersection(*[{r["i"] for r in v} for v in by.values()])
    return {k: [r for r in v if r["i"] in common] for k, v in by.items()}, len(common)


def stat(rs, key, sub=None):
    xs = [(r[key][sub] if sub else r[key]) for r in rs]
    return statistics.mean(xs), (statistics.stdev(xs) / math.sqrt(len(xs)) if len(xs) > 1 else 0.0)


def main():
    by, n = load()
    Ws = sorted({W for _, W in by})
    variants = [v for v in LABEL if any(k[0] == v for k in by)]
    with PdfPages(os.path.join(HERE, "..", "reviews", "frontier.pdf")) as pdf:
        fig = plt.figure(figsize=(11, 8.5))
        fig.text(0.05, 0.955, "What improving Bedroom 3 costs the main floor (dynamic, night)", fontsize=14, fontweight="bold", va="top")
        fig.text(0.05, 0.915, f"Each point is a Bedroom 3 weight W (labelled), averaged over {n} simulated nights with a leak sized from the real log; Primary bedroom weight 5, main-floor rooms 1. "
                              "Down and left is better. Bars are one standard error. Night = 21:00-07:00.", fontsize=8.5, color=INK2, va="top", wrap=True)
        ax = fig.add_axes([0.08, 0.30, 0.62, 0.56])
        for v in variants:
            lab, col = LABEL[v]
            xs = [stat(by[(v, W)], "b3_rms") for W in Ws]
            ys = [stat(by[(v, W)], "main_mean_abs") for W in Ws]
            ax.errorbar([x[0] for x in xs], [y[0] for y in ys], xerr=[x[1] for x in xs], yerr=[y[1] for y in ys], color=col, lw=1.6,
                        marker="o", ms=5, capsize=2, elinewidth=0.8, label=lab)
            for W, x, y in zip(Ws, xs, ys):
                ax.annotate(f"{W:g}", (x[0], y[0]), xytext=(4, 4), textcoords="offset points", fontsize=7.5, color=col)
        ax.set_xlim(0, 2.4)
        ax.set_ylim(0, 2.0)  # from zero: the main-floor cost is small next to the error it already has
        ax.set_xlabel("Bedroom 3 tracking error at night (rms, F)")
        ax.set_ylabel("main-floor mean |error| at night (F)")
        ax.legend(frameon=False, fontsize=8, loc="upper right")
        ax2 = fig.add_axes([0.76, 0.30, 0.2, 0.56])
        ax2.axis("off")
        ax2.set_xlim(0, 1)
        ax2.set_ylim(0, 1)
        ax2.text(0, 1.0, "Weight -> allowable error", fontsize=9, fontweight="bold", va="top")
        ax2.text(0, 0.94, "(1 / sqrt(weight): the error that\ncosts as much as 1 F at weight 1)", fontsize=7.5, color=INK2, va="top")
        y = 0.80
        for W in Ws:
            ax2.text(0.0, y, f"W {W:g}", fontsize=9, va="top")
            ax2.text(0.55, y, f"{1 / math.sqrt(W):.2f} F", fontsize=9, va="top")
            y -= 0.075
        for k, (key, title) in enumerate((("b3_max", "Bedroom 3's worst reading over target (F)"), ("switches", "heat/cool switches per 15 h"))):
            axk = fig.add_axes([0.08 + k * 0.45, 0.06, 0.38, 0.16])
            for v in variants:
                lab, col = LABEL[v]
                st = [stat(by[(v, W)], key) for W in Ws]
                axk.errorbar(range(len(Ws)), [s[0] for s in st], yerr=[s[1] for s in st], color=col, lw=1.4, marker="o", ms=4, capsize=2, elinewidth=0.8)
            axk.set_xticks(range(len(Ws)))
            axk.set_xticklabels([f"{W:g}" for W in Ws])
            axk.set_xlabel("Bedroom 3 weight W")
            axk.set_title(title, loc="left", fontsize=9, fontweight="bold")
        pdf.savefig(fig)
        if os.environ.get('PNG'):
            os.makedirs(os.environ['PNG'], exist_ok=True)
            fig.savefig(os.path.join(os.environ['PNG'], f'f{len(os.listdir(os.environ["PNG"]))}.png'), dpi=70)
        plt.close(fig)

        fig = plt.figure(figsize=(11, 8.5))
        fig.text(0.05, 0.955, "Where the error goes as Bedroom 3's weight rises", fontsize=14, fontweight="bold", va="top")
        fig.text(0.05, 0.915, "Night tracking error (rms, F) of each room against Bedroom 3's weight W, by controller. Same draws throughout. Each panel has its own scale, so compare the shape and the change in numbers, not the heights.", fontsize=8.5, color=INK2, va="top")
        for k, (rid, name) in enumerate(ROOMS):
            axk = fig.add_subplot(3, 3, k + 1)
            for v in variants:
                lab, col = LABEL[v]
                st = [stat(by[(v, W)], "per_room_rms", rid) for W in Ws]
                axk.errorbar(range(len(Ws)), [s[0] for s in st], yerr=[s[1] for s in st], color=col, lw=1.4, marker="o", ms=3.5, capsize=2, elinewidth=0.7)
            axk.set_xticks(range(len(Ws)))
            axk.set_xticklabels([f"{W:g}" for W in Ws], fontsize=7)
            axk.set_title(name, loc="left", fontsize=9, fontweight="bold")
            if k >= 4:
                axk.set_xlabel("Bedroom 3 weight W", fontsize=8)
        ax = fig.add_subplot(3, 3, 8)
        ax.axis("off")
        for k, v in enumerate(variants):
            lab, col = LABEL[v]
            ax.plot([0, 0.1], [0.8 - k * 0.2, 0.8 - k * 0.2], color=col, lw=2)
            ax.text(0.14, 0.8 - k * 0.2, lab, fontsize=8.5, va="center")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        fig.subplots_adjust(left=0.07, right=0.97, top=0.88, bottom=0.07, hspace=0.45, wspace=0.28)
        pdf.savefig(fig)
        if os.environ.get('PNG'):
            os.makedirs(os.environ['PNG'], exist_ok=True)
            fig.savefig(os.path.join(os.environ['PNG'], f'f{len(os.listdir(os.environ["PNG"]))}.png'), dpi=70)
        plt.close(fig)

        fig = plt.figure(figsize=(11, 8.5))
        fig.text(0.05, 0.955, "All numbers", fontsize=14, fontweight="bold", va="top")
        ax = fig.add_axes([0.03, 0.05, 0.94, 0.85])
        ax.axis("off")
        cols = ["controller", "W", "allowable (F)", "B3 rms", "B3 worst", "B3 >1.5F", "main |err|", "kitchen mean", "Primary rms", "weighted rms", "switches", "starts"]
        cells = []
        for v in variants:
            for W in Ws:
                rs = by[(v, W)]
                cells.append([LABEL[v][0].split(",")[0].replace("Coordinate-descent planner", "CD planner (true)").replace("Joint run/fan planner", "Joint (true)").replace("Realistic planner (nominal model + observer + gate)", "Realistic"),
                              f"{W:g}", f"{1 / math.sqrt(W):.2f}", f"{stat(rs, 'b3_rms')[0]:.2f}", f"{stat(rs, 'b3_max')[0]:.2f}",
                              f"{100 * stat(rs, 'b3_out_share')[0]:.0f}%", f"{stat(rs, 'main_mean_abs')[0]:.2f}", f"{stat(rs, 'kitchen_mean')[0]:+.2f}",
                              f"{stat(rs, 'prim_rms')[0]:.2f}", f"{stat(rs, 'weighted_rms')[0]:.2f}", f"{stat(rs, 'switches')[0]:.1f}", f"{stat(rs, 'starts')[0]:.1f}"])
        tb = ax.table(cellText=cells, colLabels=cols, loc="upper center", cellLoc="right", colLoc="right")
        tb.auto_set_font_size(False)
        tb.set_fontsize(7.5)
        tb.scale(1, 1.25)
        for (r_, c_), cell in tb.get_celld().items():
            cell.set_edgecolor(GRID)
            cell.set_facecolor(SURFACE)
            if r_ == 0:
                cell.set_text_props(fontweight="bold")
            if c_ == 0:
                cell.set_text_props(ha="left")
        pdf.savefig(fig)
        if os.environ.get('PNG'):
            os.makedirs(os.environ['PNG'], exist_ok=True)
            fig.savefig(os.path.join(os.environ['PNG'], f'f{len(os.listdir(os.environ["PNG"]))}.png'), dpi=70)
        plt.close(fig)
    print("wrote reviews/frontier.pdf from", n, "draws")


if __name__ == "__main__":
    main()
