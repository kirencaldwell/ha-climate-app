"""Build the controller-analysis PDF from tools/mc_suite.py's results and tools/real_data_figs.py's real-house numbers.

    ~/.local/share/room-climate-watch/analysis-venv/bin/python tools/mc_report.py [--out reviews/controller_analysis.pdf]

Charts follow the dataviz rules: one axis per chart, grey for context and a few validated hues (blue #2a78d6, orange
#eb6834, aqua #1baf7a) for the controllers the story is about, direct labels on every row, recessive grid. Hollow
markers are the "perfect model" upper bounds. Safe to run on partial results (a rerun of the suite resumes).
"""
import argparse, json, math, os, statistics as st
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

HERE = os.path.dirname(os.path.abspath(__file__))
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3de"
BLUE, ORANGE, AQUA, GREY, DGREY = "#2a78d6", "#eb6834", "#1baf7a", "#b9b7ae", "#52514e"

NAMES = {"today": "Old controller", "base": "Planner as deployed", "naive": "+ drift from every window",
         "offs": "+ drift (idle windows only)", "gain": "+ per-unit gains", "gate": "+ switch margin and confirmation",
         "all": "Planner + gains + drift + gate", "all+leak": "... and leak scale", "oracle": "Planner, perfect model",
         "joint": "Joint planner", "joint+obs": "Joint planner + observer", "joint-oracle": "Joint planner, perfect model"}
# role -> (colour, hollow?)
ROLE = {"today": (DGREY, False), "base": (AQUA, False), "all": (BLUE, False), "joint+obs": (ORANGE, False),
        "oracle": (BLUE, True), "joint-oracle": (ORANGE, True)}


def style(v):
    return ROLE.get(v, (GREY, False))


plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
                     "font.family": "DejaVu Sans", "font.size": 9, "text.color": INK, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": GRID, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": False})


def load(path):
    out = defaultdict(lambda: defaultdict(dict))  # tag -> variant -> draw -> result
    with open(path) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                out[r["tag"]][r["variant"]][r["i"]] = r
    for tag, by in out.items():  # compare controllers only on the draws they all have (paired); traces are single draws
        if tag == "trace" or not by:
            continue
        common = set.intersection(*(set(d) for d in by.values()))
        for d in by.values():
            for i in [i for i in d if i not in common]:
                del d[i]
    return out


def vals(res, tag, variant, key):
    return [r[key] for _, r in sorted(res.get(tag, {}).get(variant, {}).items())]


def label_of(v):
    if ":" in v:
        base, kv = v.split(":", 1)
        return f"{NAMES.get(base, base)}, {kv.replace('/', ', ')}"
    return NAMES.get(v, v)


def page(pdf, title, subtitle=None, size=(11, 8.5)):
    fig = plt.figure(figsize=size)
    fig.text(0.05, 0.955, title, fontsize=14, fontweight="bold", va="top", color=INK)
    if subtitle:
        fig.text(0.05, 0.915, subtitle, fontsize=9, va="top", color=INK2, wrap=True)
    return fig


def logticks(ax, axis="x", ticks=(1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000)):
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
    a = ax.xaxis if axis == "x" else ax.yaxis
    lo, hi = (ax.get_xlim() if axis == "x" else ax.get_ylim())
    a.set_major_locator(FixedLocator([t for t in ticks if lo <= t <= hi]))
    a.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    a.set_minor_formatter(NullFormatter())


def order_by_median(data, keys=None):
    keys = [k for k in (keys or data) if data.get(k)]
    return sorted(keys, key=lambda k: st.median(data[k]))


def two_axes(fig, shared=True):
    """Two panels side by side; with `shared`, only the left shows controller names."""
    a1 = fig.add_axes([0.26, 0.10, 0.27, 0.74])
    a2 = fig.add_axes([0.62, 0.10, 0.27, 0.74], sharey=a1 if shared else None)
    return a1, a2


PNG_DIR = None
_page_no = [0]


def finish(pdf, fig, note=None):
    if note:
        fig.text(0.05, 0.02, note, fontsize=7.5, color=INK2, va="bottom")
    pdf.savefig(fig)
    if PNG_DIR:  # for looking at the pages
        _page_no[0] += 1
        fig.savefig(os.path.join(PNG_DIR, f"page{_page_no[0]:02d}.png"), dpi=70)
    plt.close(fig)


def dist_panel(ax, data, xlabel, log=False, order=None, title=None, fmt="{:.0f}", labels=True):
    """Horizontal strip of every draw, middle-half bar, median tick and mean diamond, one row per controller; `order`
    lists the controllers best first (so panels can share rows), else best median first."""
    keys = [k for k in (order or order_by_median(data)) if data.get(k)]
    keys = keys[::-1]  # best at the top
    for y, k in enumerate(keys):
        colour, hollow = style(k)
        v = data[k]
        jit = [((hash((k, i)) % 1000) / 1000 - 0.5) * 0.45 for i in range(len(v))]
        ax.scatter(v, [y + j for j in jit], s=9, facecolors="none" if hollow else colour, edgecolors=colour,
                   linewidths=0.7, alpha=0.55 if not hollow else 0.8, zorder=2)
        q1, q3 = (st.quantiles(v, n=4)[0], st.quantiles(v, n=4)[2]) if len(v) >= 4 else (min(v), max(v))
        ax.plot([q1, q3], [y, y], color=colour, lw=3.2, solid_capstyle="round", zorder=3, alpha=0.9)
        m = st.median(v)
        ax.plot([m, m], [y - 0.33, y + 0.33], color=INK, lw=1.6, zorder=4)
        mean = st.mean(v)
        ax.scatter([mean], [y], marker="D", s=20, color=INK, zorder=5, linewidths=0)
        ax.annotate(f"{fmt.format(m)} / {fmt.format(mean)}", (1.02, y), xycoords=("axes fraction", "data"), fontsize=7.5, va="center", color=INK)
    ax.set_yticks(range(len(keys)))
    if labels:
        ax.set_yticklabels([label_of(k) for k in keys], fontsize=8.5)
        for t, k in zip(ax.get_yticklabels(), keys):
            if k in ROLE:
                t.set_fontweight("bold")
    else:
        ax.tick_params(labelleft=False)
    if log:
        ax.set_xscale("log")
        logticks(ax)
    ax.set_xlabel(xlabel)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.7, len(keys) - 0.3)
    if title:
        ax.set_title(title, loc="left", fontsize=10, color=INK, fontweight="bold")


def build(res, real, out):
    gen, cyc = res.get("general", {}), res.get("cycle", {})
    n_gen = max([len(v) for v in gen.values()] or [0])
    n_cyc = max([len(v) for v in cyc.values()] or [0])
    med = lambda tag, v, k: st.median(vals(res, tag, v, k)) if vals(res, tag, v, k) else float("nan")
    with PdfPages(out) as pdf:
        # ---- 1. what was tested ----
        fig = page(pdf, "Controller analysis: planner feedback, stability and the joint run/fan planner",
                   "Closed-loop simulations of the house with model error of the size seen in the real logs, "
                   f"{n_gen} random draws per controller (general) and {n_cyc} built to provoke the heat/cool limit cycle, "
                   "15 simulated hours from 17:00. Real-house numbers on the last pages.")
        ax = fig.add_axes([0.05, 0.08, 0.9, 0.80])
        ax.axis("off")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        T = ax.transAxes
        rows = [("Disturbance in the simulated house", "What the real logs showed", "Sampled"),
                ("Kitchen warms slower than modelled", "1.1 vs 2.9 F/h next to dining/living, same air handler", "0.25-1.0 x model gain"),
                ("Leak into Bedroom 3 bigger than modelled", "3.8 F in 20 min at 2.2 kW; fit predicts ~1.8", "1-3 x model leak"),
                ("Leak spikes at compressor start", "avg 10 F/h in the first 10 min, ~0 after 30 (varies by event)", "+0 to +150%, decaying over 10-30 min"),
                ("Sun terms wrong", "east/south split flips between refits", "+-30% on every sun term"),
                ("Unit gain, envelope loss", "fit-to-fit variation", "+-15% unit, +-20% loss"),
                ("Unmodelled drift per room", "residual of the fitted model", "+-0.25 F/h"),
                ("Bedroom 1 evening gain", "70.5 F at 17:00 with its unit idle", "up to 2 F/h, 15:30-19:00"),
                ("Occupancy and doors noise", "unexplained wandering", "0.1-0.5 F/h, 1 h memory"),
                ("Forecast error", "", "+-2 F outdoor")]
        y = 0.98
        for i, r in enumerate(rows):
            wt = "bold" if i == 0 else "normal"
            ax.text(0.0, y, r[0], fontsize=9.5, fontweight=wt, va="top", color=INK, transform=T)
            ax.text(0.36, y, r[1], fontsize=9, fontweight=wt, va="top", color=INK if i == 0 else INK2, transform=T)
            ax.text(0.76, y, r[2], fontsize=9, fontweight=wt, va="top", color=INK if i == 0 else INK2, transform=T)
            y -= 0.058
        y -= 0.03
        ax.text(0.0, y, "Controllers compared", fontsize=10.5, fontweight="bold", va="top", transform=T)
        y -= 0.06
        for v, text in [("today", "the everyday controller: priority votes, accumulate-and-confirm mode switching, PI loop per unit"),
                        ("base", "the model-based planner as deployed 2026-10-21: coordinate descent, PI loop, no feedback on the model"),
                        ("all", "that planner + learned per-unit gains and drift (observer) + switch margin and 3-plan confirmation"),
                        ("joint+obs", "new: plans when each unit runs and its fan for 2 h in 15/30-min blocks, joint search, no PI, event-triggered replans"),
                        ("oracle", "hollow markers: the same planners given the true plant (the best any model could do)")]:
            colour, hollow = style(v)
            ax.scatter([0.008], [y - 0.014], s=60, facecolors="none" if hollow else colour, edgecolors=colour, linewidths=1.5, transform=T)
            ax.text(0.025, y, f"{NAMES[v]}:", fontsize=9, va="top", fontweight="bold", transform=T)
            ax.text(0.30, y, text, fontsize=8.5, va="top", color=INK2, transform=T)
            y -= 0.055
        finish(pdf, fig, "Discomfort = priority-weighted squared distance outside each room's comfort band, summed over the run (lower is better).")

        # ---- 2. comfort ----
        fig = page(pdf, "Comfort cost per run, by controller",
                   "Discomfort per run on a log scale (lower is better). Each dot is one disturbance draw, the bar spans the middle half, the black tick is the median, the diamond the mean "
                   "(printed as median / mean). Rows are ordered by the general scenario's median.")
        order = order_by_median({v: vals(res, "general", v, "discomfort") for v in gen})
        a1, a2 = two_axes(fig)
        dist_panel(a1, {v: vals(res, "general", v, "discomfort") for v in gen}, "discomfort per run", log=True, order=order,
                   title=f"General disturbances ({n_gen} draws)")
        dist_panel(a2, {v: vals(res, "cycle", v, "discomfort") for v in cyc}, "discomfort per run", log=True, order=order,
                   title=f"Limit-cycle provoker ({n_cyc} draws)", labels=False)
        finish(pdf, fig, "Bold rows are the ones the story is about; hollow markers use the true plant (the best any model could do).")

        # ---- 3. Bedroom 3 night peak ----
        fig = page(pdf, "Bedroom 3 overnight: highest reading above target",
                   "Highest reading above target between 21:00 and 07:00 (F), per run. Bedroom 3 has top priority at night; the owner prefers it on target even if the house is cold. "
                   "Dot = one draw, bar = middle half, tick = median, diamond = mean.")
        order = order_by_median({v: vals(res, "general", v, "b3_night_max") for v in gen})
        a1, a2 = two_axes(fig)
        dist_panel(a1, {v: vals(res, "general", v, "b3_night_max") for v in gen}, "peak above target (F)", order=order, title="General disturbances", fmt="{:.1f}")
        dist_panel(a2, {v: vals(res, "cycle", v, "b3_night_max") for v in cyc}, "peak above target (F)", order=order, title="Limit-cycle provoker", fmt="{:.1f}", labels=False)
        finish(pdf, fig)

        # ---- 4. mode switching ----
        fig = page(pdf, "Heat/cool mode switching and limit cycling",
                   "Top: mode switches per 15 h run. Bottom: share of runs with 4 or more switches inside any 6 hours (a limit cycle). Same rows in all four panels, ordered by the general scenario's median discomfort.")
        order = order_by_median({v: vals(res, "general", v, "discomfort") for v in gen})
        t1 = fig.add_axes([0.26, 0.54, 0.27, 0.30])
        t2 = fig.add_axes([0.62, 0.54, 0.27, 0.30])
        dist_panel(t1, {v: vals(res, "general", v, "switches") for v in gen}, "mode switches per run", order=order, title="General", fmt="{:.1f}")
        dist_panel(t2, {v: vals(res, "cycle", v, "switches") for v in cyc}, "mode switches per run", order=order, title="Limit-cycle provoker", fmt="{:.1f}", labels=False)
        for tag, d, box in (("general", gen, [0.26, 0.07, 0.27, 0.30]), ("cycle", cyc, [0.62, 0.07, 0.27, 0.30])):
            ax2 = fig.add_axes(box)
            keys = [k for k in order if k in d][::-1]
            for y_, v in enumerate(keys):
                w6 = vals(res, tag, v, "worst6h")
                s_ = 100 * sum(1 for x in w6 if x >= 4) / max(1, len(w6))
                colour, hollow = style(v)
                ax2.barh(y_, s_, color="none" if hollow else colour, edgecolor=colour, linewidth=1.2, height=0.55)
                ax2.annotate(f"{s_:.0f}%", (s_, y_), xytext=(4, 0), textcoords="offset points", va="center", fontsize=8)
            ax2.set_yticks(range(len(keys)))
            if tag == "general":
                ax2.set_yticklabels([label_of(v) for v in keys], fontsize=8)
            else:
                ax2.tick_params(labelleft=False)
            ax2.set_xlabel("% of runs cycling")
            ax2.set_xlim(0, 36)
            ax2.grid(axis="x", color=GRID, lw=0.6)
            ax2.set_axisbelow(True)
            ax2.tick_params(axis="y", length=0)
        finish(pdf, fig)

        # ---- 5. comfort vs cycling ----
        fig = page(pdf, "Comfort against compressor starts",
                   "Median over draws; lower left is better on both. Hollow = perfect model. Labels name the controller; grey ones are ablations.")
        for k, (tag, d, ttl) in enumerate([("general", gen, "General"), ("cycle", cyc, "Limit-cycle provoker")]):
            ax = fig.add_axes([0.08 + k * 0.48, 0.11, 0.40, 0.72])
            for v in d:
                x_, y_ = med(tag, v, "starts"), med(tag, v, "discomfort")
                colour, hollow = style(v)
                ax.scatter([x_], [y_], s=70, facecolors="none" if hollow else colour, edgecolors=colour, linewidths=1.6, zorder=3)
                ax.annotate(NAMES.get(v, v), (x_, y_), xytext=(6, 4), textcoords="offset points", fontsize=7.5, color=INK if v in ROLE else INK2)
            ax.set_yscale("log")
            ax.margins(x=0.35, y=0.12)
            ax.figure.canvas.draw()
            logticks(ax, "y")
            ax.set_xlabel("compressor starts per run (median)")
            if k == 0:
                ax.set_ylabel("discomfort per run (median, log)")
            ax.set_title(ttl, loc="left", fontsize=10, fontweight="bold")
            ax.grid(color=GRID, lw=0.6)
            ax.set_axisbelow(True)
        finish(pdf, fig)

        # ---- 6. paired difference ----
        fig = page(pdf, "Paired against the planner as deployed (same plant, weather and start)",
                   "Change in discomfort per draw: controller minus 'as deployed'. Left of zero is better. Tick = median change; dots far right are draws where the controller did much worse.")
        vs = [v for v in ("today", "all", "joint+obs", "joint", "oracle", "joint-oracle") if v in gen]
        a1, a2 = two_axes(fig)
        for k, (tag, d, ttl, ax) in enumerate([("general", gen, "General", a1), ("cycle", cyc, "Limit-cycle provoker", a2)]):
            for y_, v in enumerate(vs[::-1]):
                common = sorted(set(d.get(v, {})) & set(d.get("base", {})))
                dl = [d[v][i]["discomfort"] - d["base"][i]["discomfort"] for i in common]
                if not dl:
                    continue
                colour, hollow = style(v)
                jit = [((hash((v, i)) % 1000) / 1000 - 0.5) * 0.45 for i in range(len(dl))]
                ax.scatter(dl, [y_ + j for j in jit], s=9, facecolors="none" if hollow else colour, edgecolors=colour, alpha=0.55, linewidths=0.7)
                ax.plot([st.median(dl)] * 2, [y_ - 0.33, y_ + 0.33], color=INK, lw=1.6)
                better = 100 * sum(1 for x in dl if x < 0) / len(dl)
                ax.annotate(f"better in {better:.0f}%", (1.02, y_), xycoords=("axes fraction", "data"), fontsize=8, va="center")
            ax.axvline(0, color=INK2, lw=0.9)
            ax.set_yticks(range(len(vs)))
            if k == 0:
                ax.set_yticklabels([label_of(v) for v in vs[::-1]], fontsize=8.5)
            else:
                ax.tick_params(labelleft=False)
            ax.set_xlabel("change in discomfort per run")
            ax.set_title(ttl, loc="left", fontsize=10, fontweight="bold")
            ax.grid(axis="x", color=GRID, lw=0.6)
            ax.set_axisbelow(True)
            ax.tick_params(axis="y", length=0)
        finish(pdf, fig)

        # ---- 7. tuning ----
        tune = res.get("tune", {})
        if tune:
            fig = page(pdf, "Joint planner: what the cycling charges buy (perfect model)",
                       "A larger charge per unit start and per compressor start cuts starts and costs some comfort. The old controller and the perfect-model coordinate-descent planner are shown for reference.")
            ax = fig.add_axes([0.10, 0.12, 0.84, 0.70])
            pts = []
            for v in tune:
                x_, y_ = med("tune", v, "starts"), med("tune", v, "discomfort")
                q = st.quantiles(vals(res, "tune", v, "discomfort"), n=4) if len(vals(res, "tune", v, "discomfort")) >= 4 else [y_, y_, y_]
                base = v.split(":")[0]
                colour, hollow = style(base)
                ax.errorbar([x_], [y_], yerr=[[y_ - q[0]], [q[2] - y_]], fmt="none", ecolor=colour, elinewidth=1.4, capsize=3)
                ax.scatter([x_], [y_], s=80, facecolors="none" if hollow else colour, edgecolors=colour, linewidths=1.8, zorder=3)
                tag = v.split(":")[1].replace("unit_start_cost=", "start charge ").replace("/compressor_start_cost=", " / compressor ") if ":" in v else NAMES.get(v, v)
                ax.annotate(tag, (x_, y_), xytext=(8, 5), textcoords="offset points", fontsize=8)
                pts.append((x_, y_, v))
            ax.margins(x=0.18)
            ax.set_xlabel("compressor starts per 15 h run (median)")
            ax.set_ylabel("discomfort per run (median, middle half as bar)")
            ax.grid(color=GRID, lw=0.6)
            ax.set_axisbelow(True)
            finish(pdf, fig, "Default shipped in joint.py: start charge 0.6, compressor charge 1.6.")

        # ---- 8. observer margin ----
        mar = res.get("margin", {})
        if mar:
            fig = page(pdf, "Stability margin of the observer: no setting made the house cycle",
                       "Learning 16x faster to 4x slower, forgetting from 2 h to 48 h, prior strengths 0.1-1.0, on the limit-cycle provoker. Bars: median discomfort, black line: middle half. The differences between settings are within draw-to-draw spread.")
            ax = fig.add_axes([0.30, 0.12, 0.63, 0.70])
            keys = sorted(mar, key=lambda v: med("margin", v, "discomfort"))
            for y_, v in enumerate(keys[::-1]):
                d_ = med("margin", v, "discomfort")
                cyc_n = sum(1 for x in vals(res, "margin", v, "worst6h") if x >= 4)
                shipped = v == "all"
                ax.barh(y_, d_, color=BLUE if shipped else GREY, height=0.55)
                dv = vals(res, "margin", v, "discomfort")
                q = st.quantiles(dv, n=4) if len(dv) >= 4 else [d_, d_, d_]
                ax.plot([q[0], q[2]], [y_, y_], color=INK, lw=1.2)
                ax.annotate(f"{d_:.0f}   cycling {cyc_n}/{len(vals(res, 'margin', v, 'worst6h'))}", (max(q[2], d_), y_), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8.5)
            ax.set_yticks(range(len(keys)))
            ax.set_yticklabels([("shipped settings" if v == "all" else v.split(":")[1].replace("/", ", ")) for v in keys[::-1]], fontsize=9)
            ax.set_xlabel("discomfort per run (median)")
            ax.grid(axis="x", color=GRID, lw=0.6)
            ax.set_axisbelow(True)
            ax.tick_params(axis="y", length=0)
            ax.set_xlim(0, ax.get_xlim()[1] * 1.25)
            finish(pdf, fig, "noise = measurement-noise weight (smaller learns faster); forget_h = memory; scale_std = prior spread on unit gains.")

        # ---- 9. long runs ----
        lng = res.get("long", {})
        if lng:
            fig = page(pdf, "72-hour runs on the limit-cycle provoker",
                       "Each dot is one draw (8 draws). Drift or divergence would show as growing discomfort or switching. Tick = median, diamond = mean (printed as median / mean).")
            order = order_by_median({v: vals(res, "long", v, "discomfort") for v in lng})
            a1, a2 = two_axes(fig)
            dist_panel(a1, {v: vals(res, "long", v, "discomfort") for v in lng}, "discomfort per 72 h run", log=True, order=order, title="Discomfort")
            dist_panel(a2, {v: vals(res, "long", v, "switches") for v in lng}, "mode switches per 72 h run", order=order, title="Mode switches", fmt="{:.1f}", labels=False)
            finish(pdf, fig)

        # ---- 10. example runs ----
        tr = res.get("trace", {})
        if tr and "today" in tr:
            def nsw(v, i):
                m_ = [1 if x == "heat" else -1 if x == "cool" else 0 for x in tr[v][i]["trace"]["mode"]]
                return sum(1 for a_, b_ in zip(m_, m_[1:]) if a_ and b_ and a_ != b_)
            draw = max(tr["today"], key=lambda i: nsw("today", i))  # the draw where the old controller cycles most
            vs = [v for v in ("today", "base", "all", "joint+obs") if draw in tr.get(v, {})]
            fig = page(pdf, f"One run, four controllers (limit-cycle provoker, draw {draw})",
                       "Bedroom 3 (blue) against its target (dashed), the kitchen (orange) and the Primary bedroom (aqua). Grey strip under each: house mode, up = heat, down = cool. "
                       "The draw shown is the one where the old controller switched most.")
            for k, v in enumerate(vs):
                t = tr[v][draw]["trace"]
                hrs = [i * 5 / 60 for i in range(len(t["t"]))]
                top = 0.74 - k * 0.205
                ax = fig.add_axes([0.08, top - 0.02, 0.86, 0.125])
                axm = fig.add_axes([0.08, top - 0.065, 0.86, 0.04], sharex=ax)
                ax.plot(hrs, t["rooms"]["bedroom_3"], color=BLUE, lw=1.5)
                ax.plot(hrs, t["target"]["bedroom_3"], color=INK2, lw=0.9, ls=(0, (4, 3)))
                ax.plot(hrs, t["rooms"]["kitchen"], color=ORANGE, lw=1.2)
                ax.plot(hrs, t["rooms"]["primary_bedroom"], color=AQUA, lw=1.2)
                ax.set_ylim(61, 75)
                if k == 0:
                    from matplotlib.lines import Line2D
                    ax.legend(handles=[Line2D([], [], color=BLUE, lw=1.5, label="Bedroom 3"),
                                       Line2D([], [], color=INK2, lw=0.9, ls=(0, (4, 3)), label="Bedroom 3 target"),
                                       Line2D([], [], color=ORANGE, lw=1.2, label="Kitchen"),
                                       Line2D([], [], color=AQUA, lw=1.2, label="Primary bedroom")],
                              frameon=False, fontsize=7.5, ncol=4, loc="upper right")
                ax.set_ylabel("F")
                ax.grid(color=GRID, lw=0.5)
                ax.set_axisbelow(True)
                plt.setp(ax.get_xticklabels(), visible=False)
                fig.text(0.08, top + 0.115, f"{NAMES[v]}   ({nsw(v, draw)} mode switches)", fontsize=9.5, fontweight="bold",
                         color=style(v)[0] if v != "today" else INK)
                m = [1 if x == "heat" else -1 if x == "cool" else 0 for x in t["mode"]]
                axm.step(hrs[:len(m)], m, where="post", color=DGREY, lw=1.2)
                axm.set_ylim(-1.6, 1.6)
                axm.set_yticks([])
                axm.spines["left"].set_visible(False)
                if k < len(vs) - 1:
                    plt.setp(axm.get_xticklabels(), visible=False)
                else:
                    axm.set_xlabel("hours from 17:00")
            finish(pdf, fig)

        # ---- 11. real data: observer ----
        if real:
            obs = real["observer"]
            shipped = obs["shipped"]
            rooms = sorted(shipped, key=lambda r: shipped[r]["120"]["nochange"])
            fig = page(pdf, "Real house: does the observer's correction make predictions better?",
                       f"Causal replay of {real['hours']:.0f} h of the real minute log ({real['rows']} min) with the live fitted model ({real['fit'][:16]}). "
                       "Predictions 120 min ahead from every 10th minute; corrections only use data from before each prediction.")
            ax = fig.add_axes([0.08, 0.50, 0.88, 0.34])
            w_ = 0.26
            for k_, (key, colour, lab) in enumerate([("nochange", GREY, "'nothing changes'"), ("raw", DGREY, "model as fitted"), ("corrected", BLUE, "model + observer")]):
                xs = [i + (k_ - 1) * w_ for i in range(len(rooms))]
                ys = [shipped[r]["120"][key] for r in rooms]
                ax.bar(xs, ys, width=w_ * 0.92, color=colour, label=lab)
            ax.set_xticks(range(len(rooms)))
            ax.set_xticklabels([r.replace("_", " ") for r in rooms], fontsize=8)
            ax.set_ylabel("error 120 min ahead (F, rmse)")
            ax.legend(frameon=False, fontsize=8.5, ncol=3, loc="upper left")
            ax.grid(axis="y", color=GRID, lw=0.6)
            ax.set_axisbelow(True)
            ax2 = fig.add_axes([0.08, 0.08, 0.88, 0.30])
            cfgs = list(obs)
            hz = ["30", "60", "120"]
            mean = lambda c, h, key: sum(obs[c][r][h][key] for r in obs[c]) / len(obs[c])
            groups = [("'nothing changes'", "nochange", GREY, None), ("model as fitted", "raw", DGREY, None)]
            ww = 0.11
            labels = [("'nothing changes'", lambda h: mean("shipped", h, "nochange"), GREY),
                      ("model as fitted", lambda h: mean("shipped", h, "raw"), DGREY)] + \
                     [(f"+ observer: {c}", (lambda c: lambda h: mean(c, h, "corrected"))(c), BLUE if c == "shipped" else "#9ec5f4") for c in cfgs]
            hatches = {"with leak scale": "///", "drift only": "\\\\\\", "gains only": "xxx"}
            for k_, (lab, f, colour) in enumerate(labels):
                xs = [i + (k_ - (len(labels) - 1) / 2) * ww for i in range(3)]
                ax2.bar(xs, [f(h) for h in hz], width=ww * 0.92, color=colour, label=lab,
                        hatch=hatches.get(lab.split(": ")[-1], ""), edgecolor=SURFACE if lab.split(": ")[-1] in hatches else colour, linewidth=0)
            ax2.set_xticks(range(3))
            ax2.set_xticklabels(["30 min ahead", "60 min ahead", "120 min ahead"])
            ax2.set_ylabel("mean over rooms (F, rmse)")
            ax2.legend(frameon=False, fontsize=7.5, ncol=3, loc="upper left")
            ax2.grid(axis="y", color=GRID, lw=0.6)
            ax2.set_axisbelow(True)
            finish(pdf, fig, "Shipped = per-unit gains + drift. Learning the leak's scale (lighter bar) made Bedroom 3 worse on real data, so it is off by default.")

            # ---- 12. leak shape ----
            lk = real["leak"]
            fig = page(pdf, "Bedroom 3 after a compressor start: average rate, and why a model term for it did not help",
                       "Bedroom 3's warming rate while its own unit idles in heat and the shared compressor runs, by minutes since the compressor started (averaged over events). The model's leak is proportional to compressor power. "
                       "Adding a start-up pulse to the model, permanent or reversible, did not improve held-out predictions (tools/leak_residual.py, 2026-10-22).")
            ax = fig.add_axes([0.10, 0.14, 0.84, 0.66])
            xs = [b["t_on_min"] + 5 for b in lk]
            ax.bar(xs, [b["rate_f_per_h"] for b in lk], width=8, color=BLUE, label="measured net warming rate")
            coef = max((max(v.values()) for v in real["leak_model_f_per_h_full_drive"].values()), default=0)
            ax.plot(xs, [coef * b["power_w"] / 3000 for b in lk], color=ORANGE, lw=2, marker="o", label="fitted model: leak coefficient x compressor power / 3000 W")
            for x_, b in zip(xs, lk):
                ax.annotate(f"n={b['n']}", (x_, 0), xytext=(0, -14), textcoords="offset points", ha="center", fontsize=7, color=INK2)
            ax.axhline(0, color=INK2, lw=0.8)
            ax.set_xlabel("minutes since the compressor started")
            ax.set_ylabel("Bedroom 3 warming rate (F/h)")
            ax.legend(frameon=False, fontsize=9, loc="upper right")
            ax.grid(axis="y", color=GRID, lw=0.6)
            ax.set_axisbelow(True)
            finish(pdf, fig, "Net of room loss. On held-out windows: a permanent pulse changed the 60-min error 0.74 -> 0.70 at best, a reversible bump made it 0.91; the average hides event-to-event variation.")

            # ---- 13. units ----
            fig = page(pdf, "How much does the setpoint gap change a unit's output?",
                       "Fitted output while running against the setpoint gap (setpoint minus the unit's own reading). Solid: latest fit; dashed: the 10-20 refit. The slope (k1) moved between fits: 0.003 -> 0.05 for Bedroom 3's unit, so the minisplits modulate a little, not a lot.")
            ax = fig.add_axes([0.10, 0.12, 0.70, 0.70])
            gaps = [i * 0.1 for i in range(0, 61)]
            cols = {"air_handler": ORANGE, "minisplit_1": BLUE, "minisplit_2": AQUA}
            names = {"air_handler": "Air handler", "minisplit_1": "Primary minisplit", "minisplit_2": "Bedroom 3 minisplit"}
            earlier = {"air_handler": (0.469, 0.143), "minisplit_1": (0.385, 0.024), "minisplit_2": (0.205, 0.003)}  # 10-20 refit output
            for u, v in real["units"].items():
                ys = [max(v["ymin"], min(1.0, v["k0"] + v["k1"] * g)) for g in gaps]
                ax.plot(gaps, ys, color=cols.get(u, GREY), lw=2.2)
                if u in earlier:
                    k0_, k1_ = earlier[u]
                    ax.plot(gaps, [max(v["ymin"], min(1.0, k0_ + k1_ * g)) for g in gaps], color=cols.get(u, GREY), lw=1.4, ls=(0, (4, 3)))
                ax.annotate(f"{names.get(u, u)}  (k0 {v['k0']:.2f}, k1 {v['k1']:.2f})", (gaps[-1], ys[-1]), xytext=(6, 0), textcoords="offset points", fontsize=8.5, va="center")
            ax.set_ylim(0, 1.05)
            ax.set_xlabel("setpoint minus unit reading (F)")
            ax.set_ylabel("output while running (fraction of full)")
            ax.grid(color=GRID, lw=0.6)
            ax.set_axisbelow(True)
            ax.set_xlim(0, 7.5)
            finish(pdf, fig, "Unit output rule fitted to the real log (fit.fit_outputs). At the 1-3 F gaps units normally see, Bedroom 3's unit moves between 0.24 and 0.34 of full on the latest fit.")

        # ---- appendix table ----
        for tag, ttl in (("general", "General disturbances"), ("cycle", "Limit-cycle provoker")):
            d = res.get(tag, {})
            if not d:
                continue
            fig = page(pdf, f"Appendix: all numbers, {ttl.lower()}", "Median over draws unless noted. Table view of every chart above.")
            ax = fig.add_axes([0.03, 0.06, 0.94, 0.80])
            ax.axis("off")
            cols_ = ["controller", "n", "discomfort", "B3 night peak (F)", "B3 mean |miss|", "main-floor cold (F)", "starts", "switches (mean)", "chatter", "cycling runs"]
            rows_ = []
            for v in sorted(d, key=lambda v: med(tag, v, "discomfort")):
                ww_ = vals(res, tag, v, "worst6h")
                rows_.append([label_of(v), str(len(ww_)), f"{med(tag, v, 'discomfort'):.1f}", f"{med(tag, v, 'b3_night_max'):.2f}",
                              f"{med(tag, v, 'b3_night_mean_abs'):.2f}", f"{med(tag, v, 'main_cold_mean'):.2f}", f"{med(tag, v, 'starts'):.1f}",
                              f"{st.mean(vals(res, tag, v, 'switches')):.2f}", f"{st.mean(vals(res, tag, v, 'chatter')):.2f}",
                              f"{sum(1 for x in ww_ if x >= 4)}/{len(ww_)}"])
            tb = ax.table(cellText=rows_, colLabels=cols_, loc="upper center", cellLoc="right", colLoc="right")
            tb.auto_set_font_size(False)
            tb.set_fontsize(8)
            tb.scale(1, 1.55)
            for (r_, c_), cell in tb.get_celld().items():
                cell.set_edgecolor(GRID)
                cell.set_facecolor(SURFACE)
                if r_ == 0:
                    cell.set_text_props(fontweight="bold")
                if c_ == 0:
                    cell.set_text_props(ha="left")
                    cell._loc = "left"
            tb.auto_set_column_width(list(range(len(cols_))))
            finish(pdf, fig)
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(HERE, "..", "reviews", "suite", "results.jsonl"))
    ap.add_argument("--real", default=os.path.join(HERE, "..", "reviews", "suite", "real_data.json"))
    ap.add_argument("--out", default=os.path.join(HERE, "..", "reviews", "controller_analysis.pdf"))
    ap.add_argument("--png", help="also write each page as a PNG into this directory")
    a = ap.parse_args()
    global PNG_DIR
    if a.png:
        os.makedirs(a.png, exist_ok=True)
        PNG_DIR = a.png
    res = load(a.results)
    real = json.load(open(a.real)) if os.path.exists(a.real) else None
    build(res, real, a.out)


if __name__ == "__main__":
    main()
