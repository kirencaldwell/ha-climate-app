"""One PDF comparing the models, room by room, over the whole log.

    ~/.local/share/room-climate-watch/analysis-venv/bin/python tools/ml_model_plots.py [--out reviews/ml_model_comparison.pdf]

Models: the physics model; physics + the ridge correction; trees alone; and the blend (half physics + ridge, half trees) that
is deployed. Each point of a model's line is its prediction 60 (or 120) minutes ahead, from a forecast made that long
before, plotted at the time it was a prediction for, so it lines up with the actual reading.

Two views, because they answer different questions:
  IN-SAMPLE   the models as deployed today (trained on every day), over the whole log: how well they fit what they were trained on
  OUT-OF-SAMPLE   walk-forward: each day is predicted by models trained only on the days before it (test days 10-19 on, the
              days every room and model has history for): how good they will be on a day they haven't seen
Reads what tools/ml_train_local.py has mirrored and built under ~/.local/share/room-climate-watch (logs, ml/bootstrap, ml/pure,
ml/blend.json).
"""
import argparse, glob, json, os, sys
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from sklearn.ensemble import HistGradientBoostingRegressor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, "..", "custom_components", "room_climate"))  # appended: select.py must not shadow stdlib
import mlmodel as ml  # noqa: E402

WORK = os.path.expanduser("~/.local/share/room-climate-watch")
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3de"
BLUE, ORANGE, AQUA, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#8a887f"
MODELS = [("physics", "Physics model", BLUE, "-", 1.2), ("ridge", "Physics + ridge correction", AQUA, "-", 1.0),
          ("trees", "Trees alone", GREY, (0, (4, 3)), 1.0), ("blend", "Blend (deployed)", ORANGE, "-", 1.6)]
plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "font.size": 8.5,
                     "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": GRID,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5})


def read_logs():
    import gzip
    rows = []
    for p in sorted(glob.glob(os.path.join(WORK, "ha", "room_climate_data", "*.jsonl*"))):
        raw = gzip.open(p, "rt").read() if p.endswith(".gz") else open(p).read()
        rows += [json.loads(x) for x in raw.splitlines() if x.startswith("{")]
    rows.sort(key=lambda r: r["t"])
    return rows


def gaps(ts, ys, gap_min=25):
    """Insert a break wherever the series has a gap, so a line doesn't bridge hours with no forecasts."""
    out_t, out_y = [], []
    for k, (t, y) in enumerate(zip(ts, ys)):
        if k and (t - ts[k - 1]).total_seconds() > gap_min * 60:
            out_t.append(ts[k - 1])
            out_y.append(np.nan)
        out_t.append(t)
        out_y.append(y)
    return out_t, out_y


def rmse(v):
    return float(np.sqrt(np.mean(np.square(v)))) if len(v) else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "..", "reviews", "ml_model_comparison.pdf"))
    ap.add_argument("--png", help="also write each page as a PNG here (for checking)")
    a = ap.parse_args()
    logs = read_logs()
    actual = {}  # room -> {"YYYY-MM-DDTHH:MM": temp}
    for r in logs:
        for rid, v in (r.get("rooms") or {}).items():
            if v.get("temp") is not None:
                actual.setdefault(rid, {})[r["t"][:16]] = v["temp"]
    blend = ml.load(json.load(open(os.path.join(WORK, "ml", "blend.json"))))
    rooms = blend.rooms
    oh = {q: [1.0 if q == x else 0.0 for x in rooms] for q in rooms}
    pure = {os.path.basename(p)[:10]: json.load(open(p)) for p in sorted(glob.glob(os.path.join(WORK, "ml", "pure", "*.json")))}
    boot = [r for p in sorted(glob.glob(os.path.join(WORK, "ml", "bootstrap", "*.json"))) for r in json.load(open(p))]

    # ---- IN-SAMPLE: the deployed models over every day (rows from ml_pure: features + the physics prediction) ----
    ins = {}  # (room, h) -> list of (time, actual T, {model: predicted T})
    for day, rws in pure.items():
        for iso, rid, h, y, f in rws:
            if h not in (60, 120) or rid not in actual or iso[:16] not in actual[rid]:
                continue
            T = actual[rid][iso[:16]]
            f0 = f[0]
            p = {"physics": f0, "ridge": f0 + (blend.ridge.correct(rid, h, f) if blend.ridge else 0.0),
                 "trees": blend.trees[h].predict(f[1:] + oh[rid]) if h in blend.trees else f0,
                 "blend": f0 + blend.correct(rid, h, f)}
            ins.setdefault((rid, h), []).append((iso, T, {m: T + (v - y) for m, v in p.items()}))

    # ---- OUT-OF-SAMPLE: walk-forward over the days every model has history for ----
    days = sorted({r[0][:10] for r in boot})
    test_days = [d for d in days if d >= "2026-10-19"]
    oos = {}
    for D in test_days:
        tr = [r for r in boot if r[0][:10] < D]
        te = [r for r in boot if r[0][:10] == D]
        c = ml.train(tr)
        trees = {}
        for h in (60, 120):
            pr = [r for d, v in pure.items() if d < D for r in v if r[2] == h]
            if len(pr) > 300:
                trees[h] = HistGradientBoostingRegressor(max_depth=3, max_iter=120, learning_rate=0.05, l2_regularization=5.0,
                                                         min_samples_leaf=30, random_state=0).fit(
                    np.array([r[4][1:] + oh[r[1]] for r in pr]), np.array([r[3] for r in pr]))
        for iso, rid, h, y, f in te:
            if h not in (60, 120) or h not in trees or rid not in actual or iso[:16] not in actual[rid]:
                continue
            T = actual[rid][iso[:16]]
            f0 = f[0]
            rc = c.correct(rid, h, f) if c else 0.0
            tp = float(trees[h].predict(np.array([f[1:] + oh[rid]]))[0])
            p = {"physics": f0, "ridge": f0 + rc, "trees": tp, "blend": 0.5 * (f0 + rc) + 0.5 * tp}
            oos.setdefault((rid, h), []).append((iso, T, {m: T + (v - y) for m, v in p.items()}))
        print(f"  walk-forward day {D}: {sum(1 for k in oos.values() for r in k if r[0][:10] == D)} predictions", flush=True)

    # error distribution of the out-of-sample forecasts (what "how far off" looks like, not just the rmse)
    print("\nout-of-sample forecast error |F|: median / 90th pct / 99th pct / worst   (share within 1 F, within 2 F)")
    for h in (60, 120):
        for label, sel in (("all rooms", lambda rid: True), ("bedroom_3", lambda rid: rid == "bedroom_3"), ("kitchen", lambda rid: rid == "kitchen")):
            for m in ("physics", "blend"):
                e = np.array([abs(r[2][m] - r[1]) for (rid, hh), rs in oos.items() if hh == h and sel(rid) for r in rs])
                if len(e):
                    print(f"  {h:3d} min {label:10s} {m:8s} {np.median(e):.2f} / {np.percentile(e, 90):.2f} / {np.percentile(e, 99):.2f} / {e.max():.2f}   ({100 * np.mean(e <= 1):.0f}%, {100 * np.mean(e <= 2):.0f}%)   n={len(e)}")

    def times(rs):
        return [datetime.fromisoformat(r[0]) for r in rs]

    def table(src, h):
        out = {}
        for m, *_ in MODELS:
            errs = [r[2][m] - r[1] for (rid, hh), rs in src.items() if hh == h for r in rs]
            out[m] = rmse(errs)
        return out

    with PdfPages(a.out) as pdf:
        # ---- summary page ----
        fig = plt.figure(figsize=(11, 8.5))
        fig.text(0.05, 0.955, "Models compared: every room, over the whole log", fontsize=14, fontweight="bold", va="top")
        fig.text(0.05, 0.915, "Each line is a model's forecast 60 (or 120) minutes ahead, drawn at the time it was a forecast for, so it sits on the actual reading when it is right. "
                              "In-sample = the models as deployed, over all days they were trained on. Out-of-sample = walk-forward: each day predicted by models trained on earlier days only.",
                 fontsize=9, va="top", color=INK2, wrap=True)
        ax = fig.add_axes([0.07, 0.08, 0.86, 0.72])
        ax.axis("off")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        T = ax.transAxes
        y = 0.97
        for title, src, note in (("IN-SAMPLE: the deployed models over the whole log (they have seen these days)", ins, ""),
                                 (f"OUT-OF-SAMPLE: walk-forward over {', '.join(d[5:] for d in test_days)}", oos, "")):
            ax.text(0.0, y, title, fontsize=10.5, fontweight="bold", transform=T, va="top")
            y -= 0.06
            ax.text(0.0, y, "rmse (F)", fontsize=9, color=INK2, transform=T, va="top")
            for k, (m, lab, col, ls, lw) in enumerate(MODELS):
                ax.plot([0.30 + k * 0.17, 0.32 + k * 0.17], [y - 0.012, y - 0.012], color=col, lw=lw + 1, ls=ls, transform=T)
                ax.text(0.325 + k * 0.17, y, lab.replace("Physics + ridge correction", "Physics + ridge").replace(" (deployed)", ""), fontsize=8.5, transform=T, va="top")
            y -= 0.06
            for h in (60, 120):
                t = table(src, h)
                ax.text(0.0, y, f"{h} min ahead", fontsize=9.5, transform=T, va="top")
                for k, (m, *_rest) in enumerate(MODELS):
                    ax.text(0.325 + k * 0.17, y, f"{t[m]:.3f}", fontsize=9.5, transform=T, va="top",
                            fontweight="bold" if t[m] == min(t.values()) else "normal")
                y -= 0.05
            n = sum(len(v) for (rid, hh), v in src.items() if hh == 60)
            ax.text(0.0, y, f"({n} forecasts at 60 min, every 10th minute, nine rooms)", fontsize=8, color=INK2, transform=T, va="top")
            y -= 0.11
        ax.text(0.0, y, "Best (lowest) in bold. The in-sample numbers flatter the learned models: they were fitted to these very rows. The out-of-sample numbers are what to expect on a new day.",
                fontsize=8.5, color=INK2, transform=T, va="top", wrap=True)
        ax.text(0.0, y - 0.07, "Gaps in the lines are stretches with no forecasts: experiment days (the units were forced, so those minutes are left out of training) and any missing log.",
                fontsize=8.5, color=INK2, transform=T, va="top", wrap=True)
        pdf.savefig(fig)
        if a.png:
            os.makedirs(a.png, exist_ok=True)
            fig.savefig(os.path.join(a.png, "page00.png"), dpi=70)
        plt.close(fig)

        # ---- per-room table ----
        fig = plt.figure(figsize=(11, 8.5))
        fig.text(0.05, 0.955, "Out-of-sample error by room (walk-forward), rmse in F", fontsize=14, fontweight="bold", va="top")
        fig.text(0.05, 0.92, "Lower is better; the lowest in each row is bold. Nine rooms, every 10th minute, days 10-19 to 10-23.", fontsize=9, color=INK2, va="top")
        ax = fig.add_axes([0.05, 0.08, 0.9, 0.78])
        ax.axis("off")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        T = ax.transAxes
        cols = [("physics", "Physics"), ("ridge", "Physics + ridge"), ("trees", "Trees alone"), ("blend", "Blend")]
        for hi, h in enumerate((60, 120)):
            x0 = 0.22 + hi * 0.39
            ax.text(x0 + 0.17, 0.98, f"{h} min ahead", fontsize=10, fontweight="bold", ha="center", transform=T, va="top")
            for k, (m, lab) in enumerate(cols):
                ax.text(x0 + k * 0.085 + 0.04, 0.93, lab.replace("Physics + ridge", "+ ridge"), fontsize=8, ha="center", color=INK2, transform=T, va="top")
        yy = 0.88
        for rid in rooms:
            if not oos.get((rid, 60)):
                continue
            ax.text(0.0, yy, rid.replace("_", " ").title(), fontsize=9.5, transform=T, va="top")
            for hi, h in enumerate((60, 120)):
                rs = oos.get((rid, h), [])
                vals_ = {m: rmse([r[2][m] - r[1] for r in rs]) for m, _ in cols}
                base_ = rmse([0 - 0 for _ in rs])
                for k, (m, lab) in enumerate(cols):
                    ax.text(0.22 + hi * 0.39 + k * 0.085 + 0.04, yy, f"{vals_[m]:.2f}", fontsize=9.5, ha="center", transform=T, va="top",
                            fontweight="bold" if vals_[m] == min(vals_.values()) else "normal")
            yy -= 0.085
        pdf.savefig(fig)
        if a.png:
            fig.savefig(os.path.join(a.png, "page_table.png"), dpi=70)
        plt.close(fig)

        # ---- one page per room ----
        for pi, rid in enumerate(rooms, 1):
            if (rid, 60) not in ins:
                continue
            fig = plt.figure(figsize=(11, 8.5))
            fig.text(0.05, 0.965, rid.replace("_", " ").title(), fontsize=14, fontweight="bold", va="top")
            fig.text(0.05, 0.94, "black = actual reading; coloured = each model's forecast for that time, made 60 / 120 min earlier.", fontsize=8.5, color=INK2, va="top")
            fig.text(0.05, 0.922, "Where the ridge correction is switched off for a room (it did not help on held-out rows) its line sits on the physics line.", fontsize=8, color=INK2, va="top")
            from matplotlib.lines import Line2D
            fig.legend(handles=[Line2D([], [], color=INK, lw=1.2, label="Actual")] +
                       [Line2D([], [], color=col, lw=lw, ls=ls, label=lab) for m, lab, col, ls, lw in MODELS],
                       frameon=False, fontsize=8, ncol=5, loc="upper left", bbox_to_anchor=(0.05, 0.9))
            ax1 = fig.add_axes([0.07, 0.61, 0.89, 0.235])
            rs = ins[(rid, 60)]
            t1 = times(rs)
            ax1.plot(*gaps(t1, [r[1] for r in rs]), color=INK, lw=1.0, label="Actual", zorder=5)
            for m, lab, col, ls, lw in MODELS:
                ax1.plot(*gaps(t1, [r[2][m] for r in rs]), color=col, lw=lw * 0.8, ls=ls, alpha=0.9, label=lab)
            if test_days:
                ax1.axvspan(datetime.fromisoformat(test_days[0] + "T00:00:00" + rs[0][0][-6:]), t1[-1], color=GRID, alpha=0.45, lw=0)
                ax1.text(0.995, 0.97, "shaded: the walk-forward test days below", transform=ax1.transAxes, ha="right", va="top", fontsize=7.5, color=INK2)
            ax1.set_ylabel("temperature (F)")
            ax1.set_title("In-sample, 60 min ahead, the whole log (models as deployed)", loc="left", fontsize=9.5, fontweight="bold")
            ax1.xaxis.set_major_locator(mdates.DayLocator())
            ax1.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
            for k, (h, box) in enumerate(((60, [0.07, 0.34, 0.43, 0.2]), (120, [0.53, 0.34, 0.43, 0.2]))):
                ax = fig.add_axes(box)
                rs = oos.get((rid, h), [])
                if rs:
                    t2 = times(rs)
                    ax.plot(*gaps(t2, [r[1] for r in rs]), color=INK, lw=1.0, zorder=5)
                    for m, lab, col, ls, lw in MODELS:
                        ax.plot(*gaps(t2, [r[2][m] for r in rs]), color=col, lw=lw * 0.8, ls=ls, alpha=0.9)
                ax.set_title(f"Out-of-sample, {h} min ahead (walk-forward)", loc="left", fontsize=9.5, fontweight="bold")
                ax.xaxis.set_major_locator(mdates.DayLocator())
                ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
                if k == 0:
                    ax.set_ylabel("temperature (F)")
            ax3 = fig.add_axes([0.07, 0.07, 0.62, 0.2])
            rs = oos.get((rid, 60), [])
            if rs:
                t3 = np.array(times(rs))
                hrs = np.array([t.replace(minute=0, second=0, microsecond=0) for t in t3])
                uh = sorted(set(hrs))
                for m, lab, col, ls, lw in MODELS:
                    e = np.array([abs(r[2][m] - r[1]) for r in rs])
                    ax3.plot(*gaps(uh, [e[hrs == u].mean() for u in uh], gap_min=90), color=col, lw=lw * 0.8, ls=ls)
                ax3.set_ylabel("mean |error| per hour (F)")
                ax3.set_title("Out-of-sample 60 min: forecast error by hour (lower is better)", loc="left", fontsize=9.5, fontweight="bold")
                ax3.xaxis.set_major_locator(mdates.DayLocator())
                ax3.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
            ax4 = fig.add_axes([0.74, 0.07, 0.22, 0.2])
            ax4.axis("off")
            ax4.set_xlim(0, 1)
            ax4.set_ylim(0, 1)
            ax4.text(0, 1.0, "rmse (F), this room", fontsize=9, fontweight="bold", va="top")
            yy = 0.86
            ax4.text(0.5, yy, "in", fontsize=8, color=INK2, ha="center", va="top")
            ax4.text(0.78, yy, "out", fontsize=8, color=INK2, ha="center", va="top")
            yy -= 0.13
            for m, lab, col, ls, lw in MODELS:
                a_ = rmse([r[2][m] - r[1] for r in ins.get((rid, 60), [])])
                b_ = rmse([r[2][m] - r[1] for r in oos.get((rid, 60), [])])
                ax4.plot([0, 0.06], [yy - 0.03, yy - 0.03], color=col, lw=lw + 1, ls=ls)
                ax4.text(0.08, yy, lab.replace("Physics + ridge correction", "Physics+ridge").replace(" (deployed)", ""), fontsize=7.5, va="top")
                ax4.text(0.5, yy, f"{a_:.2f}", fontsize=8, ha="center", va="top")
                ax4.text(0.78, yy, f"{b_:.2f}", fontsize=8, ha="center", va="top")
                yy -= 0.15
            ax4.text(0, yy - 0.02, "60 min ahead; in = in-sample, out = walk-forward", fontsize=7, color=INK2, va="top")
            pdf.savefig(fig)
            if a.png:
                fig.savefig(os.path.join(a.png, f"page{pi:02d}.png"), dpi=70)
            plt.close(fig)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
