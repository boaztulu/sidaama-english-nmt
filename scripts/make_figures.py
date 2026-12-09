"""Figures of the paper, from the result files (written by collect_results.py and text_stats.py).

Fig. 1, paper/fig_corpus.pdf: sentence pairs and words per sentence by part of the corpus
        (results/text_stats.json).
Fig. 2, paper/fig_unseen.pdf: share of test-set word tokens that never occur in the training data
        (results/text_stats.json).
Fig. 3, paper/fig_gap.pdf: Bible against modern test chrF++ of every system, one panel per direction
        (results/results_long.csv; the learning-rate and Transformer selection runs are left out).
Fig. 4, paper/fig_learning_curve.pdf: test chrF++ against the number of training pairs for NLLB-200
        600M fine-tuned and the Transformer trained from scratch, mean and SD over three seeds.
Fig. 5, paper/fig_training.pdf: change in test chrF++ of NLLB-200 600M under each change to the
        training data, against the default trained on all data (means over three seeds).

All figures use the typeface of the manuscript, Computer Modern (matplotlib's cmr10, with cmb10 for
the bold panel letters and cmsy10 for minus signs), at 8 pt, the size of the captions. They are drawn
119 mm wide, the figure width the journal's artwork guidelines give for its page size (Fig. 2 at the
84 mm column width), and included at natural size, so the lettering prints at 8 pt, and at most 12 pt
if a figure is enlarged to 174 mm. Grey levels, marker shapes and fills carry every distinction, because
colour appears only online. A PNG copy at 300 dpi of each figure goes to results/ for checking.
Every figure is checked by geometry before it is saved: no text may overlap other text, a line, a
marker, a bar or the legend, and no text may leave the figure.

Usage (from the repository root): python -X utf8 scripts/make_figures.py [--results results]
"""
import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection, PathCollection  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402
from matplotlib.text import Text  # noqa: E402

HERE = Path(__file__).resolve().parent.parent
MM = 1 / 25.4
WIDTH = 119.0          # figure width of the journal's artwork guidelines (the sn-jnl text is 130.7 mm wide)
INK, DARK, MID, BAND = "#000000", "#404040", "#6e6e6e", "#dedede"
LW = 0.6               # axes, ticks, box and bar edges
plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
                     "axes.formatter.use_mathtext": True, "axes.unicode_minus": True,
                     "font.size": 8, "axes.linewidth": LW,
                     "xtick.major.width": LW, "ytick.major.width": LW, "xtick.major.size": 2.5,
                     "ytick.major.size": 2.5, "axes.labelpad": 3, "legend.frameon": False,
                     "legend.handlelength": 1.6, "legend.handletextpad": 0.5, "legend.columnspacing": 1.4,
                     "legend.borderaxespad": 0, "pdf.fonttype": 42, "svg.fonttype": "none"})

SIZES = [1000, 2500, 5000, 10000, 25358]
NLLB = {1000: "E3_nllb600_1000", 2500: "E2low_nllb600_new-gaz", 5000: "E3_nllb600_5000",
        10000: "E3_nllb600_10000", 25358: "E1_nllb600"}
SCRATCH = {1000: "E3_scratch_1000", 2500: "E3_scratch_2500", 5000: "E3_scratch_5000",
           10000: "E3_scratch_10000", 25358: "E1_scratch"}
CONDITIONS = [("test_bible", "sid2eng", "Bible, Sidaama to English"), ("test_bible", "eng2sid", "Bible, English to Sidaama"),
              ("test_modern", "sid2eng", "Modern, Sidaama to English"), ("test_modern", "eng2sid", "Modern, English to Sidaama")]
# Rows of Fig. 5, in the order and wording of the training-data table (tab:train).
TRAINING = [("E4_nllb600_bible", "Bible verses only"), ("E4_nllb600_bible+dict", "Bible and dictionary"),
            ("E4_nllb600_bible+modern", "Bible and modern pool"), ("E5_nllb600_web", "World English Bible"),
            ("E5_nllb600_kjv+web", "Both English Bibles"), ("E6_nllb600_tags", "Domain tags"),
            ("E6_nllb600_stage2", "Second stage, modern pairs"), ("E8_nllb600_waxal-bt", "Back-translated WAXAL text"),
            ("E9_nllb600_english-bt", "Back-translated English text"), ("E10_nllb600_oromo50k", "English-Oromo pairs added")]
PARTS = [("bible", "Bible verses"), ("dictionary", "Dictionary glosses"),
         ("modern:news_encyclopaedic", "Modern sentences,\nnews and encyclopaedic"),
         ("modern:dialogue", "Modern sentences,\ndialogue"), ("modern:health", "Modern sentences,\nhealth questionnaire")]


# ----------------------------------------------------------------------------------------- helpers
def new_figure(width_mm, height_mm):
    fig = plt.figure(figsize=(width_mm * MM, height_mm * MM))
    fig.mm = (width_mm, height_mm)
    return fig


def axes_mm(fig, left, bottom, width, height):
    """Axes placed in millimetres from the lower left corner of the figure."""
    w, h = fig.mm
    ax = fig.add_axes((left / w, bottom / h, width / w, height / h))
    ax.spines[["top", "right"]].set_visible(False)
    return ax


def panel_title(ax, letter, title=""):
    """Bold panel letter at the upper left of the plotting area, followed by the panel title."""
    ax.annotate(rf"$\mathbf{{{letter}}}$", (0, 1), xycoords="axes fraction", xytext=(0, 5),
                textcoords="offset points", ha="left", va="bottom")
    if title:
        ax.annotate(title, (0, 1), xycoords="axes fraction", xytext=(9, 5), textcoords="offset points",
                    ha="left", va="bottom")


def test_chrf(results):
    vals = defaultdict(list)
    with (Path(results) / "results_long.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["metric"] == "chrf++" and r["set"].startswith("test"):
                vals[(r["system"], r["set"])].append(float(r["value"]))
    return vals


def mean_sd(v):
    return statistics.mean(v), (statistics.stdev(v) if len(v) > 1 else 0.0)


# ----------------------------------------------------------------------------- geometry check
def _overlap(a, b, pad=0.0):
    return a.x0 < b.x1 - pad and b.x0 < a.x1 - pad and a.y0 < b.y1 - pad and b.y0 < a.y1 - pad


def _segment_hits(p, q, box, steps=60):
    for i in range(steps + 1):
        x = p[0] + (q[0] - p[0]) * i / steps
        y = p[1] + (q[1] - p[1]) * i / steps
        if box.x0 < x < box.x1 and box.y0 < y < box.y1:
            return True
    return False


def check_geometry(fig, name):
    """List every text that overlaps other text, a line, a marker, a bar or a legend, or leaves the figure."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    px = fig.dpi / 72.0
    legends = [lg for ax in fig.axes for lg in ([ax.get_legend()] if ax.get_legend() else [])] + list(fig.legends)
    legend_texts = {id(t) for lg in legends for t in lg.get_texts()}
    texts = [t for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]
    boxes = [(t, t.get_window_extent(r)) for t in texts]
    problems = []
    for t, b in boxes:
        if b.x0 < -0.5 or b.y0 < -0.5 or b.x1 > fig.bbox.width + 0.5 or b.y1 > fig.bbox.height + 0.5:
            problems.append(f"text leaves the figure: {t.get_text()!r}")
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            if _overlap(boxes[i][1], boxes[j][1], pad=0.5):
                problems.append(f"text on text: {boxes[i][0].get_text()!r} / {boxes[j][0].get_text()!r}")
    # Drawn marks of the axes (legend handles excluded): segments, markers and bars in display units.
    segments, markers, rects = [], [], []
    for ax in fig.axes:
        clip = ax.bbox
        for ln in ax.lines:
            if not ln.get_visible():
                continue
            xy = ln.get_transform().transform(ln.get_xydata())
            if ln.get_linestyle() not in ("None", "", " ") and len(xy) > 1:
                segments += [(xy[k], xy[k + 1], ln) for k in range(len(xy) - 1)]
            if ln.get_marker() not in (None, "None", "", " "):
                rad = ln.get_markersize() * px / 2
                markers += [(p, rad, ln) for p in xy if clip.x0 - rad <= p[0] <= clip.x1 + rad]
        for col in ax.collections:
            if isinstance(col, LineCollection):
                for seg in col.get_segments():
                    xy = col.get_transform().transform(seg)
                    segments += [(xy[k], xy[k + 1], col) for k in range(len(xy) - 1)]
            elif isinstance(col, PathCollection):
                offs = col.get_offset_transform().transform(col.get_offsets())
                sizes = col.get_sizes()
                for k, p in enumerate(offs):
                    rad = (sizes[k % len(sizes)] ** 0.5) * px / 2 if len(sizes) else 3
                    markers.append((p, rad, col))
        for patch in ax.patches:
            if isinstance(patch, Rectangle) and patch.get_gid() != "background":
                rects.append((patch.get_window_extent(r), patch))
    for t, b in boxes:
        if id(t) in legend_texts:
            continue
        for p, q, art in segments:
            if _segment_hits(p, q, b):
                problems.append(f"line through text {t.get_text()!r}")
                break
        for p, rad, art in markers:
            if b.x0 - rad < p[0] < b.x1 + rad and b.y0 - rad < p[1] < b.y1 + rad:
                problems.append(f"marker on text {t.get_text()!r}")
                break
        for rb, patch in rects:
            if _overlap(rb, b, pad=0.3):
                problems.append(f"bar on text {t.get_text()!r}")
                break
    for lg in legends:
        lb = lg.get_window_extent(r)
        if any(_segment_hits(p, q, lb) for p, q, _ in segments) or \
                any(lb.x0 - rad < p[0] < lb.x1 + rad and lb.y0 - rad < p[1] < lb.y1 + rad for p, rad, _ in markers) or \
                any(_overlap(rb, lb) for rb, _ in rects):
            problems.append("legend covers a drawn mark")
    print(f"{name}: geometry {'OK' if not problems else 'PROBLEMS'}")
    for p in problems:
        print("   ", p)
    return not problems


def save(fig, name, out, results):
    ok = check_geometry(fig, name)
    fig.savefig(Path(out) / f"{name}.pdf")
    fig.savefig(Path(results) / f"{name}.png", dpi=300)
    plt.close(fig)
    return ok


# ----------------------------------------------------------------------------------- figures
def fig_corpus(stats):
    """Fig. 1: sentence pairs (a) and words per sentence on each side (b) by part of the corpus."""
    fig = new_figure(WIDTH, 66)
    a = axes_mm(fig, 33, 10, 31, 47)
    b = axes_mm(fig, 70, 10, 47, 47)
    rows = list(range(len(PARTS)))[::-1]          # first part at the top
    pairs = [stats["pairs"][key] for key, _ in PARTS]
    a.barh(rows, pairs, height=0.5, color=DARK, linewidth=0)
    for y, n in zip(rows, pairs):
        a.annotate(f"{n:,}", (n, y), xytext=(3, 0), textcoords="offset points", va="center", ha="left")
    a.set_xlim(0, 36000)
    a.set_xticks([0, 10000, 20000, 30000], ["0", "10", "20", "30"])
    a.set_yticks(rows, [label for _, label in PARTS])
    a.tick_params(axis="y", length=0)
    a.set_ylim(-0.6, len(PARTS) - 0.4)
    a.set_xlabel("Sentence pairs (thousands)")
    panel_title(a, "a")

    for k, (side, face, med) in enumerate((("sidaama", DARK, "white"), ("english", "white", INK))):
        off = 0.17 if k == 0 else -0.17
        for y, (key, _) in zip(rows, PARTS):
            s = stats["words_per_sentence"][key][side]
            yy = y + off
            b.add_patch(Rectangle((s["p25"], yy - 0.13), max(s["p75"] - s["p25"], 0.0), 0.26, facecolor=face,
                                  edgecolor=DARK, linewidth=LW, zorder=3))
            b.plot([s["p5"], s["p25"]], [yy, yy], color=DARK, linewidth=LW, zorder=2)
            b.plot([s["p75"], s["p95"]], [yy, yy], color=DARK, linewidth=LW, zorder=2)
            b.plot([s["p5"], s["p5"]], [yy - 0.08, yy + 0.08], color=DARK, linewidth=LW, zorder=2)
            b.plot([s["p95"], s["p95"]], [yy - 0.08, yy + 0.08], color=DARK, linewidth=LW, zorder=2)
            b.plot([s["p50"], s["p50"]], [yy - 0.13, yy + 0.13], color=med if s["p75"] > s["p25"] else INK,
                   linewidth=1.2, zorder=4, solid_capstyle="butt")
    b.set_xlim(0, 50)
    b.set_xticks(range(0, 51, 10))
    b.set_ylim(-0.6, len(PARTS) - 0.4)
    b.set_yticks(rows, [""] * len(rows))
    b.tick_params(axis="y", length=0)
    b.set_xlabel("Words per sentence")
    panel_title(b, "b")
    handles = [Patch(facecolor=DARK, edgecolor=DARK, linewidth=LW, label="Sidaama"),
               Patch(facecolor="white", edgecolor=DARK, linewidth=LW, label="English")]
    b.legend(handles=handles, loc="lower right", bbox_to_anchor=(1.0, 1.01), ncol=2, handlelength=1.2,
             handleheight=0.8)
    return fig


def fig_unseen(stats):
    """Fig. 2: share of test-set word tokens whose word never occurs in the training data."""
    fig = new_figure(84, 62)
    u = stats["unseen_word_tokens"]
    for k, (side, title) in enumerate((("sidaama", "Sidaama"), ("english", "English"))):
        ax = axes_mm(fig, 12 + k * 37, 12, 34, 38)
        for x, test in enumerate(("test_bible", "test_modern")):
            for off, field, face in ((-0.2, "pct_unseen_bible_training", "white"),
                                     (0.2, "pct_unseen_all_training", DARK)):
                v = u[f"{test}.{side}"][field]
                ax.bar(x + off, v, width=0.36, facecolor=face, edgecolor=DARK, linewidth=LW, zorder=3)
                ax.annotate(f"{v:.1f}", (x + off, v), xytext=(0, 2), textcoords="offset points", ha="center",
                            va="bottom")
        ax.set_xticks([0, 1], ["Bible\ntest set", "Modern\ntest set"])
        ax.tick_params(axis="x", length=0)
        ax.set_xlim(-0.5, 1.5)
        ax.set_ylim(0, 60)
        ax.set_yticks(range(0, 61, 10))
        if k == 0:
            ax.set_ylabel("Unseen word tokens (%)")
        else:
            ax.set_yticklabels([])
        panel_title(ax, "ab"[k], title)
    handles = [Patch(facecolor="white", edgecolor=DARK, linewidth=LW, label="Bible verses only"),
               Patch(facecolor=DARK, edgecolor=DARK, linewidth=LW, label="All training data")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=2, handlelength=1.2,
               handleheight=0.8)
    return fig


def gap_family(system):
    if "scratch" in system:
        return "scratch"
    if system.startswith("E1zero"):
        return "zero"
    if system.startswith("E7_qwen"):
        return "qwen"
    if "nllb1.3" in system:
        return "medium"
    if "nllb3.3" in system:
        return "large"
    return "small"


def fig_gap(vals):
    """Fig. 3: Bible against modern test chrF++ of every system, one panel per direction."""
    fig = new_figure(WIDTH, 76)
    style = {"small": dict(marker="o", markersize=4.2, markerfacecolor="white", markeredgecolor=INK,
                           label="NLLB-200 600M, fine-tuned"),
             "medium": dict(marker="s", markersize=4.2, markerfacecolor=INK, markeredgecolor=INK,
                            label="NLLB-200 1.3B, fine-tuned"),
             "large": dict(marker="D", markersize=3.8, markerfacecolor=INK, markeredgecolor=INK,
                           label="NLLB-200 3.3B, fine-tuned"),
             "scratch": dict(marker="^", markersize=4.4, markerfacecolor="white", markeredgecolor=MID,
                             label="Transformer from scratch"),
             "zero": dict(marker="x", markersize=4.2, markeredgecolor=MID, label="NLLB-200, not fine-tuned"),
             "qwen": dict(marker="+", markersize=5.0, markeredgecolor=INK, label="Qwen3-32B, prompted")}
    systems = sorted({s for s, _ in vals if not s.startswith(("E1lr_", "E1sweep_"))})
    for k, direction, title in ((0, "sid2eng", "Sidaama to English"), (1, "eng2sid", "English to Sidaama")):
        ax = axes_mm(fig, 12 + k * 58, 24, 46, 46)
        ax.plot([0, 70], [0, 70], color=MID, linewidth=LW, linestyle=(0, (4, 3)), zorder=1)
        for fam in ("scratch", "zero", "qwen", "small", "medium", "large"):
            xs = [statistics.mean(vals[(s, f"test_bible.{direction}")]) for s in systems if gap_family(s) == fam]
            ys = [statistics.mean(vals[(s, f"test_modern.{direction}")]) for s in systems if gap_family(s) == fam]
            ax.plot(xs, ys, linestyle="none", markeredgewidth=0.8, zorder=3, **style[fam])
        ax.set_xlim(0, 70)
        ax.set_ylim(0, 70)
        ax.set_xticks(range(0, 71, 10))
        ax.set_yticks(range(0, 71, 10))
        ax.set_aspect("equal")
        ax.set_xlabel("Bible test set, chrF++")
        if k == 0:
            ax.set_ylabel("Modern test set, chrF++")
        panel_title(ax, "ab"[k], title)
    handles = [Line2D([], [], linestyle="none", markeredgewidth=0.8, **style[f])
               for f in ("small", "medium", "large", "scratch", "zero", "qwen")]
    handles.append(Line2D([], [], color=MID, linewidth=LW, linestyle=(0, (4, 3)), label="Equal scores"))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.012), ncol=3, columnspacing=0.9,
               handletextpad=0.4)
    return fig


def fig_curve(vals):
    """Fig. 4: learning curves of fine-tuned NLLB-200 600M and the Transformer trained from scratch."""
    fig = new_figure(WIDTH, 92)
    lines = (("NLLB-200 600M, fine-tuned", NLLB, {"color": INK, "marker": "o", "linestyle": "-",
                                                     "markerfacecolor": INK, "markersize": 3.5}),
             ("Transformer from scratch", SCRATCH, {"color": MID, "marker": "^", "linestyle": (0, (4, 2)),
                                                    "markerfacecolor": "white", "markersize": 4.2}))
    for k, (tset, direction, title) in enumerate(CONDITIONS):
        row, col = divmod(k, 2)
        ax = axes_mm(fig, 13 + col * 56, 12 + (1 - row) * 40, 46, 29)
        for label, systems, st in lines:
            xs, ys, es = [], [], []
            for n in SIZES:
                v = vals.get((systems[n], f"{tset}.{direction}"))
                if v:
                    m, sd = mean_sd(v)
                    xs.append(n)
                    ys.append(m)
                    es.append(sd)
            ax.errorbar(xs, ys, yerr=es, label=label, linewidth=1.0, capsize=2, elinewidth=LW,
                        markeredgewidth=0.8, **st)
        ax.set_xscale("log")
        ax.set_xlim(800, 32000)
        ax.set_xticks(SIZES, ["1,000", "2,500", "5,000", "10,000", "25,358"])
        ax.minorticks_off()
        ax.set_ylim(0, 70)
        ax.set_yticks(range(0, 71, 10))
        if row == 1:
            ax.set_xlabel("Training sentence pairs")
        else:
            ax.set_xticklabels([])
        if col == 0:
            ax.set_ylabel("Test chrF++")
        else:
            ax.set_yticklabels([])
        panel_title(ax, "abcd"[k], title)
    handles, labels = fig.axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.995))
    return fig


def fig_training(vals):
    """Fig. 5: change in test chrF++ of NLLB-200 600M under each change to the training data."""
    fig = new_figure(WIDTH, 84)
    base = {f"{t}.{d}": statistics.mean(vals[("E1_nllb600", f"{t}.{d}")]) for t, d, _ in CONDITIONS}
    rows = list(range(len(TRAINING)))[::-1]
    for k, (tset, title) in enumerate((("test_bible", "Bible test set"), ("test_modern", "Modern test set"))):
        ax = axes_mm(fig, 44 + k * 38, 11, 33, 60)
        ax.axvspan(-3, 3, facecolor=BAND, edgecolor="none", zorder=0, gid="background")
        ax.axvline(0, color=INK, linewidth=LW, zorder=1)
        # The open square is drawn first and is larger, so that a filled circle at the same place
        # shows inside it.
        for direction, st in (("eng2sid", dict(marker="s", markerfacecolor="white", markeredgecolor=INK,
                                               markersize=4.8, zorder=3)),
                              ("sid2eng", dict(marker="o", markerfacecolor=INK, markeredgecolor=INK,
                                               markersize=3.4, zorder=4))):
            key = f"{tset}.{direction}"
            xs = [statistics.mean(vals[(s, key)]) - base[key] for s, _ in TRAINING]
            ax.plot(xs, rows, linestyle="none", markeredgewidth=0.8, **st)
        ax.set_xlim(-11, 5)
        ax.set_xticks([-10, -5, 0, 5], ["$-10$", "$-5$", "$0$", "$5$"])
        ax.set_ylim(-0.6, len(TRAINING) - 0.4)
        ax.set_yticks(rows, [label for _, label in TRAINING] if k == 0 else [""] * len(rows))
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel("Change in chrF++")
        panel_title(ax, "ab"[k], title)
    handles = [Line2D([], [], linestyle="none", marker="o", markerfacecolor=INK, markeredgecolor=INK,
                      markersize=3.4, markeredgewidth=0.8, label="Sidaama to English"),
               Line2D([], [], linestyle="none", marker="s", markerfacecolor="white", markeredgecolor=INK,
                      markersize=4.8, markeredgewidth=0.8, label="English to Sidaama"),
               Patch(facecolor=BAND, edgecolor="none", label="Within three points")]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(115 / WIDTH, 0.995), ncol=3,
               handleheight=0.9)
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(HERE / "results"))
    ap.add_argument("--out", default=str(HERE / "paper"))
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    vals = test_chrf(a.results)
    stats = json.loads((Path(a.results) / "text_stats.json").read_text(encoding="utf-8"))
    ok = all([save(fig_corpus(stats), "fig_corpus", a.out, a.results),
              save(fig_unseen(stats), "fig_unseen", a.out, a.results),
              save(fig_gap(vals), "fig_gap", a.out, a.results),
              save(fig_curve(vals), "fig_learning_curve", a.out, a.results),
              save(fig_training(vals), "fig_training", a.out, a.results)])
    print("all figures pass the geometry check" if ok else "GEOMETRY PROBLEMS: see above")


if __name__ == "__main__":
    main()
