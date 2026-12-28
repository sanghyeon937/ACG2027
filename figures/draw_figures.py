"""Draws Fig. 2 (fig2_remedies.pdf) and Fig. 3 (fig3_chess.pdf) of the paper from the stored results.

Needs numpy and matplotlib.
usage: python figures/draw_figures.py results/chess_drawn_won.csv exp3/result.pkl <folder to save in>
"""

import sys, csv, pickle, os
import numpy as np, matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt

CSV, RES, OUT = sys.argv[1:4]
mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
        "font.size": 8,
        "axes.titlesize": 8,
        "axes.labelsize": 7.5,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "axes.unicode_minus": True,
    }
)
BL, OR, DK, GR = "#2166AC", "#C8620F", "#222222", "#6B6B6B"


def chess():
    # gap Leela minus Maia by judge, drawn and won positions; filled: first set, open: new positions
    # (Stockfish: second set)
    W = {}
    for q in csv.reader(open(CSV)):
        if q[0] != "positions":
            W[q[0].split()[0], q[1], q[3]] = [float(z) for z in q[4:9]]
    R = [
        ("Exact answer", "exact", "D", DK, "new"),
        None,
        ("Own search (100)", "own search", "v", DK, "new"),
        ("Nine Maia judges (100)", "nine Maia, same move, 100", "o", BL, "new"),
        ("Four Maia judges (1,000)", "four Maia, same move, 1000", "o", BL, "new"),
        ("Four Maia judges (10,000)", "four Maia, same move, 10000", "o", BL, "new"),
        ("Four Leela judges (100)", "four Leela, same move, 100", "s", OR, "new"),
        ("Stockfish best move", "Stockfish best move", "^", GR, "second"),
        None,
        ("Stockfish win probability", "Stockfish win probability", "^", GR, "second"),
        ("Stockfish mean loss", "Stockfish mean loss", "^", GR, "second"),
        ("Four Maia, separate search", "four Maia, separate search", "o", BL, "new"),
        ("Four Maia, mean loss", "four Maia, mean loss", "o", BL, "new"),
    ]
    n = len(R)
    h = 0.67 + 0.153 * n
    fig, axs = plt.subplots(1, 2, figsize=(4.8, h), sharey=True)
    fig.subplots_adjust(left=0.338, right=0.745, top=1 - 0.31 / h, bottom=0.36 / h, wspace=0.07)
    neg = lambda v: f"{v:+.1f}".replace("-", "\u2212")
    none = "\u2013"
    for ax, p, t in zip(axs, ("drawn", "won"), ("Drawn positions", "Won positions")):
        ax.axvspan(-21, 0, color="#EFEFEF", lw=0, zorder=0)
        ax.axvline(W["first", p, "exact"][0], ls="--", lw=0.8, color=GR, zorder=1)
        ax.set_title(t, fontsize=7.5, loc="left", pad=3)
        for i, r in enumerate(R):
            if r is None or "mean loss" in r[1]:
                continue
            for s, dy, fc in (("first", 0.17, r[3]), (r[4], -0.19, "white")):
                q = W.get((s, p, r[1]))
                if q:
                    ax.errorbar(
                        q[0],
                        n - 1 - i + dy * ((r[4], p, r[1]) in W),
                        xerr=[[q[0] - q[1]], [q[2] - q[0]]],
                        fmt=r[2],
                        ms=3.3,
                        mfc=fc,
                        mec=r[3],
                        ecolor=r[3],
                        elinewidth=0.8,
                        mew=0.8,
                        zorder=3,
                    )
        ax.set_xlim(-21, 18)
        ax.set_xticks([-20, -10, 0, 10])
        ax.tick_params(axis="y", length=0)
    axs[0].set_yticks([n - 1 - i for i, r in enumerate(R) if r], [r[0] for r in R if r])
    axs[0].set_ylim(-0.6, n - 0.45)
    fig.supxlabel("Leela minus Maia (points)", fontsize=7.5, x=0.54, y=0.012)
    for i, t in zip([i for i, r in enumerate(R) if r is None], ("Same-move rule", "Other rules")):
        axs[0].annotate(
            t,
            (0, n - 1 - i),
            xycoords=("axes fraction", "data"),
            xytext=(-3.5, 0),
            textcoords="offset points",
            ha="right",
            va="center",
            fontsize=7.5,
            fontweight="bold",
        )
    X = (1.27, 1.51, 1.87, 2.17)
    tr = mpl.transforms.blended_transform_factory(axs[1].transAxes, axs[1].transData)
    for i, r in enumerate(R):
        if r is None:
            continue
        q = [W.get(("first", p, r[1])) for p in ("all", "drawn", "won")]
        for x, t in zip(
            X,
            [none if "mean loss" in r[1] or q[0] is None else neg(q[0][0])]
            + [none if z is None else str(int(z[3])) for z in q],
        ):
            axs[1].text(x, n - 1 - i, t, transform=tr, ha="right", va="center", fontsize=7)
    for x, t in zip(X, ("all", "all", "drawn", "won")):
        axs[1].text(x, n - 0.42, t, transform=tr, ha="right", va="bottom", fontsize=7)
    axs[1].text(X[0], n + 0.33, "Gap", transform=tr, ha="right", va="bottom", fontsize=7.5)
    axs[1].text((X[1] - 0.09 + X[3]) / 2, n + 0.33, "Pairs right", transform=tr, ha="center", va="bottom", fontsize=7.5)
    fig.savefig(os.path.join(OUT, "fig3_chess.pdf"))
    if os.environ.get("CHECK_PNG"):
        fig.savefig(os.environ["CHECK_PNG"], dpi=200)
    plt.close(fig)


def remedies():  # Experiment 3: score gap against true gap for 12 group comparisons, the truly better group first
    S = {"pH": slice(0, 9), "pL": slice(9, 18), "zH": slice(18, 27), "zL": slice(27, 36)}
    C = [("zH", "pH"), ("zL", "pL"), ("pH", "zL"), ("zH", "pL"), ("zH", "zL"), ("pH", "pL")]
    K = ("self, same move", "self, each move", "others, same move", "others, each move")
    R = pickle.load(open(RES, "rb"))
    fig, axs = plt.subplots(1, 4, figsize=(4.8, 1.8), sharey=True)
    for i, (ax, t) in enumerate(
        zip(
            axs,
            ("Own search,\nsame move", "Own search,\nseparate", "Other agents,\nsame move", "Other agents,\nseparate"),
        )
    ):
        ax.axhspan(-15, 0, color="#EFEFEF", lw=0, zorder=0)
        ax.plot([0, 10], [0, 10], ls="--", lw=0.8, color=GR, zorder=1)
        for g, mk, k, l in (("c4", "o", BL, "Connect Four"), ("ot", "s", OR, "Othello")):
            X = R[g][0]
            gap = lambda v, c: 100 * (np.mean(v[S[c[0]]]) - np.mean(v[S[c[1]]]))
            for amt in (False, True):
                cs = C[4:] if amt else C[:4]
                ax.plot(
                    [gap(X["truth"], c) for c in cs],
                    [gap(X[K[i]], c) for c in cs],
                    ls="none",
                    marker=mk,
                    ms=3.7,
                    mfc="white" if amt else k,
                    mec=k,
                    mew=0.9,
                    label=f"{l}, {'amount' if amt else 'method'}",
                    zorder=3,
                )
        ax.set_xlim(-0.8, 10)
        ax.set_ylim(-15, 18)
        ax.set_xticks([0, 5, 10] if i == 3 else [0, 5])
        ax.set_yticks([-10, 0, 10])
        ax.set_title(t, fontsize=8, loc="left")
    axs[0].set_ylabel("Score gap (points)")
    fig.supxlabel("True accuracy gap (points)", fontsize=7.5, x=0.55, y=0.125)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(
        h,
        l,
        loc="lower center",
        ncols=4,
        bbox_to_anchor=(0.52, -0.035),
        fontsize=7,
        frameon=False,
        handletextpad=0.2,
        columnspacing=1.0,
    )
    fig.subplots_adjust(left=0.095, right=0.985, top=0.825, bottom=0.305, wspace=0.08)
    fig.savefig(os.path.join(OUT, "fig2_remedies.pdf"))
    plt.close(fig)


chess()
remedies()
print("saved")
