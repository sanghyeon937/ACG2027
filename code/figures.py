"""Draws the three figures of the paper into figures/ from the stored results.

Fig. 1 repeats one search with 100 visits, so it needs gcc. The script also prints how many of the other agents play
its move b (Sect. 1).

  python code/figures.py
"""

import csv, tempfile
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Rectangle
from matplotlib.transforms import blended_transform_factory as blend
from two_games import *

OUT = HERE / "figures"
NO_DATE = {"CreationDate": None}  # the same figure gives the same file
BLUE, ORANGE, DARK, GRAY, SHADE = "#2166AC", "#C8620F", "#222222", "#6B6B6B", "#EFEFEF"
mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"]})
mpl.rcParams.update({"font.size": 8, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7})
mpl.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.unicode_minus": True})
mpl.rcParams.update({"axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42})
mpl.rcParams.update({"xtick.major.size": 3, "ytick.major.size": 3, "legend.frameon": False})


def position():
    """Fig. 1: a Connect Four position, and what the judge sees of its two winning moves"""
    judge = "exp1/connect4_az_7"
    others = [x for m in ("az", "ppo") for i in range(1, 9) if (x := f"exp1/connect4_{m}_{i}") != judge]
    record = np.fromfile(POSITIONS / "connect4_random.set", np.uint8).reshape(-1, 72)[3920]
    with tempfile.TemporaryDirectory() as folder:
        file = Path(folder) / "position.set"
        record.tofile(file)
        P, N, Q = rows(judge, "search", file, 100)[0].reshape(3, 7)
        played = [search(x, file, 1)[0].argmax() for x in others]  # their most probable moves
    print(f"Sect. 1: {played.count(4)} of the {len(others)} other agents play b")
    stones = [int(x) for x in record[:16].view("<u8")]
    has = lambda side, c, r: stones[side] >> (7 * c + r) & 1
    h = 1.3
    fig = plt.figure(figsize=(4.8, h))
    w = 7.4 / 6.4 * 0.86 * h / 4.8
    ax = fig.add_axes([0.03, 0.13, w, 0.86], xlim=(-0.7, 6.7), ylim=(-0.7, 5.7), aspect="equal")
    ax.axis("off")
    ax.add_patch(Rectangle((-0.55, -0.55), 7.1, 6.1, fc="#F3F3F3", ec=GRAY, lw=0.7))
    for c in range(7):
        for r in range(6):
            if has(0, c, r):
                ax.add_patch(Circle((c, r), 0.4, fc=DARK, ec=DARK, lw=0.8))
            elif has(1, c, r):
                ax.add_patch(Circle((c, r), 0.4, fc="white", ec=DARK, lw=0.9))
            else:
                ax.add_patch(Circle((c, r), 0.07, fc="#BBBBBB", ec="none"))
        ax.text(c, -0.95, str(c + 1), ha="center", va="top", fontsize=7, color=GRAY)
    moves = [("a", 3, ORANGE), ("b", 4, BLUE)]
    for name, c, color in moves:
        r = sum(has(0, c, k) or has(1, c, k) for k in range(6))
        ax.add_patch(Circle((c, r), 0.42, fc="white", ec=color, lw=1.5))
        ax.text(c, r - 0.03, name, ha="center", va="center", fontsize=8, fontweight="bold", color=color)
    x0 = 0.03 + w + 0.05
    ax = fig.add_axes([x0, 0.0, 0.995 - x0, 1.0], xlim=(0, 1), ylim=(0, 9.6))
    ax.axis("off")
    verdict = lambda c: "marked right" if N[c] == N.max() else "marked wrong"
    bars = [
        ("Network\u2019s probability", P, lambda c: f"{100 * P[c]:.0f}%"),
        ("Search visits (of 100)", N / 100, lambda c: f"{N[c]:.0f}, {verdict(c)}"),
        ("Mean value (at most 1)", Q, lambda c: f"{Q[c]:.2f}"),
    ]
    for i, (title, value, label) in enumerate(bars):
        top = 8.35 - 3.1 * i
        ax.text(0.365, top - 0.55, title, ha="right", va="center", fontsize=7.5)
        for (name, c, color), y in zip(moves, (top, top - 1.12)):
            ax.text(0.392, y - 0.02, name, ha="center", va="center", fontsize=8, fontweight="bold", color=color)
            ax.add_patch(Rectangle((0.415, y - 0.42), 0.37 * value[c], 0.84, fc=color, ec="none"))
            ax.text(0.425 + 0.37 * value[c], y, label(c), ha="left", va="center", fontsize=7.5)
    fig.savefig(OUT / "fig1_position.pdf", metadata=NO_DATE)
    fig.savefig(OUT / "fig1_position.png", dpi=250)  # for the README


def own_search():
    """Fig. 3: a) the entropy coefficient; b) AlphaZero-style minus PPO, true and as seen by own search"""
    table = read_csv("own_search.csv")

    def scores(e, g, column):
        find = lambda m: [r for r in table if (r["experiment"], r["game"], r["method"]) == (e, g, m)]
        return [np.array([float(r[column]) for r in find(m)]) for m in ("az", "ppo")]

    def line(name, e, g, where, check=""):
        """name, game, true gap, gap seen with 100 visits, with 1,000 visits, correctly ordered pairs"""
        true, seen = scores(e, g, f"{where}: accuracy"), scores(e, g, f"{where}: own search 100{check}")
        more = None if check else gap(*scores(e, g, f"{where}: own search 1000"))[0]
        return name, g, gap(*true), gap(*seen), more, f"{pairs(*true, *seen)}/{len(true[0]) * len(true[1])}"

    lines = ["Random positions"]
    for g in GAMES:
        for e in ("exp1", "exp2"):
            lines.append(line(f"{GAMES[g]}, Exp. {e[3]}", e, g, "random"))
            if g == "connect4":
                lines.append(line("with win check", e, g, "random", ", win check"))
    lines.append("Agents\u2019 own games")
    lines += [line(f"{GAMES[g]}, Exp. {e[3]}", e, g, "games") for g in GAMES for e in ("exp1", "exp2")]

    n, bottom, top = len(lines), 0.245, 0.885
    fig = plt.figure(figsize=(4.8, 2.36))
    ax = fig.add_axes([0.625, bottom, 0.305, top - bottom], xlim=(-11, 14), ylim=(-0.6, n - 0.4), yticks=[])
    side, left = blend(ax.transAxes, ax.transData), blend(fig.transFigure, ax.transData)
    ax.axvspan(-11, 0, color=SHADE, lw=0, zorder=0)
    ax.axvline(0, color=GRAY, lw=0.6, zorder=1)
    for i, x in enumerate(lines):
        y = n - 1 - i
        if isinstance(x, str):
            ax.text(0.389, y, x, transform=left, ha="left", va="center", fontsize=7.5, fontweight="bold")
            continue
        name, g, true, own, more, right = x
        color = BLUE if g == "connect4" else ORANGE
        ax.text(0.616, y, name, transform=left, ha="right", va="center", fontsize=7.5)
        for q, fmt, c, size, z in ((true, "D", DARK, 3.3, 4), (own, "o", color, 3.7, 3)):
            bar = [[q[0] - q[1]], [q[2] - q[0]]]
            ax.errorbar(q[0], y, xerr=bar, fmt=fmt, ms=size, mfc=c, mec=c, ecolor=c, elinewidth=0.8, zorder=z)
        if more is not None:
            ax.plot(more, y, "o", ms=3.7, mfc="white", mec=color, mew=0.8, zorder=2.5)
        ax.text(1.13, y, right, transform=side, ha="center", va="center", fontsize=7)
    ax.text(1.13, n - 0.42, "Pairs\nright", transform=side, ha="center", va="bottom", fontsize=7, linespacing=0.95)
    ax.spines["left"].set_visible(False)
    ax.set_xticks([-10, -5, 0, 5, 10])
    ax.set_xlabel("AlphaZero-style minus PPO (points)", labelpad=2)

    table = read_csv("entropy.csv")
    coefficients = sorted({r["coefficient"] for r in table}, key=float)
    x = [float(c) for c in coefficients]
    ax = fig.add_axes([0.074, bottom, 0.25, top - bottom], ylim=(64, 88), yticks=[65, 70, 75, 80, 85])
    for g, color, x0, y0 in (("othello", ORANGE, 0.0052, 80.2), ("connect4", BLUE, 0.0115, 65.9)):
        mean = lambda column: [
            np.mean([float(r[column]) for r in table if (r["game"], r["coefficient"]) == (g, c)]) for c in coefficients
        ]
        accuracy, own = mean("accuracy"), mean("own search 100")
        ax.plot(x, accuracy, "-", color=color, lw=1.1)
        ax.plot(x, accuracy, "D", color=DARK, ms=3.0)
        ax.plot(x, own, "--", color=color, lw=1.1)
        ax.plot(x, own, "o", color=color, ms=3.6)
        ax.text(x0, y0, GAMES[g], color=color, fontsize=7.5, va="center")
    ax.set_xscale("log")
    ax.set_xticks(x, coefficients)
    ax.minorticks_off()
    ax.set_xlabel("Entropy coefficient (PPO)", labelpad=2)
    ax.set_ylabel("Accuracy, score (%)", labelpad=2)
    for x0, letter, title in ((0.004, "a", "One training setting"), (0.389, "b", "Two training methods")):
        fig.text(x0, 0.957, letter, fontweight="bold", fontsize=9, va="center")
        fig.text(x0 + 0.031, 0.957, title, fontsize=8, va="center")
    marks = [("D", DARK, DARK, 3.6, "exact answer"), ("o", GRAY, GRAY, 4, "own search, 100 visits")]
    marks += [("o", "white", GRAY, 4, "own search, 1,000 visits")]
    handles = [Line2D([], [], ls="none", marker=m, ms=s, mfc=f, mec=e, label=t) for m, f, e, s, t in marks]
    place = dict(loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.022))
    fig.legend(handles=handles, fontsize=7.5, handletextpad=0.2, columnspacing=1.6, **place)
    fig.savefig(OUT / "fig3_own_search.pdf", metadata=NO_DATE)


def full_board():
    """Fig. 2: strength in the round robin and the grades of three kinds of judges by two rules"""
    folder = HERE / "data" / "full_board"
    with open(folder / "agents.csv", newline="") as f:
        table = list(csv.DictReader(f))
    with open(folder / "table2.csv", newline="") as f:
        right = {x["judges and rule"]: float(x["right pairs (%)"]) for x in csv.DictReader(f) if x["agents"] == "16 agents"}
    looks = {"Maia": ("o", BLUE, 3.9), "Leela": ("s", ORANGE, 3.7), "Stockfish": ("^", DARK, 4.4)}
    judges = [("four Maia", "Maia", "Maia judges"), ("two Leela", "Leela", "Leela judges"), ("Stockfish", "Stockfish", "Stockfish as judge")]
    fig, axes = plt.subplots(2, 3, figsize=(4.8, 2.72), sharex=True, sharey="row")
    fig.subplots_adjust(left=0.098, right=0.995, top=0.92, bottom=0.196, wspace=0.08, hspace=0.13)
    for row, rule in zip(axes, ("same move", "mean loss")):
        for ax, (judge, kin, title) in zip(row, judges):
            sign = 1 if rule == "same move" else -1  # stored as minus the loss
            strength = np.array([float(r["points among all agents (%)"]) for r in table])
            grade = np.array([float(r[f"{judge}, {rule}"]) for r in table])
            for family, (marker, color, size) in looks.items():
                use = np.array([r["family"] == family for r in table])
                fill = color if family == kin else "white"
                ax.plot(strength[use], sign * grade[use], marker, ms=size, mfc=fill, mec=color, mew=0.9, ls="none")
            corner = (0.97, 0.95, "top", "right") if (judge, rule) == ("four Maia", "same move") else (0.97, 0.06, "bottom", "right")
            share = right[f"{title.removesuffix(' as judge')}, {rule}"]
            ax.text(*corner[:2], f"pairs right: {int(share + 0.5)}%", transform=ax.transAxes, fontsize=7, va=corner[2], ha=corner[3])
            if rule == "same move":
                ax.set_title(title, fontsize=8, loc="left", pad=3)
            ax.margins(0.07, 0.1)
        row[0].set_ylabel("Same move (%)" if rule == "same move" else "Mean loss (points)", labelpad=2)
    axes[1, 0].set_yticks([1, 2, 3, 4])
    axes[1, 0].invert_yaxis()
    fig.supxlabel("Points in the round robin (%)", fontsize=7.5, x=0.55, y=0.08)
    handles = [Line2D([], [], ls="none", marker=m, ms=s, mfc=c, mec=c, label=k) for k, (m, c, s) in looks.items()]
    fig.legend(handles=handles, fontsize=7.5, ncol=3, loc="lower center", bbox_to_anchor=(0.55, -0.025), handletextpad=0.1, columnspacing=1.6)
    fig.savefig(OUT / "fig2_full_board.pdf", metadata=NO_DATE)
    return fig


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    position()
    full_board()
    own_search()
