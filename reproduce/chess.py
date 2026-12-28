"""The chess results of Sect. 5.4 (Table 3 and Fig. 3) from the stored search records.

Needs numpy only; no networks, no Stockfish.
Every gap is the mean score of the four Leela networks minus that of the nine Maia networks, in percentage points.
usage: python reproduce/chess.py [resamples, default 20000]
"""

import csv, os, pickle, sys
import numpy as np

H = os.path.dirname(os.path.abspath(__file__)) + "/../"
B = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
MAIA = [f"maia-{r}" for r in range(1100, 2000, 100)]
LEELA = ["lc0-591226", "lc0-703810", "lc0-744204", "lc0-752187"]
NET = MAIA + LEELA
FOUR = ["maia-1100", "maia-1300", "maia-1500", "maia-1900"]
load = lambda f: pickle.load(open(H + f, "rb"))
PAPER = {
    (r[0].split()[0], r[1], r[3]): r[4:]
    for r in list(csv.reader(open(H + "results/chess_drawn_won.csv", encoding="utf-8-sig")))[1:]
}
rng = np.random.default_rng(0)


def ci(x):
    n = len(x)
    m = np.concatenate([x[rng.integers(0, n, (min(500, B - i), n))].mean(1) for i in range(0, B, 500)])
    return np.percentile(m, [2.5, 97.5])


def summary(S, T, u, scale=100):
    """gap with its interval, and Leela-Maia pairs in the right order; S and T: network x position"""
    d = scale * (np.nanmean(S[9:][:, u], 0) - np.nanmean(S[:9][:, u], 0))
    s, t = np.nanmean(S[:, u], 1), T[:, u].mean(1)
    P = [(l, m) for l in range(9, 13) for m in range(9) if t[l] != t[m]]
    return d.mean(), *ci(d), sum((s[l] - s[m]) * (t[l] - t[m]) > 1e-12 for l, m in P), len(P)


D = load("chess/ord.pkl")
n = len(D)
best = np.array([max(d[2].values()) for d in D])  # d: piece signature, FEN, exact result of every move
right = np.array([sum(v == b for v in d[2].values()) for d, b in zip(D, best)])
REC = [load(f"chess/main/{x}_ord_own.pkl")["R"] for x in NET]  # each network's search with 100 visits
MV = [[r["mv"][int(np.argmax(r["P"]))] for r in R] for R in REC]  # the network's own move: highest probability
T = np.array([[D[i][2][MV[a][i]] == best[i] for i in range(n)] for a in range(13)], float)
S = np.full((13, 13, n), np.nan)
judge = np.zeros((13, n))  # judge x graded network x position
for j, R in enumerate(REC):
    for i, r in enumerate(R):
        N = np.asarray(r["marks"][0][0], float)
        top = N == N.max()
        w = dict(zip(r["mv"], top / top.sum()))
        judge[j, i] = sum(p * (D[i][2][m] == best[i]) for m, p in w.items())
        for a in range(13):
            S[j, a, i] = w[MV[a][i]]
own = S[np.arange(13), np.arange(13)].copy()
S[np.arange(13), np.arange(13)] = np.nan
panel = lambda names: np.nanmean(S[[NET.index(x) for x in names]], 0)
F = np.load(H + "results/chess_four_maia_scores.npz")

print(
    "Each Maia judge chose a right move in %.1f-%.1f%% of all 2,000 positions and in %.1f-%.1f%% of the 600 drawn ones (100 visits)."
    % (
        100 * judge[:9].mean(1).min(),
        100 * judge[:9].mean(1).max(),
        100 * judge[:9][:, best == 0].mean(1).min(),
        100 * judge[:9][:, best == 0].mean(1).max(),
    )
)
print(
    "\nTable 3: gap by the number of right moves\n%-12s%10s%24s%30s"
    % ("right moves", "positions", "true gap", "seen by the nine Maia judges")
)
for t, u in (
    ("1", right == 1),
    ("2-3", (right > 1) & (right < 4)),
    ("4-8", (right > 3) & (right < 9)),
    ("9 or more", right > 8),
):
    a, b = summary(T, T, u), summary(panel(MAIA), T, u)
    print("%-12s%10d%24s%30s" % (t, u.sum(), "%.1f [%.1f, %.1f]" % a[:3], "%.1f [%.1f, %.1f]" % b[:3]))

ROWS = [
    ("exact", T, 100),
    ("own search", own, 100),
    ("nine Maia, same move, 100", panel(MAIA), 100),
    ("four Leela, same move, 100", panel(LEELA), 100),
    ("four Maia, same move, 100", panel(FOUR), 100),
    ("four Maia, no preference, 500", F["first|no preference, 500"], 100),
    ("four Maia, no preference + tolerance, 500", F["first|no preference + tolerance, 500"], 100),
    ("four Maia, separate search", F["first|separate search, 25 per move"], 100),
    ("four Maia, mean loss", F["first|minus the loss in value"], 100),
]
print(
    "\nFig. 3, original 2,000 positions: gap [95%% interval], pairs right (mean loss: value x 100, not points); last column: largest difference from results/chess_drawn_won.csv\n%-44s%30s%30s%30s"
    % ("grading", "all", "drawn", "won")
)
for name, X, scale in ROWS:
    t = []
    dev = 0
    for part, u in (("all", np.ones(n, bool)), ("drawn", best == 0), ("won", best == 1)):
        r = summary(X, T, u, scale)
        t.append("%+.1f [%+.1f, %+.1f] %d/%d" % r)
        q = PAPER["first", part, name]
        dev = max(dev, abs(r[0] - float(q[0])))
        assert (r[3], r[4]) == (int(q[3]), int(q[4])), (name, part)
    print("%-44s%30s%30s%30s%10.3f" % (name, *t, dev))
print(
    "\nThe same four judges with 1,000 and 10,000 visits: python test7/judge.py\nStockfish: python stockfish/sfan.py ord ord2 and python followup3/sf_mean_loss.py"
)
