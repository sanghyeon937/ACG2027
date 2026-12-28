# Mean loss in win probability from the stored Stockfish values of every move: Leela minus Maia,
# and correctly ordered pairs. No Stockfish needed.
# usage: python sf_mean_loss.py      (reads ../stockfish/out, ../stockfish/top_*.pkl and ../chess/ord*.pkl)
import sys, os, numpy as np

H = os.path.dirname(os.path.abspath(__file__)) + "/"
sys.path.insert(0, H + "../stockfish/")
import sfan

for s, name in (("ord", "first 2,000 (seed 2027)"), ("ord2", "second 2,000 (seed 2028)")):
    pos, R = sfan.load(s)
    T = sfan.tops(s, pos)
    n = len(pos)
    best = np.array([max(p[2].values()) for p in pos])
    w = [{m: sfan.win(x) for m, x in R[i]["B"].items()} for i in range(n)]
    true = np.array([[pos[i][2][T[a][i]] == best[i] for i in range(n)] for a in range(13)], float)
    loss = np.array([[w[i][T[a][i]] - max(w[i].values()) for i in range(n)] for a in range(13)])
    top = np.array([[T[a][i] == R[i]["A"] for i in range(n)] for a in range(13)], float)
    rg = np.random.default_rng(5)
    for part, u in (("all", best > -9), ("drawn", best == 0), ("won", best == 1)):
        k = np.flatnonzero(u)
        t = true[:, k].mean(1)
        d = loss[9:][:, k].mean(0) - loss[:9][:, k].mean(0)
        lo, hi = np.percentile([d[rg.integers(0, len(k), len(k))].mean() for _ in range(20000)], [2.5, 97.5])
        pairs = lambda X: "%d/%d" % (
            sum((X[l] - X[m]) * (t[l] - t[m]) > 1e-12 for l in range(9, 13) for m in range(9) if t[l] != t[m]),
            sum(t[l] != t[m] for l in range(9, 13) for m in range(9)),
        )
        print(
            name,
            part,
            len(k),
            "mean loss: Leela loses %.2f [%.2f, %.2f] points less, pairs right" % (d.mean(), lo, hi),
            pairs(loss[:, k].mean(1)),
            "| best move, pairs right",
            pairs(top[:, k].mean(1)),
        )
