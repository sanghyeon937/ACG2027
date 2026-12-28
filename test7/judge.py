# Plan 7 from the stored visit counts: gap Leela minus Maia as seen by four Maia judges under the same-move rule,
# for every number of visits
# usage: python judge.py      (reads ../chess/ord.pkl, ../stockfish/top_ord.pkl and visits_*.npz; no networks needed)
import os, pickle, numpy as np

H = os.path.dirname(os.path.abspath(__file__)) + "/"
D = pickle.load(open(H + "../chess/ord.pkl", "rb"))
T = pickle.load(open(H + "../stockfish/top_ord.pkl", "rb"))
J = ["maia-1100", "maia-1300", "maia-1500", "maia-1900"]
CN = [f"maia-{r}" for r in range(1100, 2000, 100)] + ["lc0-591226", "lc0-703810", "lc0-744204", "lc0-752187"]
best = np.array([max(d[2].values()) for d in D])
right = np.array([sum(v == max(d[2].values()) for v in d[2].values()) for d in D])
true = np.array([[D[i][2][T[a][i]] == best[i] for i in range(len(D))] for a in range(13)], float)


def gap(x, B=2000, seed=12):
    I = np.random.default_rng(seed).integers(0, len(x), (B, len(x)))
    return "%+.1f [%+.1f, %+.1f]" % ((x.mean(),) + tuple(np.percentile(x[I].mean(1), [2.5, 97.5])))


for stage in ("all", "drawn"):
    F = [np.load(H + f"visits_{j}_{stage}.npz") for j in J]
    ix = F[0]["position"]
    cut = np.cumsum(F[0]["moves_per_position"])[:-1]
    mv = np.split(F[0]["moves"], cut)
    for k, m in enumerate(F[0]["marks"]):
        S = np.full((4, 13, len(ix)), np.nan)
        ok = np.zeros(4)
        for c, f in enumerate(F):
            for h, (i, v) in enumerate(zip(ix, np.split(f["visits"][k], cut))):
                t = v == v.max()
                w = dict(zip(mv[h], t / t.sum()))
                ok[c] += sum(p * (D[i][2][q] == best[i]) for q, p in w.items()) / len(ix)
                for a in range(13):
                    if CN[a] != J[c]:
                        S[c, a, h] = w[T[a][i]]
        s = np.nanmean(S, 0)
        d = 100 * (s[9:].mean(0) - s[:9].mean(0))
        print(f"{m:>6} visits, judges choose a right move in", " ".join("%.1f" % (100 * x) for x in ok), "%")
        for nm, u in (
            ("all positions", best[ix] > -9),
            ("drawn", best[ix] == 0),
            ("won", best[ix] == 1),
            ("drawn, fewer than 9 right", (best[ix] == 0) & (right[ix] < 9)),
            ("fewer than 9 right", right[ix] < 9),
            ("one right", right[ix] == 1),
        ):
            if stage == "drawn" and nm in ("all positions", "won", "fewer than 9 right"):
                continue
            if u.sum():
                a = s[:, u].mean(1)
                t = true[:, ix][:, u].mean(1)
                P = [(l, q) for l in range(9, 13) for q in range(9) if t[l] != t[q]]
                print(
                    "        %-26s" % nm,
                    int(u.sum()),
                    gap(d[u]),
                    "pairs right",
                    sum((a[l] - a[q]) * (t[l] - t[q]) > 1e-12 for l, q in P),
                    "/",
                    len(P),
                )
