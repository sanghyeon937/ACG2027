"""Do chess judges still reverse the order when their inputs for earlier positions are left empty?
(Sect. 5.4, post hoc)

The networks expect the last eight positions. In the paper the earlier ones repeat the current position (chess/cz.py);
here they are left empty.
usage: python checks/empty_history.py        counts the gaps from the stored searches (needs numpy only)
       python checks/empty_history.py run    searches again; needs the networks (chess/get_files.py) and PyTorch,
                                             about 4 minutes per judge
A gap is the mean score of the four Leela networks minus that of the Maia networks, in percentage points; a judge
never grades itself.
"""

import os, pickle, sys
import numpy as np

H = os.path.dirname(os.path.abspath(__file__)) + "/../"
JUDGES = ["maia-1100", "maia-1900"]
OUT = H + "checks/out/empty_%s.pkl"
NET = [f"maia-{r}" for r in range(1100, 2000, 100)] + ["lc0-591226", "lc0-703810", "lc0-744204", "lc0-752187"]
load = lambda f: pickle.load(open(f, "rb"))


def search(name, D):
    """100 visits per position, as in chess/czrun.py, with the planes of the seven earlier positions set to zero while
    they are unknown"""
    sys.path.insert(0, H + "chess")
    import chess, cz

    if not hasattr(cz, "repeat"):
        cz.repeat = cz.encode

        def encode(items):
            X = cz.repeat(items)
            for i, (h, _, _) in enumerate(items):
                X[i, 13 * len(h) : 104] = 0  # 13 planes for each known position, newest first
            return X

        cz.encode = encode
    return cz.run(cz.Net(H + f"chess/{name}.pb.gz"), [chess.Board(d[1]) for d in D], 100, {100})


def ci(x, B=20000):
    rng = np.random.default_rng(0)
    n = len(x)
    return np.percentile(
        np.concatenate([x[rng.integers(0, n, (500, n))].mean(1) for _ in range(B // 500)]), [2.5, 97.5]
    )


if __name__ == "__main__":
    D = load(H + "chess/ord.pkl")
    best = np.array([max(d[2].values()) for d in D])  # d: pieces, FEN, exact result of every move
    if sys.argv[1:] == ["run"]:
        for x in JUDGES:
            pickle.dump(dict(temp=1.0, R=search(x, D)), open(OUT % x, "wb"))
    MV = [[r["mv"][int(np.argmax(r["P"]))] for r in load(H + f"chess/main/{x}_ord_own.pkl")["R"]] for x in NET]
    true = np.array([[D[i][2][m] == b for i, (m, b) in enumerate(zip(mv, best))] for mv in MV], float)
    print(
        "exact gap, all 13 networks: %.1f\n\n%-11s%-22s%12s%26s%26s"
        % (
            100 * (true[9:].mean() - true[:9].mean()),
            "judge",
            "earlier positions",
            "judge right",
            "gap, all 2,000",
            "gap, 600 drawn",
        )
    )
    for x in JUDGES:
        for t, f in (("repeat the current one", H + f"chess/main/{x}_ord_own.pkl"), ("empty", OUT % x)):
            w = []
            for r in load(f)["R"]:
                N = np.asarray(r["marks"][0][0], float)
                top = N == N.max()
                w.append(dict(zip(r["mv"], top / top.sum())))
            S = np.array([[p[m] for p, m in zip(w, mv)] for mv in MV])
            maia = [a for a in range(9) if NET[a] != x]
            d = 100 * (S[9:].mean(0) - S[maia].mean(0))
            right = 100 * np.mean([sum(p for m, p in q.items() if D[i][2][m] == best[i]) for i, q in enumerate(w)])
            print(
                "%-11s%-22s%11.1f%%%26s%26s"
                % (x, t, right, *["%+.1f [%+.1f, %+.1f]" % (d[u].mean(), *ci(d[u])) for u in (best > -9, best == 0)])
            )
