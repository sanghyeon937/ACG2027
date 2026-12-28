"""Do the chess judges still reverse the order with other policy temperatures? (Sect. 5.4, post hoc)

Four Maia judges grade the 600 drawn positions of chess/ord.pkl with 100 visits, as in the paper, but the move
probabilities of every node are taken at a higher softmax temperature: 1.359 (the default of PolicyTemperature in the
source of Leela Chess Zero in December 2026), 2 and 2.2 (an earlier default, still given in the project's wiki).
followup2/ used 1.359 and 2, too.
usage: python followup4/temperature.py        counts the gaps from the stored visits (needs numpy only)
       python followup4/temperature.py run    searches again; needs the networks (chess/get_files.py) and PyTorch,
                                              about 15 minutes
A gap is the mean score of the four Leela networks minus that of the nine Maia networks, in percentage points; a judge
never grades itself.
"""

import os, pickle, sys
import numpy as np

H = os.path.dirname(os.path.abspath(__file__)) + "/../"
FILE = H + "followup4/temperature_visits.npz"
JUDGES = ["maia-1100", "maia-1300", "maia-1500", "maia-1900"]
TEMP = (1.359, 2.0, 2.2)
NET = [f"maia-{r}" for r in range(1100, 2000, 100)] + ["lc0-591226", "lc0-703810", "lc0-744204", "lc0-752187"]
load = lambda f: pickle.load(open(f, "rb"))


def store(R, ix):
    """R[t][j]: the results of cz.run for temperature t and judge j; ix: numbers of the positions in chess/ord.pkl"""
    r0 = R[0][0]
    assert all([a["mv"] for a in q] == [a["mv"] for a in r0] for t in R for q in t)
    f = lambda k, d: np.array([[np.concatenate([a["marks"][0][k] for a in q]) for q in t] for t in R], d)
    np.savez_compressed(
        FILE,
        position=np.asarray(ix),
        moves_per_position=np.array([len(a["mv"]) for a in r0]),
        moves=np.concatenate([a["mv"] for a in r0]),
        temperature=np.array(TEMP),
        judge=np.array(JUDGES),
        visits=f(0, np.int16),
        values=f(1, np.float32),
    )


def ci(x, B=20000):
    rng = np.random.default_rng(0)
    n = len(x)
    return np.percentile(
        np.concatenate([x[rng.integers(0, n, (500, n))].mean(1) for _ in range(B // 500)]), [2.5, 97.5]
    )


if __name__ == "__main__":
    D = load(H + "chess/ord.pkl")
    best = np.array([max(d[2].values()) for d in D])
    drawn = np.flatnonzero(best == 0)  # d: pieces, FEN, exact result of every move
    if sys.argv[1:] == ["run"]:
        sys.path.insert(0, H + "chess")
        import chess, cz

        B = [chess.Board(D[i][1]) for i in drawn]
        store([[cz.run(cz.Net(H + f"chess/{j}.pb.gz"), B, 100, {100}, temp=t) for j in JUDGES] for t in TEMP], drawn)
    own = {x: load(H + f"chess/main/{x}_ord_own.pkl")["R"] for x in NET}
    move = {
        x: [r["mv"][int(np.argmax(r["P"]))] for r in own[x]] for x in NET
    }  # every network plays its most probable move
    Z = np.load(FILE)
    assert (Z["position"] == drawn).all()
    cut = np.cumsum(Z["moves_per_position"])[:-1]
    mv = np.split(Z["moves"], cut)
    few = np.array([sum(v == 0 for v in D[i][2].values()) for i in drawn]) < 9
    true = 100 * np.array([[D[i][2][move[x][i]] == 0 for i in drawn] for x in NET])
    d = true[9:].mean(0) - true[:9].mean(0)
    print("600 drawn positions; exact gap %+.1f [%+.1f, %+.1f]\n" % (d.mean(), *ci(d)))
    print(
        f'{"temperature":>12}{"mean top probability":>22}{"judges right":>18}{"gap":>26}{"pairs right":>13}{"fewer than 9 right moves":>32}'
    )
    for k, t in enumerate((1.0,) + TEMP):
        S = np.full((4, 13, len(drawn)), np.nan)
        right = []
        top = []
        for a, j in enumerate(JUDGES):
            N = (
                [np.asarray(own[j][i]["marks"][0][0], float) for i in drawn]
                if k == 0
                else np.split(Z["visits"][k - 1, a].astype(float), cut)
            )
            W = [
                dict(zip(m if k else own[j][i]["mv"], (n == n.max()) / (n == n.max()).sum()))
                for m, n, i in zip(mv, N, drawn)
            ]
            right.append(100 * np.mean([sum(p for m, p in w.items() if D[i][2][m] == 0) for w, i in zip(W, drawn)]))
            P = [np.asarray(own[j][i]["P"], float) ** (1 / t) for i in drawn]
            top.append(100 * np.mean([(p / p.sum()).max() for p in P]))
            for b, x in enumerate(NET):
                if x != j:
                    S[a, b] = [w[move[x][i]] for w, i in zip(W, drawn)]
        s = 100 * np.nanmean(S, 0)
        g = s[9:].mean(0) - s[:9].mean(0)
        m = s.mean(1)
        ok = sum(m[l] > m[q] for l in range(9, 13) for q in range(9))
        print(
            f'{t:12}{np.mean(top):21.0f}%{f"{min(right):.1f} to {max(right):.1f}%":>18}'
            + "%26s" % ("%+.1f [%+.1f, %+.1f]" % (g.mean(), *ci(g)))
            + f"{ok:>10}/36"
            + "%32s" % ("%+.1f [%+.1f, %+.1f]" % (g[few].mean(), *ci(g[few])))
        )
