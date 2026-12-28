"""The 90 PPO agents of entropy.py beside other agents, with matched concentration and in direct games
(Sect. 5.1, post hoc)

1. Pairs of one of these agents and one of the nine short-trained AlphaZero-style agents of Experiment 3: does own
   search (same move, 100 visits) order them like the accuracies of the groups?
2. Own-search scores when the probabilities of every judge are rescaled to the same mean top probability (45, 60, 75
   or 90%), as in Experiment 3.
3. Direct games between the agents with the smallest and with the largest coefficient: each pair plays 200 random
   starts with both colors.

usage: python followup4/entropy_more.py            tables from the stored results (entropy.csv, matched.csv,
                                                   games.csv); needs numpy
       python followup4/entropy_more.py matched    grades the networks again and writes matched.csv; needs gcc,
                                                   about 17 minutes on one core
       python followup4/entropy_more.py games      plays the games again and writes games.csv; needs gcc,
                                                   about 10 seconds
"""

import csv, os, subprocess, sys, tempfile
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import entropy as E

H = E.H
COEF, RUNS, POS = E.COEF, E.RUNS, E.POS
LEVELS = ("0.45", "0.60", "0.75", "0.90")
SIZE = {"c4": (7, 42), "ot": (36, 36)}  # moves, squares


def compile_(source, g, out):
    subprocess.run(
        [
            "gcc",
            "-O3",
            "-march=native",
            "-ffast-math",
            f"-DGAME={E.GAMES[g][1]}",
            "-DHID=128",
            "-o",
            out,
            H + "../" + source,
            "-lm",
        ],
        check=True,
        capture_output=True,
    )


def matched(tmp, g, f):
    """accuracy of a network and its own-search score at the four levels, in %; test4/gxc.c reads the second weight
    matrix transposed"""
    A, C = SIZE[g]
    sets = f"{POS}{g}_T.set"
    p = np.fromfile(sets, np.uint8).reshape(-1, 72)
    n = len(p)
    ix = np.arange(n)
    v = p[:, 32:72].copy().view(np.int8)[:, :A]
    best = p[:, 28:32].copy().view("<i4")[:, 0]
    x = np.fromfile(f, "<f4")
    q = 2 * C * 128 + 128
    y = x.copy()
    y[q : q + 128 * 128] = x[q : q + 128 * 128].reshape(128, 128).T.ravel()
    y.tofile(tmp + "net")
    subprocess.run([tmp + g, "dump", tmp + "net", sets, tmp + "out", str(n), "1"], check=True, capture_output=True)
    a = np.fromfile(tmp + "out", "<f4").reshape(n, -1)[:, :A].argmax(1)
    subprocess.run([tmp + g, "dumpT", tmp + "net", sets, tmp + "out", "100", *LEVELS], check=True, capture_output=True)
    z = np.fromfile(tmp + "out", "<f4").reshape(len(LEVELS), n, 2, A)[:, :, 0]
    top = z == z.max(2, keepdims=True)
    return [100 * (v[ix, a] == best).mean()] + [100 * (t[ix, a] / t.sum(1)).mean() for t in top]


def rank(x):
    x = np.asarray(x, float)
    return np.array([(x < v).sum() + ((x == v).sum() + 1) / 2 for v in x])


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode:
        with tempfile.TemporaryDirectory() as d:
            d += "/"
            rows = []
            for g in ("c4", "ot"):
                compile_("test4/gxc.c" if mode == "matched" else "two_games/gxk.c", g, d + g)
                if mode == "matched":
                    rows += [
                        [E.GAMES[g][0], e, i, *("%.4f" % s for s in matched(d, g, E.name(g, e, i)))]
                        for e in COEF
                        for i in RUNS
                    ]
                else:
                    for i in RUNS:
                        for j in RUNS:
                            o = subprocess.run(
                                [
                                    d + g,
                                    "match",
                                    E.name(g, COEF[0], i),
                                    E.name(g, COEF[-1], j),
                                    "200",
                                    str(40000 + 100 * (i - 1) + j - 1),
                                    str(E.GAMES[g][4]),
                                ],
                                check=True,
                                capture_output=True,
                                text=True,
                            )
                            rows.append([E.GAMES[g][0], i, j, *o.stdout.split()])
        head = (
            ["game", "entropy coefficient", "run", "accuracy", *LEVELS]
            if mode == "matched"
            else ["game", f"run with {COEF[0]}", f"run with {COEF[-1]}", "won", "drawn", "lost"]
        )
        with open(f"{H}{mode}.csv", "w", newline="") as h:
            w = csv.writer(h, lineterminator="\n")
            w.writerow(head)
            w.writerows(rows)
    A, M, P = (list(csv.DictReader(open(H + f))) for f in ("entropy.csv", "matched.csv", "games.csv"))
    Z = np.load(H + "../followup3/exp3_scores.npz")
    for g, (game, *_) in E.GAMES.items():
        z = [100 * Z[f"{g}|{k}"][27:36].astype(float) for k in ("truth", "same 100|own")]
        print(
            f"\n{game}: nine short-trained AlphaZero-style agents, accuracy {z[0].mean():.1f}%, own search {z[1].mean():.1f}%"
        )
        print(
            "  against PPO agents with the coefficient: true gap, gap seen by own search (AlphaZero-style minus PPO), pairs that own search orders correctly"
        )
        for e in COEF:
            a, s = (
                np.array([float(r[k]) for r in A if (r["game"], r["entropy coefficient"]) == (game, e)])
                for k in ("accuracy", "own search")
            )
            print(
                f"  {e:>8}{E.welch(z[0], a):>24}{E.welch(z[1], s):>28}{int(((z[1][:, None] - s[None]) * np.sign(z[0].mean() - a.mean()) > 0).sum()):>6}/81"
            )
        X = np.array([[float(r[k]) for k in ("accuracy", *LEVELS)] for r in M if r["game"] == game])
        G = X.reshape(len(COEF), len(RUNS), -1).mean(1)
        print(
            "  own search with the mean top probability of every judge matched: rank correlation with accuracy over the 45 agents, largest difference between the five groups (points)"
        )
        for k, l in enumerate(LEVELS, 1):
            print(
                f"  {l:>8}{np.corrcoef(rank(X[:, 0]), rank(X[:, k]))[0, 1]:>10.2f}{G[:, k].max() - G[:, k].min():>8.2f}"
            )
        w = np.array([[float(r[k]) for k in ("won", "drawn", "lost")] for r in P if r["game"] == game])
        s = ((w[:, 0] + w[:, 1] / 2) / w.sum(1)).reshape(len(RUNS), len(RUNS))
        rng = np.random.default_rng(0)
        n = len(RUNS)
        b = [s[np.ix_(rng.integers(0, n, n), rng.integers(0, n, n))].mean() for _ in range(10000)]
        print(
            f"  direct games: the agents with {COEF[0]} scored {100 * s.mean():.1f}% [{100 * np.quantile(b, .025):.1f}, {100 * np.quantile(b, .975):.1f}] against those with {COEF[-1]} ({int(w.sum())} games; interval over training runs)"
        )
