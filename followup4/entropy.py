"""Does own search order agents of ONE training method correctly when one training setting differs?
(Sect. 5.1, post hoc)

PPO agents trained as the short-trained ones of Experiment 3 (128 units; 3,333,333 self-play moves in Connect Four,
333,333 in Othello), except for the entropy coefficient, which was 0.02 there: five coefficients, nine new runs each,
in both games. An agent plays its most probable move on the 12,000 random positions and is graded by its own search
with 100 visits under the same-move rule.

usage: python followup4/entropy.py          tables and gaps from the stored results (entropy.csv); needs numpy
       python followup4/entropy.py grade    grades the 90 stored networks again and writes entropy.csv; needs gcc,
                                            about 1 minute on 2 cores
       python followup4/entropy.py run      trains the networks again first, about 25 minutes on 2 cores
The programs are compiled for the processor at hand (-march=native -ffast-math), so another processor can give
slightly different networks.
"""

import csv, os, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
import numpy as np

H = os.path.dirname(os.path.abspath(__file__)) + "/"
NET = H + "networks/"
POS = H + "../two_games/positions/"
GAMES = {
    "c4": ("Connect Four", 1, 7, 3333333, 20, 992000),
    "ot": ("Othello", 2, 36, 333333, 16, 991000),
}  # name, GAME, moves, self-play moves, random opening moves, first seed - 1
COEF = ("0.005", "0.02", "0.05", "0.1", "0.2")
RUNS = range(1, 10)
name = lambda g, e, i: f"{NET}{g}_p_e{e}_{i}.net"


def build(tmp):
    for g, (_, k, *_r) in GAMES.items():
        subprocess.run(
            [
                "gcc",
                "-O3",
                "-march=native",
                "-ffast-math",
                f"-DGAME={k}",
                "-DHID=128",
                "-o",
                tmp + g,
                H + "../two_games/gxk.c",
                "-lm",
            ],
            check=True,
            capture_output=True,
        )


def train(tmp, g, e, i):
    f = name(g, e, i)
    _, _, _, moves, opening, seed = GAMES[g]
    if os.path.exists(f):
        return
    subprocess.run(
        [tmp + g, "train", "p", str(seed + i), str(moves), e, str(opening), f + ".tmp"], check=True, capture_output=True
    )
    os.replace(f + ".tmp", f)


def grade(tmp, g, e, i):
    """accuracy, mean top probability and own-search score (same move, 100 visits, ties shared), in %"""
    A = GAMES[g][2]
    f = tempfile.mktemp(dir=tmp)
    sets = POS + g + "_T.set"
    n = os.path.getsize(sets) // 72
    subprocess.run([tmp + g, "dump", name(g, e, i), sets, f, str(n), "100"], check=True, capture_output=True)
    z = np.fromfile(f, "<f4").reshape(n, 3 * A)
    os.remove(f)
    P, N = z[:, :A], z[:, A : 2 * A]
    p = np.fromfile(sets, np.uint8).reshape(-1, 72)
    best = p[:, 28:32].copy().view(np.int32)[:, 0]
    v = p[:, 32:72].copy().view(np.int8)[:, :A]
    ix = np.arange(n)
    a = P.argmax(1)
    top = N == N.max(1, keepdims=True)
    return 100 * (v[ix, a] == best).mean(), 100 * P.max(1).mean(), 100 * (top[ix, a] / top.sum(1)).mean()


def t975(df, B=400001):
    """97.5% point of Student's t with df degrees of freedom, by integrating its density"""
    x = np.linspace(0, 60, B)
    y = (1 + x * x / df) ** (-(df + 1) / 2)
    c = np.cumsum((y[1:] + y[:-1]) / 2)
    return x[1:][np.searchsorted(c / c[-1], 0.95)]


def welch(a, b):
    """mean of a minus mean of b with its Welch 95% interval"""
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    s = np.sqrt(va + vb)
    df = (va + vb) ** 2 / (va**2 / (len(a) - 1) + vb**2 / (len(b) - 1))
    d = a.mean() - b.mean()
    t = t975(df)
    return f"{d:+.1f} [{d - t * s:+.1f}, {d + t * s:+.1f}]"


if __name__ == "__main__":
    if len(sys.argv) > 1:
        J = [(g, e, i) for g in ("ot", "c4") for e in COEF for i in RUNS]
        os.makedirs(NET, exist_ok=True)
        with tempfile.TemporaryDirectory() as d, ThreadPoolExecutor(os.cpu_count()) as ex:
            build(d + "/")
            if sys.argv[1] == "run":
                list(ex.map(lambda j: train(d + "/", *j), J))
            R = list(ex.map(lambda j: grade(d + "/", *j), J))
        with open(H + "entropy.csv", "w", newline="") as h:
            w = csv.writer(h, lineterminator="\n")
            w.writerow(["game", "entropy coefficient", "run", "seed", "accuracy", "top probability", "own search"])
            w.writerows(
                [GAMES[g][0], e, i, GAMES[g][5] + i, *("%.4f" % x for x in r)] for (g, e, i), r in sorted(zip(J, R))
            )
    rows = list(csv.DictReader(open(H + "entropy.csv")))
    for g, (game, *_) in GAMES.items():
        D = {
            e: np.array(
                [
                    [float(r[k]) for k in ("accuracy", "top probability", "own search")]
                    for r in rows
                    if (r["game"], r["entropy coefficient"]) == (game, e)
                ]
            )
            for e in COEF
        }
        print(
            f'\n{game}: PPO, nine runs per coefficient, 12,000 random positions; mean (standard deviation) in %\n  {"coefficient":>12}{"accuracy":>14}{"top probability":>18}{"own search":>14}'
        )
        for e, x in D.items():
            print(
                f"  {e:>12}"
                + "".join(f'{f"{m:.1f} ({s:.1f})":>{w}}' for m, s, w in zip(x.mean(0), x.std(0, ddof=1), (14, 18, 14)))
            )
        print("  two coefficients: true gap, gap seen by own search, pairs of agents that own search orders correctly")
        for i, a in enumerate(COEF):
            for b in COEF[i + 1 :]:
                A, B = D[a], D[b]
                k = np.sign(A[:, None, 0] - B[None, :, 0])
                s = np.sign(A[:, None, 2] - B[None, :, 2])
                print(
                    f"    {b:>5} minus {a:<6}{welch(B[:, 0], A[:, 0]):>24}{welch(B[:, 2], A[:, 2]):>26}{int((k * s > 0).sum()):>5}/{int((k != 0).sum())}"
                )
        x = np.concatenate(list(D.values()))
        r = lambda q: np.argsort(np.argsort(q))
        c = lambda i, j: np.corrcoef(r(x[:, i]), r(x[:, j]))[0, 1]
        print(
            f"  rank correlation of the own-search score over the 45 agents: with accuracy {c(2, 0):.2f}, with the top probability {c(2, 1):.2f}"
        )
