"""Table 1 of the paper: agents graded by their own search (Experiments 1 and 2, 56 networks), and the same agents
graded by each other (Sect. 5.2).

Compiles the search program and runs every network again. Needs gcc and numpy, no GPU.
usage: python reproduce/table1.py [number of processes]
"""

import os, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
import numpy as np

H = os.path.dirname(os.path.abspath(__file__)) + "/../"
sys.path.insert(0, H + "two_games/")
sys.path.insert(0, H + "followup3/")
import win_check  # immed: which moves win at once in Connect Four

NET, POS, TMP = H + "two_games/networks/", H + "two_games/positions/", tempfile.mkdtemp() + "/"
ACT = dict(c4=7, ot=36)
INP = dict(c4=84, ot=72)
EXP = {1: ("", 128, 8), 2: ("w", 256, 6)}  # experiment: file mark, hidden units, agents per method
NAME = {
    ("c4", 1): "Connect Four, Exp. 1",
    ("ot", 1): "Othello, Exp. 1",
    ("c4", 2): "Connect Four, Exp. 2",
    ("ot", 2): "Othello, Exp. 2",
}


def rset(f, g):
    """Reads a position file (same as rset in two_games/acg.py): best result and the exact result of every move."""
    p = np.fromfile(f, np.uint8).reshape(-1, 72)
    return dict(best=p[:, 28:32].copy().view(np.int32)[:, 0], v=p[:, 32:72].copy().view(np.int8)[:, : ACT[g]])


def build(g, h):
    f = TMP + f"{g}{h}"
    subprocess.run(
        [
            "gcc",
            "-O3",
            "-march=native",
            "-ffast-math",
            f'-DGAME={1 if g == "c4" else 2}',
            f"-DHID={h}",
            "-o",
            f,
            H + "test5/settings_and_measures/gxs.c",
            "-lm",
        ],
        check=True,
    )


def ready(g, h, name):
    """The 128-unit program reads the second layer transposed."""
    f = NET + name + ".net"
    if h == 256:
        return f
    x = np.fromfile(f, "<f4")
    p = INP[g] * h + h
    x[p : p + h * h] = x[p : p + h * h].reshape(h, h).T.copy().ravel()
    x.tofile(TMP + name + ".tnet")
    return TMP + name + ".tnet"


def search(g, h, net, sets, visits, check):
    """The network's own search: its move, and the visits of every move for each number of visits."""
    n = os.path.getsize(sets) // 72
    f = tempfile.mktemp(dir=TMP)
    A = ACT[g]
    subprocess.run(
        [TMP + f"{g}{h}", "dump", net, sets, f, str(n)] + [str(v) for v in visits],
        check=True,
        env=dict(os.environ, WINCHK="1" if check else "0"),
    )
    z = np.fromfile(f, "<f4").reshape(n, -1)
    os.remove(f)
    return z[:, :A].argmax(1), [z[:, A * (1 + 2 * k) : A * (2 + 2 * k)] for k in range(len(visits))]


def credit(N, a):
    """Same-move rule: 1 if the agent's move has the most visits, ties shared."""
    top = N == N.max(1, keepdims=True)
    return top[np.arange(len(a)), a] / top.sum(1)


def tops(N):
    """Same-move rule: the credit that a search gives to every move."""
    top = N == N.max(1, keepdims=True)
    return (top / top.sum(1, keepdims=True)).astype(np.float32)


def job(x):
    g, e, m, i = x
    w, h, _ = EXP[e]
    net = ready(g, h, f"{g}{w}_{m}_{i}")
    o = {}
    S = rset(POS + g + "_T.set", g)
    a, (N,) = search(g, h, net, POS + g + "_T.set", [100], False)
    c = S["v"][np.arange(len(a)), a] == S["best"]
    s = credit(N, a)
    o.update(true=c.mean(), score=s.mean(), shared=(s * ~c).mean(), missed=((1 - s) * c).mean(), random=(a, c, tops(N)))
    f = POS + f"{g}{w}_O.set"
    S = rset(f, g)
    a, Ns = search(g, h, net, f, [100, 1000], g == "c4")
    o["true_own"] = (S["v"][np.arange(len(a)), a] == S["best"]).mean()
    for k, N in zip((100, 1000), Ns):
        s = credit(N, a)
        if g == "c4":  # the program checks the positions below the graded one; the graded position is checked here
            W = win_check.immed(f)
            s = np.where(W.any(1), credit(np.where(W, N + 1e-3, -1.0), a), s)
        o[f"own{k}"] = s.mean()
        if k == 100:  # what this search gives to every move, for grading the other agents
            J = tops(N)
            if g == "c4":
                J = np.where(W.any(1)[:, None], tops(np.where(W, N + 1e-3, -1.0)), J)
            o["games"] = a, S["v"][np.arange(len(a)), a] == S["best"], J
    return x, o


def pairs(t, s):  # z and p: scores of the AlphaZero-style and the PPO agents
    return sum(
        (s["z"][i] - s["p"][j]) * (t["z"].mean() - t["p"].mean()) > 0
        for i in range(len(s["z"]))
        for j in range(len(s["p"]))
    )


def others(D):
    """Scores of all agents (rows) from the search of every other agent (columns), and their accuracies, in %."""
    ix = np.arange(len(D[0][0]))
    M = 100 * np.array([[J[ix, a].mean() for _, _, J in D] for a, _, _ in D], float)
    np.fill_diagonal(M, np.nan)
    return M, 100 * np.array([c.mean() for _, c, _ in D])


def welch(a, b):
    """Mean of a minus mean of b with its Welch 95% interval over training runs."""
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    df = (va + vb) ** 2 / (va**2 / (len(a) - 1) + vb**2 / (len(b) - 1))
    x = np.linspace(0, 60, 400001)
    y = (1 + x * x / df) ** (-(df + 1) / 2)
    c = np.cumsum((y[1:] + y[:-1]) / 2)  # Student's t, integrated
    d = a.mean() - b.mean()
    w = x[1:][np.searchsorted(c / c[-1], 0.95)] * np.sqrt(va + vb)
    return f"{d:+.1f} [{d - w:+.1f}, {d + w:+.1f}]"


if __name__ == "__main__":
    for g in ACT:
        for h in (128, 256):
            build(g, h)
    J = [(g, e, m, i) for e in EXP for g in ACT for m in "zp" for i in range(1, EXP[e][2] + 1)]
    with ThreadPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else os.cpu_count()) as ex:
        R = dict(ex.map(job, J))
    print("accuracy and score in %, gaps and biases in points; AZ is the AlphaZero-style method")
    print(
        f'{"":22}{"accuracy":>14}{"own search":>14}{"pairs":>8}{"bias toward PPO":>24}{"own games: true, 100, 1,000 visits":>38}'
    )
    print(
        f'{"":22}{"PPO":>7}{"AZ":>7}{"PPO":>7}{"AZ":>7}{"right":>8}{"total":>8}{"shared":>8}{"missed":>8}{"":>8}{"(pairs right)":>30}'
    )
    for e in EXP:
        for g in ACT:
            n = EXP[e][2]
            v = lambda k: {m: 100 * np.array([R[g, e, m, i][k] for i in range(1, n + 1)]) for m in "zp"}
            d = lambda k: v(k)["z"].mean() - v(k)["p"].mean()
            t, s = v("true"), v("score")
            to = v("true_own")
            print(
                f'{NAME[g, e]:22}{t["p"].mean():7.1f}{t["z"].mean():7.1f}{s["p"].mean():7.1f}{s["z"].mean():7.1f}{pairs(t, s):5d}/{n * n}'
                f'{d("true") - d("score"):8.1f}{-d("shared"):8.1f}{d("missed"):8.1f}'
                f'{d("true_own"):12.1f}{d("own100"):7.1f} ({pairs(to, v("own100"))}/{n * n}){d("own1000"):7.1f} ({pairs(to, v("own1000"))}/{n * n})'
            )
    print("\nSect. 5.2: the same agents graded by the other agents (same-move rule, 100 visits; gaps are AZ minus PPO)")
    for e in EXP:
        for g in ACT:
            n = EXP[e][2]
            p, z = slice(0, n), slice(n, 2 * n)
            D = lambda k: [R[g, e, m, i][k] for m in "pz" for i in range(1, n + 1)]
            M, t = others(D("random"))
            s = np.nanmean(M, 1)
            sg = np.sign(t[z].mean() - t[p].mean())
            one = [
                (M[i, j] - M[k, j]) * sg > 0
                for i in range(n, 2 * n)
                for k in range(n)
                for j in range(2 * n)
                if j not in (i, k)
            ]
            low = ", ".join(
                f"{A} by {B} {np.nanmean(M[a][:, b], 1).mean() - t[a].mean():.1f}"
                for A, a in (("PPO", p), ("AZ", z))
                for B, b in (("PPO", p), ("AZ", z))
            )
            print(
                f"{NAME[g, e]:22}random positions: pairs right with all other agents as judges {((s[z][:, None] - s[p][None]) * sg > 0).sum()}/{n * n}, "
                f"with one judge at a time {100 * np.mean(one):.1f}%; score minus accuracy (agent by judge) {low}"
            )
            M, t = others(D("games"))
            seen = [welch(np.nanmean(M[z][:, b], 1), np.nanmean(M[p][:, b], 1)) for b in (p, z)]
            print(
                f'{"":22}positions from own games{" (with the win check)" if g == "c4" else ""}: true gap {t[z].mean() - t[p].mean():+.1f}, '
                f"seen by PPO judges {seen[0]}, by AZ judges {seen[1]}"
            )
