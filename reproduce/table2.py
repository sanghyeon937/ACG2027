"""Table 2 of the paper: correctly ordered pairs of agents trained by different methods in Experiment 3 (72 agents),
by rule and judge.

Reads followup3/exp3_scores.npz, which holds for every game and rule the score of each agent under each other agent as
judge (36 x 36), the agents' scores under their own search ("own") and their exact accuracy ("truth"). Agents 0-8:
PPO, long training; 9-17: PPO, short; 18-26: AlphaZero-style, long; 27-35: AlphaZero-style, short. Needs numpy.
usage: python reproduce/table2.py [resamples, default 1500; 0 for no intervals]
"""

import os, sys
import numpy as np

Z = np.load(os.path.dirname(os.path.abspath(__file__)) + "/../followup3/exp3_scores.npz")
G = dict(pH=np.arange(0, 9), pL=np.arange(9, 18), zH=np.arange(18, 27), zL=np.arange(27, 36))
GAMES = ("c4", "ot")
T = {g: Z[g + "|truth"] for g in GAMES}
ONE = {g: np.ones(36) for g in GAMES}  # ONE: every agent counts once
RULES = [
    ("Same move", "same 100", 100),
    ("Same move", "same 700", 700),
    ("Value tolerance", "tolerance 700", 700),
    ("Separate search", "separate", 700),
    ("Mean loss", "mean loss", 700),
    None,
    ("No preference", "no preference 100", 100),
    ("No preference", "no preference 700", 700),
    ("No preference + tolerance", "no preference + tolerance 700", 700),
] + [(f"Matched concentration {p}%", f"matched {p}% 100", 100) for p in (45, 60, 75, 90)]


def shares(score, wa, wj=None):
    """score[g]: agent x judge (or one column); share of pairs in the right order where AZ / PPO is truly better, and
    the mean of the two."""
    n = dict(z=0.0, p=0.0)
    d = dict(z=0.0, p=0.0)
    for g in GAMES:
        S = score[g] if score[g].ndim == 2 else score[g][:, None]
        w = np.ones(S.shape[1]) if wj is None else wj[g]
        for x in ("zH", "zL"):
            for y in ("pH", "pL"):
                up, lo = (G[x], G[y]) if T[g][G[x]].mean() > T[g][G[y]].mean() else (G[y], G[x])
                k = "z" if up[0] >= 18 else "p"
                a, b = S[up][:, None], S[lo][None]
                ok = ~np.isnan(a) & ~np.isnan(b)
                q = wa[g][up][:, None, None] * wa[g][lo][None, :, None] * w * ok
                n[k] += (q * np.where(ok, (a > b) + 0.5 * (a == b), 0)).sum()
                d[k] += q.sum()
    z, p = (100 * n[k] / d[k] for k in "zp")
    return z, p, (z + p) / 2


def columns(M, own, wa):
    """shares for own search, one other agent, the most accurate agent and all other agents as judges; M[g]: agent x
    judge, NaN on the diagonal; own[g]: own search"""
    best = {}
    panel = {}
    for g in GAMES:
        best[g] = np.eye(36)[max(np.flatnonzero(wa[g]), key=lambda a: T[g][a])]
        ok = ~np.isnan(M[g])
        panel[g] = (np.where(ok, M[g], 0) * wa[g]).sum(1) / (ok * wa[g]).sum(1)
    return shares(own, wa), shares(M, wa, wa), shares(M, wa, best), shares(panel, wa)


def stored(rule):
    """the stored scores of a rule: under the other agents as judges, and under own search"""
    return {g: Z[f"{g}|{rule}"] for g in GAMES}, {g: Z[f"{g}|{rule}|own"] for g in GAMES}


if __name__ == "__main__":
    B = int(sys.argv[1]) if len(sys.argv) > 1 else 1500
    rng = np.random.default_rng(11)
    W = []
    for _ in range(B):  # training runs drawn again within each group; they are judges and graded agents at once
        w = {g: np.zeros(36) for g in GAMES}
        for g in GAMES:
            for q in G.values():
                np.add.at(w[g], rng.choice(q, 9), 1)
        W.append(w)
    print(
        "pairs in the right order, %: AZ truly better (486) / PPO truly better (162) / mean of the two [95% interval of the mean]"
    )
    print(
        f'{"rule":28}{"visits":>7} | {"own search":28}| {"one other agent":28}| {"most accurate agent":28}| all other agents'
    )
    for r in RULES:
        if r is None:
            print("further rules named in the text")
            continue
        M, own = stored(r[1])
        c = columns(M, own, ONE)
        iv = np.array([[x[2] for x in columns(M, own, w)] for w in W]) if B else None
        t = [
            f"{x[0]:5.1f} {x[1]:5.1f} {x[2]:5.1f}"
            + (" [%.0f, %.0f]" % tuple(np.percentile(iv[:, i], [2.5, 97.5])) if B else "")
            for i, x in enumerate(c)
        ]
        print(f"{r[0]:28}{r[2]:7} | " + "| ".join(f"{x:28}" for x in t))
