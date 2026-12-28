"""Do separate searches order the agents differently with other value tolerances than 0.1? (Sect. 6, post hoc)

Every legal move is searched on its own with 100 visits. An agent's move is right if its value is at most the
tolerance below the best one.
All 128 agents of Experiments 1 to 3 are graded by their own search and by the other agents of the
same experiment and game.
Compiles the search program and runs every network again. Needs gcc and numpy, no GPU.
usage: python checks/tolerance.py [number of processes] [number of positions, default all 12,000]
"""

import os, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../reproduce/")
import table1, table2

TOLERANCES = (0.02, 0.05, 0.1, 0.2, 0.3)


def search_all(game, hidden, name, positions):
    """An agent's own move, and the value of every move after a search of its own (-9 if not legal), position by
    position."""
    net = table1.ready(game, hidden, name)
    move = table1.search(game, hidden, net, positions, [1], False)[0]
    out = tempfile.mktemp(dir=table1.TMP)
    program = [table1.TMP + f"{game}{hidden}", "force", net, positions, out, "100"]
    subprocess.run(program, check=True, env=dict(os.environ, WINCHK="0"))
    value = np.fromfile(out, "<f4").reshape(len(move), -1)
    os.remove(out)
    return move, value


def score(agents):
    """For every tolerance the share of positions in which a judge (column) accepts the move of an agent (row)."""
    ix = np.arange(len(agents[0][0]))
    S = {t: np.zeros((len(agents), len(agents))) for t in TOLERANCES}
    for j, (_, value) in enumerate(agents):
        best = value.max(1)
        for a, (move, _) in enumerate(agents):
            for t in TOLERANCES:
                S[t][a, j] = (value[ix, move] >= best - np.float32(t)).mean()
    return S


def split(S):
    """The scores from the other agents (NaN on the diagonal) and those from own search."""
    return np.where(np.eye(len(S), dtype=bool), np.nan, S), np.diag(S)


if __name__ == "__main__":
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else os.cpu_count()
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 12000
    os.makedirs(table1.TMP + "exp3", exist_ok=True)
    sets = {}
    for g in table1.ACT:
        for hidden in (128, 256):
            table1.build(g, hidden)
        sets[g] = table1.TMP + g + ".set"
        np.fromfile(table1.POS + g + "_T.set", np.uint8)[: 72 * n].tofile(sets[g])
    with ThreadPoolExecutor(workers) as ex:
        print(
            "Experiments 1 and 2: accuracy or score of the AlphaZero-style minus the PPO agents (points); pairs in the right order"
        )
        for e, (mark, hidden, k) in table1.EXP.items():
            for g in table1.ACT:
                names = [f"{g}{mark}_{m}_{i}" for m in "pz" for i in range(1, k + 1)]
                agents = list(ex.map(lambda name: search_all(g, hidden, name, sets[g]), names))
                P = table1.rset(sets[g], g)
                true = 100 * np.array([(P["v"][np.arange(len(m)), m] == P["best"]).mean() for m, _ in agents])
                group = lambda x: dict(p=x[:k], z=x[k:])
                print(f"{table1.NAME[g, e]}: true {table1.welch(true[k:], true[:k])}")
                for t, S in score(agents).items():
                    M, own = split(100 * S)
                    text = []
                    for judge, x in (("own search", own), ("all other agents", np.nanmean(M, 1))):
                        right = table1.pairs(group(true), group(x))
                        text.append(f"{judge} {table1.welch(x[k:], x[:k])}, {right}/{k * k}")
                    print(f"  tolerance {t:<4}  " + "; ".join(text))
        S = {}
        for g in table1.ACT:
            names = [f"exp3/{g}_{group}_{i}" for group in table2.G for i in range(1, 10)]
            S[g] = score(list(ex.map(lambda name: search_all(g, 128, name, sets[g]), names)))
    print(
        "Experiment 3: pairs in the right order as in Table 2, %: AZ truly better / PPO truly better / mean of the two"
    )
    print(f'{"":16}| {"own search":20}| {"one other agent":20}| {"most accurate agent":20}| all other agents')
    for t in TOLERANCES:
        M, own = zip(*(split(S[g][t]) for g in table2.GAMES))
        c = table2.columns(dict(zip(table2.GAMES, M)), dict(zip(table2.GAMES, own)), table2.ONE)
        print(f"  tolerance {t:<4}| " + "| ".join(f"{x[0]:5.1f} {x[1]:5.1f} {x[2]:5.1f}   " for x in c).rstrip())
