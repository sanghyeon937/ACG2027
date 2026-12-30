"""Networks that search, numbers without a criterion.

Endgames: why does mean loss by Maia judges fail when the networks search? Compares, for every pair of a Leela and a Maia
network, what a judge deducts from the two moves: where only the Leela network is right, and where both are right.
Full board: the last two columns of Table 2, and the gap of the same networks without search. The grades, intervals and
draws are those of chess_searching_networks.py. Reads data/chess/, data/full_board/ and data/searching_networks/.

  python code/chess_searching_checks.py
"""

from itertools import combinations

import numpy as np

import chess_searching_networks as S
from chess_data import FOUR_MAIA, LEELA, MAIA, NETWORKS, load_table
from chess_full_board import TWO_LEELA
from chess_results import IS_LEELA, Set, minus_loss, read, unpack, win_probability

# ---------------------------------------------------------------- endgames


class Searching(Set):
    """each network plays the most visited move of its search with 100 visits"""

    def __init__(self, name):
        super().__init__(name)
        tables = load_table(f"visits100_{name}", self.positions)
        self.chosen = [[int(np.argmax(v)) for v in tables[x]] for x in NETWORKS]
        self.accuracy = self.score([r == r.max() for r in self.results])


def deducted(E, tables):
    """points of expected score that the judges take from Maia's move and not from Leela's; no network judges itself"""
    right, out = E.accuracy.astype(bool), {"only Leela right": [0, 0], "both right": [0, 0]}
    for judge, losses in tables.items():
        x = E.score(losses)
        for l in np.flatnonzero(IS_LEELA):
            for m in np.flatnonzero(~IS_LEELA):
                if judge not in (NETWORKS[l], NETWORKS[m]):
                    for kind, use in (("only Leela right", right[l] & ~right[m]), ("both right", right[l] & right[m])):
                        out[kind][0] += (x[l] - x[m])[use].sum()
                        out[kind][1] += use.sum()
    return ", ".join(f"{kind} {total / number:+5.1f}" for kind, (total, number) in out.items())


def endgames():
    print("Endgames: points of expected score deducted from the move of the Maia network and not from that of the Leela network")
    for name in "AB":
        for kind, E in (("without search", Set(name)), ("with 100 visits", Searching(name))):
            stored = load_table(f"separate25_{name}", E.positions)
            for who, judges in (("Maia judges", FOUR_MAIA), ("Leela judges", LEELA)):
                if all(j in stored for j in judges):  # value from -1 to 1, expected score from 0 to 100
                    print(f"  set {name}, agents {kind}, {who:12} {deducted(E, {j: [50 * minus_loss(v) for v in stored[j]] for j in judges})}")
            if name == "A":
                chances = [{m: win_probability(x) for m, x in unpack(r["values"]).items()} for r in read("stockfish_A")]
                losses = [100 * minus_loss(np.array([c[m] for m in p.results])) for c, p in zip(chances, E.positions)]
                print(f"  set {name}, agents {kind}, {'Stockfish':12} {deducted(E, {'Stockfish': losses})}")


# ---------------------------------------------------------------- full board


def full_board():
    agents, moves, plain = S.AGENTS, S.read(S.FOLDER, "moves"), S.read(S.SOURCE, "moves")
    legal = [[m.uci() for m in b.legal_moves] for b in S.positions()]
    maia, leela, reference = np.isin(agents, MAIA), np.isin(agents, LEELA), ~np.isin(agents, S.JUDGES)
    games, n = S.read(S.FOLDER, "tournament")["games"], len(legal)
    white, black = np.array([[agents.index(w), agents.index(b)] for w, b, *_ in games]).T
    opening, result = np.array([[o, (r + 1) / 2] for *_, o, r, _ in games]).T
    opening, openings = opening.astype(int), int(opening.max()) + 1

    def same_move(judge, source="grade", played=moves):
        visits = S.table(S.SOURCE, f"{source}_{judge}", "visits", legal)
        return 100 * np.array([[(v[x.index(u)] == v.max()) / (v == v.max()).sum() for v, x, u in zip(visits, legal, played[a])] for a in agents])

    def value(judge, each=25):
        """expected score of the move; that of the best move cancels in a comparison"""
        values = [v.copy() for v in S.table(S.SOURCE, f"grade_{judge}", "values", legal)] if each == 25 else [np.full(len(x), np.nan) for x in legal]
        with np.load(S.FOLDER / f"values{each}_{judge}.npz") as z:
            for i, v in zip(z["positions"], np.split(z["values"], np.cumsum([len(legal[i]) for i in z["positions"]])[:-1])):
                values[i] = np.where(np.isnan(values[i]), v, values[i])
        return 50 * (1 + np.array([[v[x.index(u)] for v, x, u in zip(values, legal, moves[a])] for a in agents], float))

    def panel(judges, score):
        """mean over judges, all brought to one level by the networks that never judge; no network judges itself"""
        out = []
        for judge in judges:
            x = score(judge)
            x = x - x[reference].mean(0)
            x[agents.index(judge)] = np.nan
            out.append(x)
        return np.nanmean(out, 0)

    def stockfish(rule):
        rows = [[best, {**v, **extra}] for (best, v), extra in zip(S.read(S.SOURCE, "stockfish"), S.read(S.FOLDER, "stockfish"))]
        return 100 * np.array([[(u == best) if rule == "same move" else v[u] for u, (best, v) in zip(moves[a], rows)] for a in agents], float)

    def points(times):
        w = times[opening]
        won = np.bincount(white, w * result, len(agents)) + np.bincount(black, w * (1 - result), len(agents))
        return won / (np.bincount(white, w, len(agents)) + np.bincount(black, w, len(agents)))

    rng = np.random.default_rng(0)
    again = np.vstack([np.ones(n), [np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(4000)]])
    times = np.vstack([np.ones(openings), [np.bincount(rng.integers(0, openings, openings), minlength=openings) for _ in range(4000)]])
    strength = np.array([points(x) for x in times])
    i, k = np.array(list(combinations(range(len(agents)), 2))).T

    def show(x, digits, sign=""):
        low, high = np.percentile(x[1:], [2.5, 97.5])
        return f"{x[0]:{sign}.{digits}f} [{low:{sign}.{digits}f}, {high:{sign}.{digits}f}]"

    def line(name, x, pairs=True):
        graded = ~np.isnan(x[:, 0])  # a single judge does not grade itself
        use = graded[i] & graded[k]
        m, d = again @ np.nan_to_num(x).T / again.sum(1, keepdims=True), (strength[:, i] - strength[:, k])[:, use]
        right = 100 * ((m[:, i[use]] - m[:, k[use]]) * d > 1e-9).sum(1) / (d != 0).sum(1)
        gap = m[:, leela & graded].mean(1) - m[:, maia & graded].mean(1)
        print(f"  {name:38} {show(right, 0) if pairs else '':14} {show(gap, 1, '+')}")

    mixed = ["maia-1300", "maia-1500", *TWO_LEELA]
    print("Full board, 12 networks with 100 visits per move: % of the 66 pairs in the right order; Leela minus Maia in points")
    line("Maia, same move", panel(FOUR_MAIA, same_move))
    line("Maia, mean loss", panel(FOUR_MAIA, value))
    line("Maia (400), same move", panel(FOUR_MAIA, lambda j: same_move(j, "visits400")))
    done = [j for j in FOUR_MAIA if (S.FOLDER / f"values400_{j}.npz").exists()]
    if done == FOUR_MAIA:
        line("Maia (400), mean loss", panel(FOUR_MAIA, lambda j: value(j, 400)))
    line("Leela, same move", panel(TWO_LEELA, same_move))
    line("Leela, mean loss", panel(TWO_LEELA, value))
    line("Mixed, same move", panel(mixed, same_move))
    line("Mixed, mean loss", panel(mixed, value))
    line("Stockfish, same move", stockfish("same move"))
    line("Stockfish, mean loss", stockfish("mean loss"))
    line("Maia, same move, agents without search", panel(FOUR_MAIA, lambda j: same_move(j, played=plain)), pairs=False)
    print("One Maia network as the only judge, mean loss: % of the 55 pairs of the other networks")
    for judge in FOUR_MAIA:
        line(f"{judge}, 25 visits per move", panel([judge], value))
        if judge in done:
            line(f"{judge}, 400 visits per move", panel([judge], lambda j: value(j, 400)))


if __name__ == "__main__":
    endgames()
    full_board()
