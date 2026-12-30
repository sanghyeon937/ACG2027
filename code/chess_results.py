"""The endgame numbers of Sect. 5 (Table 1 comes from perfect_judges.py) and checks that the paper leaves out.

Computes them from the stored positions, moves, searches, Stockfish values and games in data/chess/ (about a minute)
and writes the gaps by judge and rule to results/chess.csv. Needs no networks and no Stockfish.

  python code/chess_results.py

A gap is the mean of the four Leela networks minus that of the nine Maia networks, in points, with its 95% interval over
positions. Pairs are the correctly ordered pairs of one Leela and one Maia network.
"""

import csv
from itertools import combinations
import numpy as np
from scipy import stats
from chess_data import *

IS_LEELA = np.array([x in LEELA for x in NETWORKS])
TOLERANCES = (0.02, 0.05, 0.1, 0.2, 0.3)
RESAMPLES = 100_000


class Set:
    """A set of positions and the moves of the 13 networks. Scores are arrays network x position."""

    def __init__(self, name, moves=None):
        self.name, self.positions = name, load_positions(name)
        moves = load_moves(moves or name)
        number = [{m: k for k, m in enumerate(p.results)} for p in self.positions]
        self.chosen = [[n[m] for n, m in zip(number, moves[x])] for x in NETWORKS]
        self.results = [np.array(list(p.results.values())) for p in self.positions]
        self.pieces = np.array([p.pieces for p in self.positions])
        self.right = np.array([(r == r.max()).sum() for r in self.results])  # number of right moves
        self.drawn = np.array([r.max() == 0 for r in self.results])  # is the best result a draw?
        self.won = np.array([r.max() == 1 for r in self.results])
        self.all = np.ones(len(self.results), bool)
        self.accuracy = self.score([r == r.max() for r in self.results])

    def score(self, table):
        """table: for every position the scores of its moves; returns those of the moves that the networks chose"""
        return np.array([[t[k] for t, k in zip(table, row)] for row in self.chosen], float)

    def judged(self, name, rule, judges=FOUR_MAIA):
        """mean score from these judges; no network judges itself"""
        tables, scores = load_table(name, self.positions), []
        for judge in judges:
            scores.append(self.score([rule(t) for t in tables[judge]]))
            scores[-1][NETWORKS.index(judge)] = np.nan
        return np.nanmean(scores, 0) if len(judges) > 1 else scores[0]

    def own_search(self, name):
        tables = load_table(name, self.positions)
        return np.array([self.score([same_move(t) for t in tables[x]])[k] for k, x in enumerate(NETWORKS)])


# ---------------------------------------------------------------- rules


def same_move(visits):
    """the most visited move is right; ties share the credit"""
    return (visits == visits.max()) / (visits == visits.max()).sum()


def within(tolerance):
    """right if the value is at most this much below the best one"""
    return lambda value: value >= value.max() - np.float32(tolerance)


def minus_loss(value):
    return value - value.max()


def win_probability(text):
    """from a value of Stockfish: centipawns, or # and the number of moves to mate"""
    if text.startswith("#"):
        return float(int(text[1:]) > 0)
    return 1 / (1 + np.exp(-0.00368208 * int(text)))


def stockfish(S):
    """Scores with Stockfish as the judge: agreement with its best move ("best"); after a separate search of every move,
    agreement with the best one as in ChessBench ("ChessBench"; ties share the credit), right within 10 points of win
    probability ("tolerance") and minus the loss in win probability ("loss"). And how often its best move is right."""
    best, loss, right = [], [], []
    for r, p in zip(read(f"stockfish_{S.name}"), S.positions):
        chance = {m: win_probability(x) for m, x in unpack(r["values"]).items()}
        loss.append(minus_loss(np.array([chance[m] for m in p.results])))
        best.append([m == r["best move"] for m in p.results])
        right.append(p.results[r["best move"]] == p.best)
    tables = {"best": best, "ChessBench": [same_move(x) for x in loss], "tolerance": [x >= -0.1 for x in loss]}
    return {rule: S.score(t) for rule, t in tables.items()} | {"loss": S.score(loss), "right": np.mean(right)}


def separate(S, judges):
    """scores by separate searches with 25 visits: right within 0.1 of the best value, and minus the loss in value"""
    name = f"separate25_{S.name}"
    return S.judged(name, within(0.1), judges), S.judged(name, minus_loss, judges)


def shared_tolerance(S, name):
    """four Maia judges: right if visited and at most 0.1 below the value of the most visited move"""
    visits, values = (load_table(f"{x}{name}", S.positions) for x in ("visits", "values"))
    scores = []
    for judge in FOUR_MAIA:
        tables = zip(visits[judge], values[judge])
        scores.append(S.score([(n > 0) & (q[n.argmax()] - q <= np.float32(0.1)) for n, q in tables]))
        scores[-1][NETWORKS.index(judge)] = np.nan
    return np.nanmean(scores, 0)


# ---------------------------------------------------------------- comparisons


def interval(values):
    """mean over positions in points, with its 95% interval"""
    d, n, rng = np.float32(100 * values), len(values), np.random.default_rng(0)
    means = [d[rng.integers(0, n, (1000, n), np.int32)].mean(1) for _ in range(RESAMPLES // 1000)]
    return d.mean(), *np.percentile(means, [2.5, 97.5])


def interval_over(kinds, values):
    """the same mean, with an interval that draws whole combinations of pieces again instead of positions"""
    d, (names, kind), rng = 100 * values, np.unique(kinds, return_inverse=True), np.random.default_rng(0)
    total, count = np.bincount(kind, d), np.bincount(kind)
    drawn = rng.integers(0, len(names), (RESAMPLES, len(names)))
    return d.mean(), *np.percentile(total[drawn].sum(1) / count[drawn].sum(1), [2.5, 97.5])


def lead(score, use):
    """Leela minus Maia in every position of use"""
    return np.nanmean(score[IS_LEELA][:, use], 0) - np.nanmean(score[~IS_LEELA][:, use], 0)


def text(interval):
    return "{:+.1f} [{:+.1f}, {:+.1f}]".format(*interval)


def gap(score, use):
    return text(interval(lead(score, use)))


def pairs(score, S, use, every=False):
    """correctly ordered pairs of all pairs with different accuracy; every: all pairs of the 13 networks"""
    s, t = score[:, use].mean(1), S.accuracy[:, use].mean(1)
    which = [(a, b) for a, b in combinations(range(13), 2) if (every or IS_LEELA[a] != IS_LEELA[b]) and t[a] != t[b]]
    return sum((s[a] - s[b]) * (t[a] - t[b]) > 1e-12 for a, b in which), len(which)


def of(pair):
    return f"{pair[0]}/{pair[1]}"


def percent(pair):
    return f"{100 * pair[0] / pair[1]:.0f}% ({of(pair)})"


# ---------------------------------------------------------------- the sections of the paper


def positions():
    print("Sect. 4: positions with four pieces")
    print(f"  {'set':32}{'positions':11}{'combinations of pieces':24}{'won':8}{'drawn':7}several right moves")
    kinds = {"A": "main tests", "B": "new positions", "C": "more for Stockfish", "D": "earlier, few right moves"}
    for S in (A, B, C, D):
        combinations = len({p.pieces for p in S.positions})
        print(f"  {S.name + ', ' + kinds[S.name]:32}{len(S.all):<11,}{combinations:<24}", end="")
        print(f"{S.won.sum():<8,}{S.drawn.sum():<7}{100 * (S.right > 1).mean():.0f}%")
    moves = np.array([len(r) for r in A.results])
    print(f"  separate searches need {25 * moves.mean():.0f} visits per position (set A)")
    print(f"  a random move is right in {100 * (A.right / moves).mean():.0f}%")


def table2():
    print("\nSect. 5: gap by the number of right moves")
    print(f"  {'right moves':13}{'positions':11}{'true gap':21}seen by nine Maia judges")
    for name, low, high in (("1", 1, 1), ("2-3", 2, 3), ("4-8", 4, 8), ("9 or more", 9, 99)):
        use = (A.right >= low) & (A.right <= high)
        print(f"  {name:13}{use.sum():<11,}{gap(A.accuracy, use):21}{gap(maia, use)}")


def figure3():
    """prints the gap by judge and rule and writes it to results/chess.csv"""
    rows = {"exact": A.accuracy, "nine Maia, same move, 100": maia}
    rows |= {f"four Maia, same move, {n}": x for n, x in four.items()}
    rows |= {"four Leela, same move, 100": leela, "own search, 100": A.own_search("visits100_A")}
    rows |= {"Stockfish, best move": engine["A"]["best"], "Stockfish, ChessBench rule": engine["A"]["ChessBench"]}
    for name, judges in (("four Maia", FOUR_MAIA), ("four Leela", LEELA)):
        rows |= dict(zip((f"{name}, tolerance", f"{name}, mean loss"), separate(A, judges)))
    rows |= {"Stockfish, tolerance": engine["A"]["tolerance"], "Stockfish, mean loss": engine["A"]["loss"]}
    print("\nSect. 5: gap and pairs in set A by judge and rule (mean loss: times 100, on the judge's scale)")
    print(f"  {'judge, rule, visits':28}{'drawn':30}{'won':30}all")
    lines = []
    for name, score in rows.items():
        print(f"  {name:28}", end="")
        for part, use in (("drawn", A.drawn), ("won", A.won), ("all", A.all)):
            if not np.isnan(score[:, use]).any():  # 10,000 visits: drawn positions only
                g, p = interval(lead(score, use)), pairs(score, A, use)
                lines.append([part, name, *(f"{x:.3f}" for x in g), *p])
                print(f"{text(g)}  {of(p)}".ljust(30), end="")
        print()
    with open(HERE / "results" / "chess.csv", "w", newline="") as h:
        w = csv.writer(h, lineterminator="\n")
        w.writerow(["positions", "judge", "gap", "low", "high", "pairs right", "pairs"])
        w.writerows(lines)
    leela_first = np.repeat(IS_LEELA[:, None], len(A.all), 1).astype(float)
    print(f"  always Leela first: drawn {of(pairs(leela_first, A, A.drawn))}, won {of(pairs(leela_first, A, A.won))}")


def judges():
    print("\nSect. 5: accuracy of the networks and of the judges, more positions")
    x = 100 * A.accuracy.mean(1)
    print(f"  the 13 networks choose a right move in {x.min():.1f} to {x.max():.1f}% of the positions of set A")
    tables = load_table("visits100_A", A.positions)
    correct = np.array([[same_move(n)[r == r.max()].sum() for n, r in zip(tables[x], A.results)] for x in MAIA])
    x, y = 100 * correct.mean(1), 100 * correct[:, A.drawn].mean(1)
    print(f"  a Maia judge with 100 visits in {x.min():.1f} to {x.max():.1f}%, ", end="")
    print(f"in {y.min():.1f} to {y.max():.1f}% of the drawn ones")
    single = [100 * lead(A.judged("visits100_A", same_move, [x]), A.all).mean() for x in MAIA]
    print(f"  each Maia judge alone sees a gap between {min(single):+.1f} and {max(single):+.1f}; ", end="")
    print(f"both families, half each: {gap((maia + leela) / 2, A.all)}")
    one, several = gap(new_four, B.right == 1), gap(new_four, B.right > 1)
    print(f"  set B, four Maia judges: one right move {one}, several {several}")
    print(f"  set B, drawn positions, four Maia judges: {gap(new_four, B.drawn)}, true {gap(B.accuracy, B.drawn)}")
    print(f"  set D, nine Maia judges: pairs {of(pairs(D.judged('visits100_D', same_move, MAIA), D, D.all))}")
    for S in (A, C):
        few = S.drawn & (S.right < 9)
        one, separate_best = engine[S.name]["best"], engine[S.name]["ChessBench"]
        print(f"  set {S.name}: Stockfish's best move right in {100 * engine[S.name]['right']:.1f}%; ", end="")
        print(f"drawn positions with fewer than nine right moves: pairs {of(pairs(one, S, few))}")
        print(f"    best move by separate searches (ChessBench): drawn positions {gap(separate_best, S.drawn)}", end="")
        print(f", pairs {of(pairs(separate_best, S, S.drawn))}")
        share = [percent(pairs(x, S, S.all, every=True)) for x in (separate_best, one)]
        print(f"    all pairs of the 13 networks: {share[0]}, with the best move of one search {share[1]}")


def own_search():
    print("\nNot in the paper: own search of the 13 networks, 100 visits (bias: seen minus true gap)")
    print(f"  {'set, positions':17}{'seen':21}{'true':20}{'pairs':8}{'bias':22}bias with nine or more right moves")
    for S in (A, B):
        own = S.own_search(f"visits100_{S.name}")
        for part, use in (("drawn", S.drawn), ("won", S.won)):
            many = gap(own - S.accuracy, use & (S.right > 8))
            print(f"  {S.name + ', ' + part:17}{gap(own, use):21}{gap(S.accuracy, use):20}", end="")
            print(f"{of(pairs(own, S, use)):8}{gap(own - S.accuracy, use):22}{many}")


def remedies():
    print("\nSect. 5: separate searches and mean loss")
    print(f"  {'':25}{'won positions, pairs':27}all positions, all pairs of the 13 networks")
    print(f"  {'judge, set':25}{'tolerance':12}{'mean loss':15}{'same move':16}{'tolerance':16}mean loss")
    tests = [("four Maia, A", A, four[100], *separate(A, FOUR_MAIA))]
    tests += [("four Maia, B", B, new_four, *separate(B, FOUR_MAIA)), ("four Leela, A", A, leela, *separate(A, LEELA))]
    tests += [(f"Stockfish, {S.name}", S, *map(engine[S.name].get, ("best", "tolerance", "loss"))) for S in (A, C)]
    for name, S, same, tolerance, loss in tests:
        print(f"  {name:25}{of(pairs(tolerance, S, S.won)):12}{of(pairs(loss, S, S.won)):15}", end="")
        print("".join(percent(pairs(x, S, S.all, every=True)).ljust(16) for x in (same, tolerance, loss)).rstrip())
    print(f"  four Maia judges, A, same move, 500 visits: all pairs {percent(pairs(four[500], A, A.all, every=True))}")
    print("  won positions, four Maia judges: right moves that lose more than 0.1; mean loss of right and wrong moves")
    for name, S, _, tolerance, loss in tests[:2]:
        right, wrong = S.won & (S.accuracy == 1), S.won & (S.accuracy == 0)
        print(f"    set {S.name}: {100 * (1 - np.nanmean(tolerance[right])):.0f}%, ", end="")
        print(f"{-np.nanmean(loss[right]):.2f} and {-np.nanmean(loss[wrong]):.2f}")
    print(f"  set B, four Maia judges, tolerance: gap {gap(tests[1][3], B.all)}, true {gap(B.accuracy, B.all)}")
    equal = A.judged("visits100_A_equal", same_move, MAIA)
    print(f"  equal probabilities, set A: nine Maia judges, same move, 100 visits: gap {gap(equal, A.all)}")
    print(f"  four Maia judges, tolerance, 500 visits: gap {gap(shared_tolerance(A, '500_A_equal'), A.all)}")


def strength():
    print("\nSect. 5 (other yardsticks): games from 120 won positions against Stockfish")
    wins = {kind: np.zeros(13) for kind in ("policy", "value")}
    for r in read("games"):
        wins[r["play"]][NETWORKS.index(r["network"])] += r["result"] == "win"
    policy, value = wins["policy"], wins["value"]
    print(f"  mean number of wins: Leela {policy[IS_LEELA].mean():.1f}, Maia {policy[~IS_LEELA].mean():.1f}")
    V = Set("C", moves="C_value")  # the move with the best value one move ahead, instead of the most probable one
    by_value = stockfish(V)
    up = lambda new, old: (new.mean(1) > old.mean(1)).sum()
    print(f"  play by value: accuracy rises in {up(V.accuracy, C.accuracy)} of 13 networks, ", end="")
    print(f"mean loss falls in {up(by_value['loss'], engine['C']['loss'])}, wins fall in {(value < policy).sum()}")
    change = interval((by_value["tolerance"] - engine["C"]["tolerance"]).mean(0))
    print(f"  change of the score with Stockfish's tolerance {text(change)}")
    print("  rank correlation of the wins over the 13 networks, set A:")
    for name, score, use in (
        ("accuracy in drawn positions", A.accuracy, A.drawn),
        ("accuracy in won positions", A.accuracy, A.won),
        ("agreement with Stockfish's best move in won positions", engine["A"]["best"], A.won),
        ("Stockfish's mean loss in won positions", engine["A"]["loss"], A.won),
    ):
        print(f"  {name:55}{stats.spearmanr(score[:, use].mean(1), policy).statistic:.2f}")


def combinations_of_pieces():
    print("\nSect. 5: combinations of pieces, same-move rule, 100 visits")
    seen = lead(four[100], A.all)
    kinds = [k for k in sorted(set(A.pieces[A.drawn])) if (A.drawn & (A.pieces == k)).sum() > 10]
    six = sorted(kinds, key=lambda k: seen[A.drawn & (A.pieces == k)].mean())[:6]
    rest = A.drawn & ~np.isin(A.pieces, six)
    print(f"  set A, drawn: largest deficits in six of {len(set(A.pieces[A.drawn]))} combinations: {', '.join(six)}")
    print(f"  in the other drawn positions four Maia judges see {gap(four[100], rest)}, true {gap(A.accuracy, rest)}")
    print("  intervals that draw combinations instead of positions again, drawn positions:")
    for name, S, score in (("set A, nine Maia judges", A, maia), ("set B, four Maia judges", B, new_four)):
        seen, true = (interval_over(S.pieces[S.drawn], lead(x, S.drawn)) for x in (score, S.accuracy))
        print(f"    {name}: seen {text(seen)}, true {text(true)}")


def limits():
    print("\nNot in the paper: Maia judges with 100 visits in the drawn positions of set A")
    print(f"  policy temperature 1.359: {gap(A.judged('visits100_A_temperature1.359', same_move), A.drawn)}")
    top = 100 * np.array([float(x) for x in read("top_probability_A")[0].values()])
    print(f"  mean top probability on set A: Maia {top[~IS_LEELA].mean():.0f}%, Leela {top[IS_LEELA].mean():.0f}%")
    for judge, moves in load_moves("A_empty").items():
        usual, empty = (gap(A.judged(f"visits100_A{x}", same_move, [judge]), A.drawn) for x in ("", "_empty"))
        print(f"  {judge} with empty inputs for earlier positions: {empty} instead of {usual}")
        right = 100 * np.mean([p.results[m] == 0 for m, p in zip(moves, A.positions) if p.best == 0])
        own = 100 * A.accuracy[NETWORKS.index(judge), A.drawn].mean()
        print(f"    its own moves are right in {right:.0f}% instead of {own:.0f}%")
    print("  separate searches with other tolerances, all positions of sets A and B: gap and pairs")
    for t in TOLERANCES:
        scores = [(S, S.judged(f"separate25_{S.name}", within(t))) for S in (A, B)]
        print(f"  {t:<6}" + "; ".join(f"{gap(x, S.all)}, {of(pairs(x, S, S.all))}" for S, x in scores))


if __name__ == "__main__":
    A, B, C, D = (Set(name) for name in "ABCD")
    engine = {S.name: stockfish(S) for S in (A, C)}
    maia, leela = (A.judged("visits100_A", same_move, judges) for judges in (MAIA, LEELA))
    four = {n: A.judged(f"visits{n}_A", same_move) for n in (100, 500, 1000, 10000)}
    four[10000][:, ~A.drawn] = np.nan  # not searched
    new_four = B.judged("visits100_B", same_move)
    positions()
    table2()
    figure3()
    judges()
    combinations_of_pieces()
    own_search()
    remedies()
    strength()
    limits()
