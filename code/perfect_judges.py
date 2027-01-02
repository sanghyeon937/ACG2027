"""Judges that are never wrong, the main endgame table (Table 1) and three yardsticks for the 13 chess networks.

Reads stored data only (and the endgame tables for the third yardstick).

A perfect judge plays the right move that a network's stored search visits most. So it never errs, but keeps the taste of
that network. The judge without taste plays any right move with equal chance.
Pairs are all pairs of the 13 networks whose accuracies differ. Gap: Leela minus Maia, in points, with its 95% interval.
The yardsticks: a move keeps the result of the position; it is a right move with the shortest distance to a capture, pawn
move or mate (Syzygy DTZ); the number of wins against Stockfish from 120 won positions.

  python code/perfect_judges.py               (about two minutes; fetches the endgame tables once for the yardsticks)
  python code/perfect_judges.py --table-only  (about 5 seconds; needs no download and no python-chess)
"""

import sys, warnings
from itertools import combinations

import numpy as np
from scipy import stats

import chess_results as R
from chess_data import FOUR_MAIA, LEELA, NETWORKS, load_table
from chess_download import FOLDER, RAW, get, tables

warnings.filterwarnings("ignore", message="Mean of empty slice")


def perfect(S, judges):
    """agreement with the most visited of the right moves; ties share the credit, no network judges itself"""
    stored, out = load_table(f"visits100_{S.name}", S.positions), []
    for judge in judges:
        credit = []
        for n, r in zip(stored[judge], S.results):
            n = np.where(r == r.max(), n, -1)
            credit.append((n == n.max()) / (n == n.max()).sum())
        out.append(S.score(credit))
        out[-1][NETWORKS.index(judge)] = np.nan
    return np.nanmean(out, 0)


def without_taste(S):
    return S.score([(r == r.max()) / (r == r.max()).sum() for r in S.results])


def share(score, truth):
    """correctly ordered pairs of all pairs that the yardstick tells apart"""
    pairs = [(i, k) for i, k in combinations(range(13), 2) if truth[i] != truth[k]]
    return sum((score[i] - score[k]) * (truth[i] - truth[k]) > 1e-12 for i, k in pairs), len(pairs)


def text(score, truth):
    right, n = share(score, truth)
    return f"{100 * right / n:3.0f}% ({right}/{n}) {stats.spearmanr(score, truth).statistic:+.2f}"


def fastest(S, dtz):
    """right moves with the shortest distance; where the best result is no win, all right moves"""
    import chess

    credit = []
    for p, r in zip(S.positions, S.results):
        board, far = chess.Board(p.fen), np.full(len(r), np.inf)
        for k, (u, x) in enumerate(p.results.items()):
            if x == 1:
                move = chess.Move.from_uci(u)
                zeroing = board.is_zeroing(move)
                board.push(move)
                far[k] = 0 if board.is_checkmate() else 1 if zeroing else 1 + abs(dtz.probe_dtz(board))
                board.pop()
        credit.append((far == far.min()) if r.max() == 1 else (r == r.max()))
    return S.score(credit)


def reversible(S):
    """pairs that some perfect judge puts in the wrong order: both right with different moves more often than their gap"""
    chosen, right, t = np.array(S.chosen), S.accuracy.astype(bool), S.accuracy.mean(1)
    pairs = [(i, k) for i, k in combinations(range(13), 2) if t[i] != t[k]]
    differ = np.array([np.mean(right[i] & right[k] & (chosen[i] != chosen[k])) for i, k in pairs])
    gap = np.array([abs(t[i] - t[k]) for i, k in pairs])
    return f"{(differ > gap).sum()}/{len(pairs)} (both right with different moves in {100 * differ.mean():.0f}% on average, at least {(differ / gap).min():.0f} times the gap)"


def table1():
    """same move, the judges made perfect, and mean loss: pairs in the drawn and in all positions, and the gap in the drawn"""
    print("Table 1: correctly ordered pairs of the 13 networks; gap in the drawn positions")
    print(f"  {'set, judges, rule':56}{'drawn':16}{'all':16}gap in the drawn positions")
    for S in (R.Set("A"), R.Set("B"), R.Set("C")):
        if S.name == "C":
            rows = {}
        else:
            stored = f"visits100_{S.name}"
            tolerance, loss = R.separate(S, FOUR_MAIA)
            rows = {
                "accuracy": S.accuracy,
                "four Maia, same move": S.judged(stored, R.same_move),
                "four Maia, made perfect": perfect(S, FOUR_MAIA),
                "four Leela, same move": S.judged(stored, R.same_move, LEELA),
                "four Leela, made perfect": perfect(S, LEELA),
                "any right move": without_taste(S),
                "four Maia, tolerance": tolerance,
                "four Maia, mean loss": loss,
            }
            if S.name == "A":
                rows["four Leela, mean loss"] = R.separate(S, LEELA)[1]
            else:  # only the moves that the networks play were searched; the best value cancels in a ranking
                rows["four Leela, mean loss"] = S.judged("separate25_B_played", lambda v: v - np.nanmax(v), LEELA)
        if S.name in "AC":
            engine = R.stockfish(S)
            rows |= {"Stockfish, same move": engine["best"], "Stockfish, tolerance": engine["tolerance"], "Stockfish, mean loss": engine["loss"]}
        for name, x in rows.items():
            drawn, every = R.pairs(x, S, S.drawn, True), R.pairs(x, S, S.all, True)
            print(f"  {S.name + ', ' + name:56}{R.percent(drawn):16}{R.percent(every):16}{R.gap(x, S.drawn)}")
        if S.name != "C":
            print("  pairs that some perfect judge puts in the wrong order:", reversible(S))
            right, n = R.pairs(loss, S, S.drawn)
            moves = np.mean([len(set(x)) for x in zip(*S.chosen)])
            print(f"  drawn positions, four Maia, mean loss: {right}/{n} pairs of a Leela and a Maia network; {moves:.2f} different moves per position ({25 * moves:.0f} visits)")
    S = R.Set("A")
    maia = [x for x in NETWORKS if x not in LEELA]
    one = [np.mean(R.lead(perfect(S, [j]), S.drawn)) * 100 for j in maia]
    print(f"  set A, drawn: each of the nine Maia judges alone, made perfect, sees a gap between {min(one):+.1f} and {max(one):+.1f}")


def yardsticks():
    import chess.syzygy

    games = R.read("games_won")
    wins = np.array([sum(r["network"] == x and r["result"] == "win" for r in games) for x in NETWORKS])
    dtz = chess.syzygy.open_tablebase(str(FOLDER / "syzygy"))
    for S in (R.Set("A"), R.Set("B")):
        stored = f"visits100_{S.name}"
        rows = {
            "four Maia, same move": S.judged(stored, R.same_move),
            "four Maia, made perfect": perfect(S, FOUR_MAIA),
            "four Leela, same move": S.judged(stored, R.same_move, LEELA),
            "any right move": without_taste(S),
            "four Maia, mean loss": R.separate(S, FOUR_MAIA)[1],
        }
        quick = fastest(S, dtz).mean(1)
        print(f"\nSet {S.name}, all positions: correctly ordered pairs and rank correlation by three yardsticks")
        print(f"  {'':30}{'keeps the result':24}{'fastest right move':24}wins against Stockfish")
        for name, x in rows.items():
            s = x.mean(1)
            print(f"  {name:30}" + "".join(text(s, t).ljust(24) for t in (S.accuracy.mean(1), quick, wins)).rstrip())


if __name__ == "__main__":
    table1()
    if "--table-only" not in sys.argv:
        (FOLDER / "syzygy").mkdir(parents=True, exist_ok=True)
        for name in tables():
            for file in (name, name.replace(".rtbw", ".rtbz")):  # results and distances
                path = FOLDER / "syzygy" / file
                if not path.exists():
                    path.write_bytes(get(f"{RAW}/niklasf/python-chess/master/data/syzygy/regular/{file}").read())
        yardsticks()
