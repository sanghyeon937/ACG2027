"""Full-board chess with a fourth family: five older programs with a hand-written evaluation instead of a network.

Fruit 2.1, Toga II 3.0 (made from Fruit), Glaurung 2.2, Crafty 23.4 and HoiChess 0.22 search to a small fixed depth and
join the round robin of chess_full_board.py, from the same openings. Its judges grade their moves in the same positions,
and Fruit and Crafty, with deeper searches, are judges themselves. The programs are packages of Ubuntu 24.04 (apt install
fruit toga2 glaurung crafty hoichess). Reads data/full_board/, writes data/old_programs/.

  python code/chess_old_programs.py try NAME:DEPTH...   strength against three agents, from ten openings of the pilot
  python code/chess_old_programs.py games NAME...       games of these programs against all agents
  python code/chess_old_programs.py moves               their moves in the 1,950 positions
  python code/chess_old_programs.py grade JUDGE...      values of their moves: a network, stockfish, fruit or crafty
  python code/chess_old_programs.py report              all numbers (reads stored files only)

Options: --engine PATH of Stockfish 19, --programs FOLDER of the older ones (default: /usr/games)
"""

import argparse, gzip, json, logging, math, time, warnings
from itertools import combinations

import chess, chess.engine
import numpy as np

import chess_full_board as F
import chess_search as cs
from chess_data import FOUR_MAIA, HERE, LEELA, MAIA, NETWORKS

warnings.filterwarnings("ignore", message="Mean of empty slice")
logging.getLogger("chess.engine").setLevel(logging.CRITICAL)  # Crafty greets in words that python-chess does not know
DEPTH = {"fruit": 2, "toga2": 2, "glaurung": 2, "crafty": 3, "hoichess": 4}  # plies of an agent's search
DEEP = {"fruit": 8, "crafty": 12}  # plies of a judge's search; one less after a move
OLD, AGENTS = list(DEPTH), [*F.AGENTS, *DEPTH]


class Program:
    """an older program that searches to a fixed depth and forgets everything before each move"""

    def __init__(self, name, depth):
        path = f"{a.programs}/{name}"
        if name in ("crafty", "hoichess"):
            self.engine = chess.engine.SimpleEngine.popen_xboard([path], timeout=60, stderr=-3)
        else:
            self.engine = chess.engine.SimpleEngine.popen_uci([path], timeout=60, stderr=-3)
            self.engine.configure({"OwnBook": False, "Hash": 8} | ({"Threads": 1} if name == "glaurung" else {}))
        F.ENGINES.append(self.engine)
        self.name, self.depth = name, depth

    def look(self, b, depth=None):
        """best move and its value"""
        limit = chess.engine.Limit(depth=depth or self.depth)
        r = self.engine.play(b, limit, game=object(), info=chess.engine.INFO_SCORE)
        value = r.info.get("score")
        if value and self.name == "crafty":  # Crafty states its values from White's point of view
            value = chess.engine.PovScore(value.relative, chess.WHITE)
        return r.move, value

    def __call__(self, boards):
        return [self.look(b)[0] for b in boards]


def player(name):
    return Program(name, DEPTH[name]) if name in DEPTH else F.player(name)


def score(value, side):
    """expected score from 0 to 1, by the formula of chess_full_board.py"""
    return 1 / (1 + math.exp(-0.00368208 * value.pov(side).score(mate_score=10_000)))


def attempt(settings):
    starts = json.loads((HERE / "data" / "full_board_pilot" / "tournament.json").read_text())["openings"][:10]
    others = {x: F.player(x) for x in ("maia-1500", "lc0-703810", "stockfish-100")}
    for name, depth in (x.split(":") for x in settings):
        me, row = Program(name, int(depth)), []
        for x, pick in others.items():
            result, *_ = F.play(starts * 2, [me] * 10 + [pick] * 10, [pick] * 10 + [me] * 10)
            row.append(f"{x} {100 * np.mean([(r + 1) / 2 for r in result[:10]] + [(1 - r) / 2 for r in result[10:]]):.0f}%")
        print(name, "depth", depth, "against", ", ".join(row), flush=True)


def games(names):
    starts = F.load("tournament")["openings"]
    pick = {x: player(x) for x in AGENTS}
    for name in names:
        others = [*F.AGENTS, *OLD[OLD.index(name) + 1 :]]
        table = [(w, b, o) for x in others for w, b in ((name, x), (x, name)) for o in range(len(starts))]
        result, moves, left = F.play([starts[o] for *_, o in table], [pick[w] for w, *_ in table], [pick[b] for _, b, _ in table])
        save(f"games_{name}", {"adjudicated": left, "games": [[*g, r, len(m.split())] for g, r, m in zip(table, result, moves)]})
        with gzip.open(FOLDER / f"games_{name}_moves.txt.gz", "wt") as f:  # one line per game
            f.write("\n".join(moves))
        print(name, len(table), "games,", left, "adjudicated", flush=True)


def positions():
    return [F.as_board(x) for *_, x in F.load("positions")]


def grade(judges):
    boards, old, new = positions(), list(zip(*F.load("moves").values())), list(zip(*load("moves").values()))
    for judge in judges:
        start = time.time()
        if judge in NETWORKS:  # only moves that have no value yet
            missing = [set(n) - set(o) for n, o in zip(new, old)]
            use = [i for i, m in enumerate(missing) if m]
            values = cs.separate(cs.Network(judge), [boards[i] for i in use], 25, [missing[i] for i in use], game=True)
            np.savez_compressed(FOLDER / f"values_{judge}.npz", positions=use, values=values)
        elif judge == "stockfish":
            engine, limit, rows = F.open_engine(), chess.engine.Limit(nodes=200_000), []
            for b, n, o in zip(boards, new, old):
                rows.append({u: after(b, u, lambda c: engine.analyse(c, limit, game=object())["score"]) for u in sorted(set(n) - set(o))})
            save("stockfish", rows)
        else:
            program, rows, deep = Program(judge, DEEP[judge]), [], DEEP[judge]
            for b, n, o in zip(boards, new, old):
                best = program.look(b)[0].uci()
                rows.append([best, {u: after(b, u, lambda c: program.look(c, deep - 1)[1]) for u in sorted({best, *n, *o})}])
            save(f"judge_{judge}", rows)
        print(judge, f"{time.time() - start:.0f} s", flush=True)


def after(b, u, value):
    """expected score of a move, from the search of the position after it"""
    c = b.copy()
    c.push_uci(u)
    if F.ended(c) is not None:
        return 1.0 if c.is_checkmate() else 0.5
    return score(value(c), b.turn)


# ---------------------------------------------------------------- report


def report():
    index = {x: i for i, x in enumerate(AGENTS)}
    member = lambda names: np.isin(AGENTS, names)
    group = {"Maia": member(MAIA), "Leela": member(LEELA), "strong Stockfish": member(F.STRONG), "old programs": member(OLD)}
    everyone = np.ones(len(AGENTS), bool)
    table = [g for name in ("tournament", "tournament_stockfish") for g in F.load(name)["games"]]
    table += [g for name in OLD for g in load(f"games_{name}")["games"]]
    white, black = np.array([[index[w], index[b]] for w, b, *_ in table]).T
    opening, result = np.array([[o, (r + 1) / 2] for *_, o, r, _ in table]).T
    opening, openings = opening.astype(int), int(opening.max()) + 1

    def points(times):
        w = times[opening]
        won = np.bincount(white, w * result, len(AGENTS)) + np.bincount(black, w * (1 - result), len(AGENTS))
        return 100 * won / (np.bincount(white, w, len(AGENTS)) + np.bincount(black, w, len(AGENTS)))

    def between(one, other, times=None):
        """% of the points of one group in the games against another"""
        w = np.ones(len(table)) if times is None else times[opening]
        x, y = one[white] & other[black], other[white] & one[black]
        return 100 * ((w * result)[x].sum() + (w * (1 - result))[y].sum()) / (w[x].sum() + w[y].sum())

    # ------------ grades: arrays of agents x positions, in points
    moves = {**F.load("moves"), **load("moves")}
    legal = [[m.uci() for m in b.legal_moves] for b in positions()]
    n, cut = len(legal), np.cumsum([len(x) for x in legal])[:-1]
    chosen = np.array([[x.index(u) for x, u in zip(legal, moves[name])] for name in AGENTS])
    judges = {"Maia judges": FOUR_MAIA, "Leela judges": F.TWO_LEELA}
    reference = member([x for x in NETWORKS if x not in FOUR_MAIA + F.TWO_LEELA])  # the networks that never judge

    def network(judge, rule):
        with np.load(F.FOLDER / f"grade_{judge}.npz") as z:
            if rule == "same move":
                return 100 * np.array([[(v[k] == v.max()) / (v == v.max()).sum() for v, k in zip(np.split(z["visits"], cut), row)] for row in chosen])
            values = [v.copy() for v in np.split(z["values"], cut)]
        with np.load(FOLDER / f"values_{judge}.npz") as z:
            some = np.cumsum([len(legal[i]) for i in z["positions"]])[:-1]
            for i, v in zip(z["positions"], np.split(z["values"], some)):
                values[i] = np.where(np.isnan(values[i]), v, values[i])
        x = 50 * (1 + np.array([[v[k] for v, k in zip(values, row)] for row in chosen], float))
        assert not np.isnan(x).any()
        return x - x.max(0)

    def engine(rows, rule):
        if rule == "same move":
            return np.array([[100.0 * (u == best) for u, (best, _) in zip(moves[x], rows)] for x in AGENTS])
        return np.array([[100 * (v[u] - max(v[m] for m in (moves[y][i] for y in AGENTS))) for i, (u, (_, v)) in enumerate(zip(moves[x], rows))] for x in AGENTS])

    def panel(each):
        """mean over judges, all brought to one level by the networks that never judge; no network judges itself"""
        level = np.mean([x[reference].mean() for x in each.values()])
        out = []
        for judge, x in each.items():
            x = x + level - x[reference].mean(0)
            if judge in NETWORKS:
                x[index[judge]] = np.nan
            out.append(x)
        return np.nanmean(out, 0)

    stockfish = [[best, {**v, **extra}] for (best, v), extra in zip(F.load("stockfish"), load("stockfish"))]
    old = {x: load(f"judge_{x}") for x in DEEP}
    grades = {}
    for rule in ("same move", "mean loss"):
        for name, js in judges.items():
            grades[name, rule] = panel({j: network(j, rule) for j in js})
        grades["Stockfish", rule] = engine(stockfish, rule)
        grades["old programs", rule] = panel({x: engine(rows, rule) for x, rows in old.items()})
        for x, rows in old.items():
            grades[x, rule] = engine(rows, rule)

    # ------------ positions and openings are drawn again 4,000 times, with the same draws for all scores
    rng = np.random.default_rng(0)
    again = np.vstack([np.ones(n), [np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(4000)]])
    times = np.vstack([np.ones(openings), [np.bincount(rng.integers(0, openings, openings), minlength=openings) for _ in range(4000)]])
    strength = np.array([points(x) for x in times])
    mean = {k: again @ x.T / again.sum(1, keepdims=True) for k, x in grades.items()}

    def right_pairs(m, use=everyone):
        i, k = np.array(list(combinations(np.flatnonzero(use), 2))).T
        d = strength[:, i] - strength[:, k]
        return 100 * ((m[:, i] - m[:, k]) * d > 1e-9).sum(1) / (d != 0).sum(1)

    def gap(m, one, other):
        return m[:, group[one]].mean(1) - m[:, group[other]].mean(1)

    def show(x, digits=1, sign="+"):
        low, high = np.percentile(x[1:], [2.5, 97.5])
        return f"{x[0]:{sign}.{digits}f} [{low:{sign}.{digits}f}, {high:{sign}.{digits}f}]"

    print(f"{len(AGENTS)} agents: {len(table):,} games, % of the points")
    for i in np.argsort(-strength[0]):
        print(f"  {AGENTS[i]:16} {strength[0, i]:5.1f}")
    print("Points of the old programs against the other families")
    against = {}
    for other in ("Maia", "Leela", "strong Stockfish"):
        against[other] = np.array([between(group["old programs"], group[other], x) for x in times])
        print(f"  {other:16} {show(against[other], 0, '')}%")
    played = np.mean([len(set(x)) for x in chosen.T])
    print(f"{n:,} positions, {played:.2f} different moves per position; adjudicated games: {sum(load(f'games_{x}')['adjudicated'] for x in OLD)}")
    print("Right pairs of all agents; differences between families in points")
    for (judge, rule), m in mean.items():
        places = {f: sorted(int((m[0] > m[0, i]).sum()) + 1 for i in np.flatnonzero(g)) for f, g in group.items()}
        print(f"  {judge + ', ' + rule:26} pairs {show(right_pairs(m), 0, ''):13} old programs - Maia {show(gap(m, 'old programs', 'Maia'))}, - Leela {show(gap(m, 'old programs', 'Leela'))}, - strong Stockfish {show(gap(m, 'old programs', 'strong Stockfish'))}")
        print(f"  {'':26} places: {places}")
    # without the judge's own program among the agents
    for judge in DEEP:
        use = ~member([judge])
        for rule in ("same move", "mean loss"):
            print(f"  {judge} as the judge of the others, {rule}: pairs {show(right_pairs(mean[judge, rule], use), 0, '')}")

    # ------------ the criteria of plans/plan10_old_programs.md
    print("Criteria")
    below, above = (lambda x: np.percentile(x[1:], 97.5) < 0), (lambda x: np.percentile(x[1:], 2.5) > 0)

    def verdict(name, met, text):
        print(f"  {name} {'met    ' if met else 'NOT met'} {text}")

    x = right_pairs(mean["Maia judges", "mean loss"]) - right_pairs(mean["Maia judges", "same move"])
    verdict("G1", x[0] >= 30, f"Maia judges, all agents, right pairs, mean loss minus same move: {show(x)}")
    x = {j: right_pairs(mean[j, "mean loss"]) for j in ("Maia judges", "Leela judges", "Stockfish", "old programs")}
    verdict("G2", min(v[0] for v in x.values()) >= 85, "mean loss, right pairs of all agents: " + ", ".join(f"{j} {show(v, 0, '')}" for j, v in x.items()))
    x, y = gap(mean["Maia judges", "same move"], "old programs", "Maia"), gap(mean["Maia judges", "mean loss"], "old programs", "Maia")
    verdict("G3", below(x) and above(y), f"Maia judges, old programs - Maia: same move {show(x)}, mean loss {show(y)}")
    x = gap(mean["old programs", "same move"], "old programs", "Leela")
    verdict("G4", above(x) and np.percentile(against["Leela"][1:], 97.5) < 50, f"old programs as judges, same move, old programs - Leela: {show(x)}; their points against Leela: {show(against['Leela'], 0, '')}%")
    x = gap(mean["old programs", "mean loss"], "old programs", "Leela")
    verdict("G5", below(x), f"old programs as judges, mean loss, old programs - Leela: {show(x)}")


def save(name, data):
    (FOLDER / f"{name}.json").write_text(json.dumps(data))


def load(name):
    return json.loads((FOLDER / f"{name}.json").read_text())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=("try", "games", "moves", "grade", "report"))
    p.add_argument("names", nargs="*", metavar="NAME")
    p.add_argument("--engine")
    p.add_argument("--programs", default="/usr/games")
    a = F.a = p.parse_args()
    F.FOLDER, FOLDER = HERE / "data" / "full_board", HERE / "data" / "old_programs"
    FOLDER.mkdir(parents=True, exist_ok=True)
    try:
        if a.command == "moves":
            boards = positions()
            save("moves", {x: [m.uci() for m in player(x)(boards)] for x in OLD})
        elif a.command == "report":
            report()
        else:
            {"try": attempt, "games": games, "grade": grade}[a.command](a.names)
    finally:
        for engine in F.ENGINES:
            engine.quit()
