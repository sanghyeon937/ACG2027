"""Chess when the networks that are graded search, too.

Agents: 12 of the 13 networks with the search of the judges (100 visits); each plays its most visited move. The largest
network, 752187, is left out because its search takes three times as long as that of the other Leela networks.
Full board: they play a round robin of their own, from the first 20 openings of chess_full_board.py, and its judges grade
their moves in its 1,950 positions. Endgames: the stored searches of all 13 networks in data/chess/ are enough.
Reads data/full_board/ and data/chess/, writes data/searching_networks/.

  python code/chess_searching_networks.py games [--openings 0 1 ...] [--jobs 2]   the round robin, opening by opening
  python code/chess_searching_networks.py adjudicate --engine PATH                puts the games together; Stockfish decides
                                                                                  those that did not end within 200 plies
  python code/chess_searching_networks.py moves                                   the moves in the 1,950 positions
  python code/chess_searching_networks.py grade JUDGE...                          values of the moves that have none yet: a
                                                                                  network or stockfish (--engine PATH)
  python code/chess_searching_networks.py deeper --each 400 JUDGE...              values of all their moves after searches of
                                                                                  400 visits instead of 25, endgames included
  python code/chess_searching_networks.py report                                  all numbers (reads stored files only)
"""

import argparse, gzip, json, math, multiprocessing, time, warnings
from itertools import combinations, permutations

import chess, chess.engine
import numpy as np

import chess_full_board as F
import chess_search as cs
from chess_data import FOUR_MAIA, HERE, LEELA, MAIA, NETWORKS, load_positions, load_table

warnings.filterwarnings("ignore", message="Mean of empty slice")
FOLDER, SOURCE = HERE / "data" / "searching_networks", HERE / "data" / "full_board"
AGENTS = [x for x in NETWORKS if x != "lc0-752187"]
JUDGES = FOUR_MAIA + F.TWO_LEELA
VISITS, OPENINGS = 100, 20


# ---------------------------------------------------------------- games


def search(network, boards):
    """the most visited move of a new search in every position"""
    found = cs.search(network, boards, VISITS, game=True)
    return [list(b.legal_moves)[int(np.argmax(n))] for b, (n, _) in zip(boards, found)]


def one_opening(o):
    """all pairs of agents, both colours, from one opening"""
    path, start = FOLDER / "parts" / f"opening{o:02}.json", time.time()
    if path.exists():
        return
    networks, first = {x: cs.Network(x) for x in AGENTS}, read(SOURCE, "tournament")["openings"][o]
    games = list(permutations(AGENTS, 2))
    boards, result = [F.as_board(first) for _ in games], [None] * len(games)
    for ply in range(F.MOST - F.PLIES):
        groups = {}
        for g, b in enumerate(boards):
            if result[g] is None:
                groups.setdefault(games[g][ply % 2], []).append(g)  # openings have an even number of plies
        if not groups:
            break
        for name, mine in groups.items():
            for g, move in zip(mine, search(networks[name], [boards[g] for g in mine])):
                boards[g].push(move)
                result[g] = F.ended(boards[g])
        if ply % 20 == 0:
            print(f"opening {o}, ply {ply + F.PLIES}: {result.count(None)} games running, {time.time() - start:.0f} s", flush=True)
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps([[w, b, o, r, F.written(x)] for (w, b), r, x in zip(games, result, boards)]))
    print(f"opening {o}: done after {time.time() - start:.0f} s, {result.count(None)} of {len(games)} games have not ended", flush=True)


def adjudicate():
    """puts the parts together; 300 centipawns or more: won, as in chess_full_board.py"""
    engine, games, moves, left = F.open_engine(), [], [], 0
    for path in sorted((FOLDER / "parts").glob("opening*.json")):
        for w, b, o, r, text in json.loads(path.read_text()):
            if r is None:
                score = engine.analyse(F.as_board(text), chess.engine.Limit(nodes=100_000), game=object())["score"].white()
                r, left = np.sign(score.score(mate_score=10_000)).item() * (abs(score.score(mate_score=10_000)) >= 300), left + 1
            games.append([w, b, o, int(r), len(text.split())])
            moves.append(text)
    write("tournament", {"openings": read(SOURCE, "tournament")["openings"][:OPENINGS], "adjudicated": left, "games": games})
    with gzip.open(FOLDER / "tournament_moves.txt.gz", "wt") as f:  # one line per game
        f.write("\n".join(moves))
    print(f"{len(games):,} games, {left} adjudicated")


# ---------------------------------------------------------------- moves and grades


def positions():
    return [F.as_board(x) for *_, x in read(SOURCE, "positions")]


def table(folder, name, what, legal):
    """one array per position, in the order of its legal moves"""
    with np.load(folder / f"{name}.npz") as z:
        return np.split(z[what], np.cumsum([len(x) for x in legal])[:-1])


def choose():
    """the judges' searches are stored; those of the other networks are made here"""
    boards, moves = positions(), {}
    legal = [[m.uci() for m in b.legal_moves] for b in boards]
    for name in AGENTS:
        start = time.time()
        if name in JUDGES:
            visits = table(SOURCE, f"grade_{name}", "visits", legal)
        else:
            visits = [n for n, _ in cs.search(cs.Network(name), boards, VISITS, game=True)]
        moves[name] = [x[int(np.argmax(n))] for x, n in zip(legal, visits)]
        print(name, f"{time.time() - start:.0f} s", flush=True)
    write("moves", moves)


def grade(judges):
    boards, moves = positions(), [set(x) for x in zip(*read(FOLDER, "moves").values())]
    known = [set(x) for x in zip(*read(SOURCE, "moves").values())]
    for judge in judges:
        start = time.time()
        if judge == "stockfish":
            engine, limit, rows = F.open_engine(), chess.engine.Limit(nodes=200_000), []
            for b, mine, old, (_, values) in zip(boards, moves, known, read(SOURCE, "stockfish")):
                row = {}
                for u in sorted(mine - set(values)):
                    c = b.copy()
                    c.push_uci(u)
                    if F.ended(c) is not None:
                        row[u] = 1.0 if c.is_checkmate() else 0.5
                    else:
                        score = engine.analyse(c, limit, game=object())["score"].pov(b.turn)
                        row[u] = 1 / (1 + math.exp(-0.00368208 * score.score(mate_score=10_000)))
                rows.append(row)
            write("stockfish", rows)
        else:
            missing = [m - k for m, k in zip(moves, known)]
            use = [i for i, x in enumerate(missing) if x]
            values = cs.separate(cs.Network(judge), [boards[i] for i in use], 25, [missing[i] for i in use], game=True)
            np.savez_compressed(FOLDER / f"values25_{judge}.npz", positions=use, values=values)
        print(judge, f"{time.time() - start:.0f} s", flush=True)


def deeper(judges):
    """does a judge with rough values do better if it searches every move longer?"""
    boards, moves = positions(), [set(x) for x in zip(*read(FOLDER, "moves").values())]
    for judge in judges:
        start, network = time.time(), cs.Network(judge)
        values = cs.separate(network, boards, a.each, moves, game=True)
        np.savez_compressed(FOLDER / f"values{a.each}_{judge}.npz", positions=range(len(boards)), values=values)
        for name in "AB":
            places = load_positions(name)
            found = [list(p.results) for p in places]
            chosen = [[x[int(np.argmax(v))] for x, v in zip(found, load_table(f"visits100_{name}", places)[y])] for y in NETWORKS]
            values = cs.separate(network, [chess.Board(p.fen) for p in places], a.each, [set(x) for x in zip(*chosen)])
            np.savez_compressed(FOLDER / f"endgames{name}{a.each}_{judge}.npz", values=values)
        print(judge, f"{time.time() - start:.0f} s", flush=True)


# ---------------------------------------------------------------- report


def endgames():
    """the 13 networks with the stored searches of 100 visits as agents; the truth is exact"""
    import chess_results as R

    class Searching(R.Set):
        def __init__(self, name):
            super().__init__(name)
            tables, before = R.load_table(f"visits100_{name}", self.positions), self.chosen
            self.chosen = [[int(np.argmax(v)) for v in tables[x]] for x in NETWORKS]
            self.changed = 100 * np.mean(np.array(before) != np.array(self.chosen), 1)
            self.accuracy = self.score([r == r.max() for r in self.results])

    print("Endgames: 13 networks, each playing the most visited move of its search with 100 visits")
    for name in "AB":
        S = Searching(name)
        right, maia, leela = 100 * S.accuracy.mean(1), ~R.IS_LEELA, R.IS_LEELA
        print(f"  set {name}: right moves Maia {right[maia].min():.1f}-{right[maia].max():.1f}%, Leela {right[leela].min():.1f}-{right[leela].max():.1f}%;"
              f" the search changes the move of Maia in {S.changed[maia].mean():.0f}%, of Leela in {S.changed[leela].mean():.0f}%")
        rules = {"nine Maia, same move": S.judged(f"visits100_{name}", R.same_move, MAIA), "four Leela, same move": S.judged(f"visits100_{name}", R.same_move, LEELA)}
        rules["four Maia, mean loss"] = S.judged(f"separate25_{name}", R.minus_loss, FOUR_MAIA)
        rules["four Maia, tolerance"] = S.judged(f"separate25_{name}", R.within(0.1), FOUR_MAIA)
        if name == "A":
            rules["four Leela, mean loss"] = S.judged("separate25_A", R.minus_loss, LEELA)
            engine = R.stockfish(S)
            rules |= {"Stockfish, best move": engine["best"], "Stockfish, mean loss": engine["loss"]}
        for each in (100, 400):  # longer searches of every move, where they were made
            if all((FOLDER / f"endgames{name}{each}_{j}.npz").exists() for j in FOUR_MAIA):
                cut, scores = np.cumsum([len(r) for r in S.results])[:-1], []
                for judge in FOUR_MAIA:
                    with np.load(FOLDER / f"endgames{name}{each}_{judge}.npz") as z:  # loss against the best move that a network plays
                        scores.append(S.score([v - np.nanmax(v) for v in np.split(z["values"], cut)]))
                    scores[-1][NETWORKS.index(judge)] = np.nan
                rules[f"four Maia, {each} visits"] = np.nanmean(scores, 0)
        for kind, use in (("drawn", S.drawn), ("all", S.all)):
            print(f"    {kind} positions: Leela minus Maia, exact {R.gap(S.accuracy, use)}")
            for rule, x in rules.items():
                print(f"      {rule:22} {R.gap(x, use):22} pairs of a Leela and a Maia network {R.of(R.pairs(x, S, use)):6} all pairs {R.percent(R.pairs(x, S, use, True))}")


def report():
    endgames()
    index, member = {x: i for i, x in enumerate(AGENTS)}, lambda names: np.isin(AGENTS, names)
    maia, leela, reference = member(MAIA), member(LEELA), ~member(JUDGES)
    games = read(FOLDER, "tournament")["games"]
    white, black = np.array([[index[w], index[b]] for w, b, *_ in games]).T
    opening, result = np.array([[o, (r + 1) / 2] for *_, o, r, _ in games]).T
    opening, openings = opening.astype(int), int(opening.max()) + 1

    def points(times):
        w = times[opening]
        won = np.bincount(white, w * result, len(AGENTS)) + np.bincount(black, w * (1 - result), len(AGENTS))
        return 100 * won / (np.bincount(white, w, len(AGENTS)) + np.bincount(black, w, len(AGENTS)))

    # ------------ grades: arrays of agents x positions, in points
    moves, plain = read(FOLDER, "moves"), read(SOURCE, "moves")
    legal = [[m.uci() for m in b.legal_moves] for b in positions()]
    n = len(legal)
    chosen = np.array([[x.index(u) for x, u in zip(legal, moves[name])] for name in AGENTS])

    def network(judge, rule):
        if rule == "same move":
            return 100 * np.array([[(v[k] == v.max()) / (v == v.max()).sum() for v, k in zip(table(SOURCE, f"grade_{judge}", "visits", legal), row)] for row in chosen])
        each = 25 if rule == "mean loss" else int(rule.split()[-2])
        values = [v.copy() for v in table(SOURCE, f"grade_{judge}", "values", legal)] if each == 25 else [np.full(len(x), np.nan) for x in legal]
        with np.load(FOLDER / f"values{each}_{judge}.npz") as z:
            for i, v in zip(z["positions"], np.split(z["values"], np.cumsum([len(legal[i]) for i in z["positions"]])[:-1])):
                values[i] = np.where(np.isnan(values[i]), v, values[i])
        x = 50 * (1 + np.array([[v[k] for v, k in zip(values, row)] for row in chosen], float))
        assert not np.isnan(x).any()
        return x - x.max(0)

    def engine(rule):
        rows = [[best, {**v, **extra}] for (best, v), extra in zip(read(SOURCE, "stockfish"), read(FOLDER, "stockfish"))]
        if rule == "same move":
            return np.array([[100.0 * (u == best) for u, (best, _) in zip(moves[x], rows)] for x in AGENTS])
        return np.array([[100 * (v[u] - max(v[moves[y][i]] for y in AGENTS)) for i, (u, (_, v)) in enumerate(zip(moves[x], rows))] for x in AGENTS])

    def panel(judges, rule):
        """mean over judges, all brought to one level by the networks that never judge; no network judges itself"""
        each = {j: network(j, rule) for j in judges}
        level, out = np.mean([x[reference].mean() for x in each.values()]), []
        for judge, x in each.items():
            x = x + level - x[reference].mean(0)
            x[index[judge]] = np.nan
            out.append(x)
        return np.nanmean(out, 0)

    grades = {}
    for rule in ("same move", "mean loss"):
        grades["Maia judges", rule], grades["Leela judges", rule] = panel(FOUR_MAIA, rule), panel(F.TWO_LEELA, rule)
        grades["Stockfish", rule] = engine(rule)
    for each in (100, 400):  # longer searches of every move, where they were made
        if all((FOLDER / f"values{each}_{j}.npz").exists() for j in FOUR_MAIA):
            grades["Maia judges", f"mean loss with {each} visits"] = panel(FOUR_MAIA, f"mean loss with {each} visits")

    # ------------ positions and openings are drawn again 4,000 times, with the same draws for all scores
    rng = np.random.default_rng(0)
    again = np.vstack([np.ones(n), [np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(4000)]])
    times = np.vstack([np.ones(openings), [np.bincount(rng.integers(0, openings, openings), minlength=openings) for _ in range(4000)]])
    strength = np.array([points(x) for x in times])
    mean = {k: again @ x.T / again.sum(1, keepdims=True) for k, x in grades.items()}
    i, k = np.array(list(combinations(range(len(AGENTS)), 2))).T

    def right_pairs(m, use=slice(None)):
        d = strength[:, i[use]] - strength[:, k[use]]
        return 100 * ((m[:, i[use]] - m[:, k[use]]) * d > 1e-9).sum(1) / (d != 0).sum(1)

    def show(x, digits=1, sign="+"):
        low, high = np.percentile(x[1:], [2.5, 97.5])
        return f"{x[0]:{sign}.{digits}f} [{low:{sign}.{digits}f}, {high:{sign}.{digits}f}]"

    gap = lambda m: m[:, leela].mean(1) - m[:, maia].mean(1)
    print(f"Full board: {len(AGENTS)} networks with {VISITS} visits per move, {len(games):,} games, {read(FOLDER, 'tournament')['adjudicated']} adjudicated, "
          f"{np.mean([g[4] for g in games]):.0f} plies on average; % of the points")
    for x in np.argsort(-strength[0]):
        print(f"  {AGENTS[x]:12} {strength[0, x]:5.1f}")
    across = leela[white] != leela[black]
    won = np.where(leela[white], result, 1 - result)[across]
    print(f"  Leela against Maia: {100 * won.mean():.0f}% of the points in {across.sum():,} games")
    print(f"  the search changes the move of Maia in {100 * np.mean([np.mean(np.array(moves[x]) != np.array(plain[x])) for x in MAIA]):.0f}% of the positions,"
          f" of Leela in {100 * np.mean([np.mean(np.array(moves[x]) != np.array(plain[x])) for x in AGENTS if x in LEELA]):.0f}%;"
          f" {np.mean([len(set(x)) for x in chosen.T]):.2f} different moves per position")
    print(f"Grades on {n:,} positions: right pairs of all {len(i)}, and of the {(leela[i] != leela[k]).sum()} of a Leela and a Maia network; Leela minus Maia in points")
    for (judge, rule), m in mean.items():
        print(f"  {judge + ', ' + rule:40} pairs {show(right_pairs(m), 0, ''):13} across {right_pairs(m, leela[i] != leela[k])[0]:3.0f}%  gap {show(gap(m))}")

    # ------------ the criteria of plans/plan11_searching_networks.md
    print("Criteria")
    below, above = (lambda x: np.percentile(x[1:], 97.5) < 0), (lambda x: np.percentile(x[1:], 2.5) > 0)

    def verdict(name, met, text):
        print(f"  {name} {'met    ' if met else 'NOT met'} {text}")

    verdict("H1", strength[0, leela].min() > strength[0, maia].max(), f"weakest Leela network {strength[0, leela].min():.1f}%, strongest Maia network {strength[0, maia].max():.1f}% of the points")
    x = gap(mean["Maia judges", "same move"])
    verdict("H2", below(x), f"Maia judges, same move, Leela minus Maia: {show(x)}")
    x = right_pairs(mean["Maia judges", "same move"])
    verdict("H3", np.percentile(x[1:], 97.5) < 50, f"Maia judges, same move, right pairs: {show(x, 0, '')}%")
    loss = {j: right_pairs(mean[j, "mean loss"]) for j in ("Maia judges", "Leela judges", "Stockfish")}
    x, y = loss["Leela judges"] - loss["Maia judges"], loss["Stockfish"] - loss["Maia judges"]
    verdict("H4", above(x) and above(y), f"mean loss, right pairs, Leela judges minus Maia judges: {show(x, 0)}, Stockfish minus Maia judges: {show(y, 0)}")
    verdict("H5", min(loss["Leela judges"][0], loss["Stockfish"][0]) >= 85, f"mean loss, right pairs: Leela judges {show(loss['Leela judges'], 0, '')}%, Stockfish {show(loss['Stockfish'], 0, '')}%")


# ---------------------------------------------------------------- files


def write(name, data):
    (FOLDER / f"{name}.json").write_text(json.dumps(data))


def read(folder, name):
    return json.loads((folder / f"{name}.json").read_text())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=("games", "adjudicate", "moves", "grade", "deeper", "report"))
    p.add_argument("names", nargs="*", metavar="JUDGE")
    p.add_argument("--openings", type=int, nargs="+", default=list(range(OPENINGS)))
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--each", type=int, default=400)
    p.add_argument("--engine")
    a = F.a = p.parse_args()
    if not set(a.names) <= {*JUDGES, *(["stockfish"] if a.command == "grade" else [])} or (a.command in ("grade", "deeper")) != bool(a.names):
        p.error(f"judges: {', '.join(JUDGES)}; for grade also stockfish")
    FOLDER.mkdir(parents=True, exist_ok=True)
    try:
        if a.command == "games":
            with multiprocessing.Pool(a.jobs) as pool:
                pool.map(one_opening, a.openings, chunksize=1)
        elif a.command in ("grade", "deeper"):
            {"grade": grade, "deeper": deeper}[a.command](a.names)
        else:
            {"adjudicate": adjudicate, "moves": choose, "report": report}[a.command]()
    finally:
        for engine in F.ENGINES:
            engine.quit()
