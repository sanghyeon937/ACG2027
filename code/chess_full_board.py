"""Full-board chess: do judges rank agents by how well they really play?

Agents: the 13 networks without search (most probable move) and, as a third family, Stockfish with 100, 1,000 and
10,000 nodes per move. The yardstick is a round robin. The same agents are graded on full-board positions by
agreement with a judge's search and by the value of their moves after separate searches.
Uses the networks and the search of chess_search.py; chess_download.py fetches the networks. All agents and judges know
the whole game, so the networks see the last eight positions, repetitions and castling rights.

  python code/chess_full_board.py tournament [--openings 20]      all pairs of networks, every opening with both colours
  python code/chess_full_board.py tournament stockfish            the pairs with Stockfish, from the same openings
  python code/chess_full_board.py positions [--per-network 50]    positions from games in which a network samples its policy,
                                                                  and the moves of all agents in them
  python code/chess_full_board.py grade JUDGE...                  both rules, such as maia-1100 lc0-703810; with
                                                                  --visits 400: agreement alone, stored apart
  python code/chess_full_board.py stockfish                       both rules with Stockfish as the judge
  python code/chess_full_board.py match JUDGE PLAYER              the judge with its search against a network without
  python code/chess_full_board.py report                          all numbers (reads stored files only)

Options:
  --folder NAME     where the files go, below data/ (default: full_board)
  --seed N          another seed gives new openings and new positions
  --without NAME... folders whose openings and positions are left out
  --engine PATH     Stockfish; not needed for grade and report
  --nodes N         nodes of every search of Stockfish as a judge (default: 200,000)
"""

import argparse, csv, gzip, json, math, time, warnings
from itertools import combinations

import chess, chess.engine
import numpy as np

import chess_search as cs
from chess_data import FOUR_MAIA, HERE, LEELA, MAIA, NETWORKS

warnings.filterwarnings("ignore", message="Mean of empty slice")  # a judge's own score is left out
PLIES, MOST = 8, 200  # plies of an opening, length at which a game is adjudicated
LOW, HIGH = 10, 80  # range of the ply at which a position is taken
STOCKFISH = {"stockfish-100": 100, "stockfish-1000": 1000, "stockfish-10000": 10_000}  # nodes per move
STRONG = ["stockfish-1000", "stockfish-10000"]
TWO_LEELA = ["lc0-703810", "lc0-744204"]
AGENTS = [*NETWORKS, *STOCKFISH]
ENGINES = []


# ---------------------------------------------------------------- playing


def open_engine(megabytes=64):
    if not a.engine:
        raise SystemExit("this step needs Stockfish: --engine PATH")
    ENGINES.append(chess.engine.SimpleEngine.popen_uci(a.engine))
    ENGINES[-1].configure({"Threads": 1, "Hash": megabytes})
    return ENGINES[-1]


def player(name):
    """a function from boards to moves; Stockfish forgets everything before each move"""
    if name in STOCKFISH:
        engine, limit = open_engine(1), chess.engine.Limit(nodes=STOCKFISH[name])
        return lambda boards: [engine.play(b, limit, game=object()).move for b in boards]
    network = cs.Network(name)
    return lambda boards: cs.choose(network, boards, game=True)


def policies(network, boards):
    """legal moves and their probabilities"""
    out = []
    for part in cs.batches(boards):
        p, _ = network(cs.encode([(cs.past(b), b) for b in part]))
        for b, scores in zip(part, p):
            moves = list(b.legal_moves)
            out.append((moves, cs.probabilities(scores, moves, b)))
    return out


def ended(board):
    """the result for White, or None"""
    if board.is_checkmate():
        return -1 if board.turn else 1
    if board.is_stalemate() or board.is_insufficient_material() or cs.drawn(board):
        return 0
    return None


def written(board):
    """the moves of the game so far"""
    return " ".join(m.uci() for m in board.move_stack)


def as_board(text):
    """the position after these moves, with the whole game (the pilot and the first run stored positions without it)"""
    if "/" in text:
        return chess.Board(text)
    b = chess.Board()
    for u in text.split():
        b.push_uci(u)
    return b


def earlier(name):
    """positions (without clocks) of the folders that --without names"""
    found = set()
    for folder in a.without:
        data = json.loads((HERE / "data" / folder / f"{name}.json").read_text())
        found |= {as_board(x).epd() for x in (data["openings"] if name == "tournament" else [x for *_, x in data])}
    return found


def draw_openings(number, rng):
    """the first moves are drawn from the policy of a random network"""
    networks, found, seen = {x: cs.Network(x) for x in NETWORKS}, [], earlier("tournament")
    while len(found) < number:
        network, b = networks[NETWORKS[rng.integers(len(NETWORKS))]], chess.Board()
        for _ in range(PLIES):
            (moves, p), = policies(network, [b])
            b.push(moves[rng.choice(len(moves), p=p / p.sum())])
            if not any(b.legal_moves):
                break
        else:
            if b.epd() not in seen:
                seen.add(b.epd())
                found.append(written(b))
    return found


def play(starts, white, black):
    """Plays all games side by side. white, black: for every game a function from boards to moves."""
    boards = [as_board(x) for x in starts]
    result = [None] * len(boards)
    for ply in range(MOST - PLIES):
        groups = {}
        for g, b in enumerate(boards):
            if result[g] is None:
                groups.setdefault((white if b.turn else black)[g], []).append(g)
        if not groups:
            break
        for pick, games in groups.items():
            for g, move in zip(games, pick([boards[g] for g in games])):
                boards[g].push(move)
                result[g] = ended(boards[g])
        if ply % 20 == 0:
            print(f"  ply {ply + PLIES}: {sum(r is None for r in result)} games running", flush=True)
    left = [g for g, r in enumerate(result) if r is None]
    if left:
        engine = open_engine()
        for g in left:  # 300 centipawns or more: won
            score = engine.analyse(boards[g], chess.engine.Limit(nodes=100_000), game=object())["score"].white()
            cp = score.score(mate_score=10_000)
            result[g] = 1 if cp >= 300 else -1 if cp <= -300 else 0
    return result, [written(b) for b in boards], len(left)


def tournament(third_family):
    pick = {x: player(x) for x in (AGENTS if third_family else NETWORKS)}
    name = "tournament" + "_stockfish" * third_family
    starts = load("tournament")["openings"] if third_family else draw_openings(a.openings, np.random.default_rng(a.seed))
    pairs = [(w, b) for w in pick for b in pick if w != b and (not third_family or w in STOCKFISH or b in STOCKFISH)]
    games = [(w, b, o) for w, b in pairs for o in range(len(starts))]
    result, moves, left = play([starts[o] for *_, o in games], [pick[w] for w, *_ in games], [pick[b] for _, b, _ in games])
    save(name, {"openings": starts, "adjudicated": left, "games": [[*g, r, len(m.split())] for g, r, m in zip(games, result, moves)]})
    with gzip.open(FOLDER / f"{name}_moves.txt.gz", "wt") as f:  # one line per game
        f.write("\n".join(moves))
    print(len(games), "games,", left, "adjudicated")


def match(judge, opponent):
    """from the openings of the tournament, both colours"""
    starts, network, policy = load("tournament")["openings"], cs.Network(judge), player(opponent)

    def search(boards):
        return [list(b.legal_moves)[int(np.argmax(n))] for b, (n, _) in zip(boards, cs.search(network, boards, a.visits, game=True))]

    n = len(starts)
    result, _, left = play(starts * 2, [search] * n + [policy] * n, [policy] * n + [search] * n)
    points = [(r + 1) / 2 for r in result[:n]] + [(1 - r) / 2 for r in result[n:]]  # as White, then as Black
    save(f"match_{judge}_{a.visits}_{opponent}", {"judge": judge, "visits": a.visits, "player": opponent, "points": points})
    print(judge, a.visits, opponent, f"{100 * np.mean(points):.1f}% of the points, {left} adjudicated")


# ---------------------------------------------------------------- positions and grades


def positions():
    rng, rows, seen = np.random.default_rng(a.seed + 1), [], earlier("positions")
    for name in NETWORKS:
        network, mine = cs.Network(name), 0
        while mine < a.per_network:
            boards = [chess.Board() for _ in range(a.per_network)]
            target, alive = rng.integers(LOW, HIGH + 1, len(boards)), np.ones(len(boards), bool)
            for ply in range(HIGH + 1):
                for i in np.flatnonzero(alive & (target == ply)):
                    b, alive[i] = boards[i], False
                    if b.legal_moves.count() >= 2 and b.epd() not in seen and mine < a.per_network:
                        seen.add(b.epd())
                        rows.append([name, ply, written(b)])
                        mine += 1
                run = np.flatnonzero(alive)
                if not len(run):
                    break
                for i, (moves, p) in zip(run, policies(network, [boards[i] for i in run])):
                    boards[i].push(moves[rng.choice(len(moves), p=p / p.sum())])
                    alive[i] = ended(boards[i]) is None
    save("positions", rows)
    boards = [as_board(x) for *_, x in rows]
    save("moves", {x: [m.uci() for m in player(x)(boards)] for x in AGENTS})
    print(len(rows), "positions")


def grade(judges):
    """visits of every move after one search; value of the moves that the agents play after separate searches"""
    boards, played = [as_board(x) for *_, x in load("positions")], [set(x) for x in zip(*load("moves").values())]
    for judge in judges:
        start, network = time.time(), cs.Network(judge)
        visits = np.concatenate([n for n, _ in cs.search(network, boards, a.visits, game=True)])
        if a.visits == 100:
            values = cs.separate(network, boards, a.each, played, game=True)
            np.savez_compressed(FOLDER / f"grade_{judge}.npz", visits=visits, values=values)
        else:  # longer searches: agreement only
            np.savez_compressed(FOLDER / f"visits{a.visits}_{judge}.npz", visits=visits)
        print(judge, f"{time.time() - start:.0f} s", flush=True)


def stockfish():
    """the best move, and the winning chance after every played move, each with the same number of nodes"""
    engine, limit, rows = open_engine(), chess.engine.Limit(nodes=a.nodes), []
    for (*_, game), moves in zip(load("positions"), zip(*load("moves").values())):
        b, value = as_board(game), {}
        best = engine.analyse(b, limit, game=object())["pv"][0].uci()
        for u in sorted({best, *moves}):
            c = b.copy()
            c.push_uci(u)
            if ended(c) is not None:
                value[u] = 1.0 if c.is_checkmate() else 0.5
            else:
                score = engine.analyse(c, limit, game=object())["score"].pov(b.turn)
                value[u] = 1 / (1 + math.exp(-0.00368208 * score.score(mate_score=10_000)))
        rows.append([best, value])
    save("stockfish", rows)


# ---------------------------------------------------------------- report


def report():
    moves = load("moves")
    agents = [x for x in AGENTS if x in moves]
    index = {x: i for i, x in enumerate(agents)}
    member = lambda names: np.isin(agents, names)
    networks, everyone, maia, leela, strong = member(NETWORKS), member(AGENTS), member(MAIA), member(LEELA), member(STRONG)
    kind = ["Maia" if x in MAIA else "Leela" if x in LEELA else "Stockfish" for x in agents]

    # ------------ the round robin
    third = (FOLDER / "tournament_stockfish.json").exists()
    games = load("tournament")["games"] + (load("tournament_stockfish")["games"] if third else [])
    white, black = np.array([[index[w], index[b]] for w, b, *_ in games]).T
    opening, result = np.array([[o, (r + 1) / 2] for *_, o, r, _ in games]).T
    opening, openings, n_agents = opening.astype(int), int(opening.max()) + 1, len(agents)

    def points(times, group):
        """% of the points of every agent in the games among a group; times: how often every opening counts"""
        w = times[opening] * (group[white] & group[black])
        won = np.bincount(white, w * result, n_agents) + np.bincount(black, w * (1 - result), n_agents)
        with np.errstate(invalid="ignore"):
            return 100 * won / (np.bincount(white, w, n_agents) + np.bincount(black, w, n_agents))

    # ------------ the grades: arrays of agents x positions, in %
    rows = load("positions")
    legal = [[m.uci() for m in as_board(x).legal_moves] for *_, x in rows]
    n, cut = len(legal), np.cumsum([len(x) for x in legal])[:-1]
    chosen = np.array([[x.index(u) for x, u in zip(legal, moves[name])] for name in agents])
    judged_by = [p.stem[6:] for p in FOLDER.glob("grade_*.npz")]
    reference = networks & ~member(judged_by)  # the networks that never judge

    def stored(judge, name, what):
        with np.load(FOLDER / f"{name}_{judge}.npz") as z:
            return np.split(z[what], cut)

    def agreement(judge, name="grade"):
        """100 if the move is the most visited one; moves with the same number of visits share the 100"""
        visits = stored(judge, name, "visits")
        return 100 * np.array([[(v[k] == v.max()) / (v == v.max()).sum() for v, k in zip(visits, row)] for row in chosen])

    def value(judge):
        """expected score of the move (win 100, draw 50) minus that of the best move that an agent played"""
        values = stored(judge, "grade", "values")
        x = 50 * (1 + np.array([[v[k] for v, k in zip(values, row)] for row in chosen], float))
        return x - x.max(0)

    def panel(score, judges):
        """Mean over judges. No network judges itself. In every position each judge gives the reference networks the
        same mean, so that an agent gains nothing from missing a strict judge."""
        each = {j: score(j) for j in judges}
        level = np.mean([x[reference].mean() for x in each.values()])
        for judge, x in each.items():
            x += level - x[reference].mean(0)
            if judge in index:
                x[index[judge]] = np.nan
        return np.nanmean(list(each.values()), 0) if len(each) > 1 else each[judges[0]]

    # ------------ positions and openings are drawn again 4,000 times, with the same draws for all scores
    rng = np.random.default_rng(0)
    again = np.array([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(4000)], np.float32)
    drawn_openings = [np.bincount(rng.integers(0, openings, openings), minlength=openings) for _ in range(4000)]
    once = np.ones(openings)
    strength = {"networks": points(once, networks), "all": points(once, everyone)}
    strengths = {k: np.array([points(x, g) for x in drawn_openings]) for k, g in (("networks", networks), ("all", everyone))}

    def means(score, use=None):
        """mean of every agent, in the data (first row) and in every draw"""
        w = again if use is None else again * use
        rows = np.vstack([np.ones(n) if use is None else use, w])
        return (rows @ np.nan_to_num(score).T / rows.sum(1, keepdims=True)) + np.where(np.isnan(score[:, 0]), np.nan, 0)

    def right_pairs(m, group="networks"):
        """% of the pairs in the order of their points"""
        t = np.vstack([strength[group], strengths[group]])
        i, k = np.array([x for x in combinations(range(n_agents), 2) if not np.isnan(m[0, x[0]] + m[0, x[1]] + t[0, x[0]] + t[0, x[1]])]).T
        d = t[:, i] - t[:, k]
        return 100 * (((m[:, i] - m[:, k]) * d > 1e-9).sum(1) / (d != 0).sum(1))

    def gap(m, one, other):
        """mean of one group of agents minus that of another"""
        return np.nanmean(m[:, one], 1) - np.nanmean(m[:, other], 1)

    def show(x, digits=1, sign="+"):
        low, high = np.percentile(x[1:], [2.5, 97.5])
        return f"{x[0]:{sign}.{digits}f} [{low:{sign}.{digits}f}, {high:{sign}.{digits}f}]"

    def places(m, who, among):
        """places of some agents in a ranking"""
        inside = np.flatnonzero(among & ~np.isnan(m[0]))
        return sorted(int((m[0, inside] > m[0, i]).sum()) + 1 for i in np.flatnonzero(who & ~np.isnan(m[0])))

    def line(name, m):
        print(f"  {name:43} pairs {show(right_pairs(m), 0, ''):13} Leela - Maia {show(gap(m, leela, maia)):21} places of Leela {places(m, leela, networks)}")

    def table(who, group):
        for i in sorted(np.flatnonzero(who), key=lambda i: -strength[group][i]):
            print(f"  {agents[i]:16} {strength[group][i]:5.1f}")

    # ------------ the 13 networks
    print(f"The 13 networks: {(networks[white] & networks[black]).sum():,} games, % of the points")
    table(networks, "networks")
    print(f"Grades of the 13 networks on {n:,} positions; 95% intervals over positions and openings")
    done = lambda name, judges: all((FOLDER / f"{name}_{x}.npz").exists() for x in judges)
    panels = {"four Maia": FOUR_MAIA, "two Leela": TWO_LEELA, "two Maia, two Leela": ["maia-1300", "maia-1500", *TWO_LEELA]}
    panels |= {x: [x] for x in NETWORKS}
    kept = {}
    for name, judges in panels.items():
        if done("grade", judges):
            for rule, score in (("same move", agreement), ("mean loss", value)):
                kept[name, rule] = means(panel(score, judges))
                line(f"{name}, {rule}", kept[name, rule])
    if (FOLDER / "stockfish.json").exists():
        engine = load("stockfish")
        kept["Stockfish", "same move"] = means(np.array([[100.0 * (u == best) for u, (best, _) in zip(moves[x], engine)] for x in agents]))
        kept["Stockfish", "mean loss"] = means(np.array([[100 * (v[u] - max(v.values())) for u, (_, v) in zip(moves[x], engine)] for x in agents]))
        for rule in ("same move", "mean loss"):
            line(f"Stockfish, {rule}", kept["Stockfish", rule])
    for name, judges in panels.items():
        if done("visits400", judges):
            kept[name, "400 visits"] = means(panel(lambda j: agreement(j, "visits400"), judges))
            line(f"{name}, same move, 400 visits", kept[name, "400 visits"])
    matches = {}
    for path in sorted(FOLDER.glob("match_*.json")):
        m = json.loads(path.read_text())
        x = np.array(m["points"])
        both = x.reshape(2, -1).mean(0)  # two games per opening
        x100 = 100 * np.array([both.mean(), *(both[rng.integers(0, len(both), len(both))].mean() for _ in range(4000))])
        matches[m["judge"], m["visits"], m["player"]] = x100
        record = f"{(x == 1).sum()} won, {(x == 0.5).sum()} drawn, {(x == 0).sum()} lost"
        print(f"  {m['judge']} with {m['visits']} visits against {m['player']} without search: {record}: {show(x100, 0, '')}%")

    # ------------ with the third family
    if third:
        print(f"All {n_agents} agents: {len(games):,} games, % of the points")
        table(everyone, "all")
        for s in np.flatnonzero(member(list(STOCKFISH))):
            r = {}
            for i in np.flatnonzero(networks):
                r[agents[i]] = 100 * np.mean(np.r_[result[(white == s) & (black == i)], 1 - result[(white == i) & (black == s)]])
            print(f"  {agents[s]} against", ", ".join(f"{k} {v:.0f}%" for k, v in r.items()))
        judges = [x for x in ("four Maia", "two Leela", "Stockfish") if (x, "same move") in kept]
        for judge in judges:
            for rule in ("same move", "mean loss"):
                m = kept[judge, rule]
                print(f"  {judge + ', ' + rule:43} pairs {show(right_pairs(m, 'all'), 0, ''):13}",
                      f"Leela - Maia {show(gap(m, leela, maia))}, strong Stockfish - Maia {show(gap(m, strong, maia))}, strong Stockfish - Leela {show(gap(m, strong, leela))},",
                      f"places of Stockfish {[places(m, member([x]), everyone)[0] for x in STOCKFISH]}, of Leela {places(m, leela, everyone)}")

    # ------------ the criteria of plans/plan8_full_board.md
    first = agents[int(np.nanargmax(strength["networks"]))]

    def verdict(name, met, text):
        print(f"  {name:3} {'met    ' if met else 'NOT met'} {text}")

    def below(x):
        return np.percentile(x[1:], 97.5) < 0

    def above(x, zero=0):
        return np.percentile(x[1:], 2.5) > zero

    needed = [(x, y) for x in ("four Maia", "two Leela", "Stockfish") for y in ("same move", "mean loss")]
    if third and all(x in kept for x in [*needed, ("four Maia", "400 visits")]) and ("maia-1900", 400, first) in matches:
        print("Criteria")
        maia_a, maia_b, leela_a, leela_b, sf_a, sf_b = (kept[x] for x in needed)
        apart = strength["networks"][leela].min() - strength["networks"][maia].max()
        verdict("F1", apart > 0, f"last Leela network minus first Maia network: {apart:+.1f}% of the points")
        x = gap(maia_a, leela, maia)
        verdict("F2", below(x), f"Maia judges, same move, Leela - Maia: {show(x)}")
        x = gap(maia_b, leela, maia)
        verdict("F3", above(x), f"Maia judges, mean loss, Leela - Maia: {show(x)}")
        x = right_pairs(maia_b) - right_pairs(maia_a)
        verdict("F4", x[0] >= 30, f"Maia judges, right pairs, mean loss minus same move: {show(x)}")
        x, y = right_pairs(leela_a) - right_pairs(maia_a), right_pairs(leela_b) - right_pairs(maia_b)
        verdict("F5", x[0] >= 30 and abs(y[0]) <= 15, f"right pairs, Leela judges minus Maia judges: same move {show(x)}, mean loss {show(y)}")
        x = gap(kept["four Maia", "400 visits"], leela, maia)
        verdict("F6", below(x), f"Maia judges with 400 visits, same move, Leela - Maia: {show(x)}")
        x = right_pairs(sf_b) - right_pairs(sf_a)
        verdict("F7", x[0] >= 0, f"Stockfish as the judge, right pairs, mean loss minus same move: {show(x)}")
        x, m = matches["maia-1900", 400, first], means(panel(lambda j: agreement(j, "visits400"), ["maia-1900"]))
        place = places(m, member([first]), networks)[0]
        verdict("F8", above(x, 50) and place > 3, f"Maia 1900 with 400 visits scores {show(x, 0, '')}% against {first}, its same-move rule puts {first} in place {place} of 12")
        for name, judge, m, kin, sign in (
            ("F9", "Maia judges, same move, strong Stockfish - Maia", maia_a, maia, below),
            ("F10", "Leela judges, same move, strong Stockfish - Leela", leela_a, leela, below),
            ("F11", "Maia judges, mean loss, strong Stockfish - Maia", maia_b, maia, above),
            ("F12", "Leela judges, mean loss, strong Stockfish - Leela", leela_b, leela, above),
        ):
            x = gap(m, strong, kin)
            verdict(name, sign(x), f"{judge}: {show(x)}")

    # ------------ numbers without a criterion
    print("Without a criterion")
    for name in ("four Maia", "two Leela", "Stockfish"):
        for rule in ("same move", "mean loss"):
            if (name, rule) in kept:
                m, t = kept[name, rule], strength["networks"]
                i, k = np.array(list(combinations(np.flatnonzero(networks), 2))).T
                ok, tied = (m[0, i] - m[0, k]) * (t[i] - t[k]) > 1e-9, t[i] == t[k]
                parts = {"within Maia": maia[i] & maia[k], "within Leela": leela[i] & leela[k], "between": maia[i] != maia[k]}
                counts = ", ".join(f"{part} {(ok & use).sum()}/{(use & ~tied).sum()}" for part, use in parts.items())
                rho = np.corrcoef(ranks_of(m[0, networks]), ranks_of(t[networks]))[0, 1]
                print(f"  {name}, {rule}: {first} in place {places(m, member([first]), networks)[0]}; pairs {counts}; rank correlation {rho:+.2f}")
    for visits in ("grade", "visits400"):
        for j in FOUR_MAIA:
            if done(visits, [j]):
                m = means(panel(lambda x: agreement(x, visits), [j]))
                print(f"  {j} alone, {visits}: {first} in place {places(m, member([first]), networks)[0]} of 12")
    source, ply = np.array([x[0] for x in rows]), np.array([x[1] for x in rows])
    parts = {"from Leela's games": np.isin(source, LEELA), "from Maia's games": ~np.isin(source, LEELA)}
    parts |= {"plies 10-33": ply <= 33, "plies 34-56": (ply > 33) & (ply <= 56), "plies 57-80": ply > 56}
    if done("grade", FOUR_MAIA):
        for part, use in parts.items():
            for rule, score in (("same move", agreement), ("mean loss", value)):
                line(f"four Maia, {part} ({use.sum()}), {rule}", means(panel(score, FOUR_MAIA), use))

        def cheaper(share):
            def score(judge):
                credit = [v / v.sum() if share else (v >= np.sort(v)[-min(3, len(v))]) & (v > 0) for v in stored(judge, "grade", "visits")]
                return 100 * np.array([[c[k] for c, k in zip(credit, row)] for row in chosen], float)
            return score

        line("four Maia, share of the visits", means(panel(cheaper(True), FOUR_MAIA)))
        line("four Maia, among the three most visited", means(panel(cheaper(False), FOUR_MAIA)))
    for name, who in (("networks", networks), ("agents", everyone)):
        distinct = np.mean([len(set(x)) for x in chosen[who].T])
        print(f"  {distinct:.2f} moves per position played by the {who.sum()} {name}: {25 * distinct:.0f} visits for their ranking")
    print(f"  {np.mean([len(x) for x in legal]):.1f} legal moves per position; games adjudicated:", {p.stem: json.loads(p.read_text()).get("adjudicated") for p in FOLDER.glob("tournament*.json")})

    # ------------ one line per agent, for the figure
    with open(FOLDER / "agents.csv", "w", newline="") as f:
        out = csv.writer(f)
        names = [x for x in kept if x[0] in ("four Maia", "two Leela", "Stockfish")]
        out.writerow(["agent", "family", "points among the networks (%)", "points among all agents (%)", *(f"{x}, {y}" for x, y in names)])
        for i, x in enumerate(agents):
            out.writerow([x, kind[i], *(f"{strength[k][i]:.2f}" for k in ("networks", "all")), *(f"{kept[k][0, i]:.3f}" for k in names)])


def ranks_of(x):
    """ranks, ties averaged"""
    return np.array([(x < v).sum() + (x == v).sum() / 2 for v in x])


# ---------------------------------------------------------------- files


def save(name, data):
    (FOLDER / f"{name}.json").write_text(json.dumps(data))


def load(name):
    return json.loads((FOLDER / f"{name}.json").read_text())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=("tournament", "positions", "grade", "stockfish", "match", "report"))
    p.add_argument("names", nargs="*", metavar="NAME")
    p.add_argument("--folder", default="full_board")
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--openings", type=int, default=20)
    p.add_argument("--per-network", type=int, default=50)
    p.add_argument("--visits", type=int, default=100)
    p.add_argument("--each", type=int, default=25)
    p.add_argument("--without", nargs="+", default=[])
    p.add_argument("--engine")
    p.add_argument("--nodes", type=int, default=200_000)
    a = p.parse_args()
    known = {"tournament": ["stockfish"], "grade": NETWORKS, "match": AGENTS}.get(a.command, [])
    wrong_number = a.command == "grade" and not a.names or a.command == "match" and len(a.names) != 2
    if wrong_number or not set(a.names) <= set(known):
        p.error(f"names expected: {', '.join(known) or 'none'}")
    FOLDER = HERE / "data" / a.folder
    FOLDER.mkdir(parents=True, exist_ok=True)
    try:
        if a.command == "tournament":
            tournament(bool(a.names))
        elif a.command == "grade":
            grade(a.names)
        elif a.command == "match":
            match(*a.names)
        else:
            {"positions": positions, "stockfish": stockfish, "report": report}[a.command]()
    finally:
        for engine in ENGINES:
            engine.quit()
