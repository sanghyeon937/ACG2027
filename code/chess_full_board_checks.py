"""Full-board chess: Table 2 of the paper, points between families and checks without a criterion. Reads what
chess_full_board.py stored.

  python code/chess_full_board_checks.py table             Table 2: right pairs by judge and rule, with 95% intervals;
                                                           also written to table2.csv
  python code/chess_full_board_checks.py likeness          do grades follow an agent's likeness to the judge's network?
  python code/chess_full_board_checks.py effort            how much search per move does mean loss need?
  python code/chess_full_board_checks.py smaller           would fewer positions or games have led to the same finding?
  python code/chess_full_board_checks.py search JUDGE...   makes the searches for "effort" (--each 1 5 100 visits per move)
  python code/chess_full_board_checks.py lc0 JUDGE...      the same networks as judges, but with the search of Leela Chess
                                                           Zero itself (--engine PATH; 0.32.1 was used); "table" shows them

Likeness is the share of the positions in which the agent plays the move that the judge's network plays without search.
Option: --folder NAME below data/ (default: full_board).
"""

import argparse, csv, json, time
from itertools import combinations

import chess, chess.engine
import numpy as np
from scipy import stats

from chess_data import FOUR_MAIA, HERE, LEELA, NETWORKS
from chess_full_board import TWO_LEELA, as_board, ended
from chess_search import WEIGHTS

load = lambda name: json.loads((FOLDER / f"{name}.json").read_text())


def strength(agents):
    """share of the points in the games among these agents"""
    points = {x: [] for x in agents}
    for name in ("tournament", "tournament_stockfish"):
        if (FOLDER / f"{name}.json").exists():
            for white, black, _, result, _ in load(name)["games"]:
                if white in points and black in points:
                    points[white].append((result + 1) / 2)
                    points[black].append((1 - result) / 2)
    return np.array([np.mean(points[x]) for x in agents])


def stored():
    """moves of the agents, and for every position the numbers of these moves among the legal ones"""
    moves = load("moves")
    agents = list(moves)
    legal = [[m.uci() for m in as_board(x).legal_moves] for *_, x in load("positions")]
    chosen = np.array([[x.index(u) for x, u in zip(legal, moves[a])] for a in agents])
    return agents, np.array(list(moves.values())), chosen, np.cumsum([len(x) for x in legal])[:-1]


def table():
    """draws positions and openings again as chess_full_board.py does, so both print the same intervals"""
    agents, _, chosen, cut = stored()
    n, index = chosen.shape[1], {x: i for i, x in enumerate(agents)}
    games = [g for name in ("tournament", "tournament_stockfish") for g in load(name)["games"]]
    white, black = np.array([[index[w], index[b]] for w, b, *_ in games]).T
    opening, result = np.array([[o, (r + 1) / 2] for *_, o, r, _ in games]).T
    opening, openings = opening.astype(int), int(opening.max()) + 1
    rng = np.random.default_rng(0)
    again = np.vstack([np.ones(n), [np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(4000)]])
    times = np.vstack([np.ones(openings), [np.bincount(rng.integers(0, openings, openings), minlength=openings) for _ in range(4000)]])
    reference = [index[x] for x in NETWORKS if x not in FOUR_MAIA + TWO_LEELA]

    def points(group):
        use, out = group[white] & group[black], []
        for w in times[:, opening] * use:
            won = np.bincount(white, w * result, len(agents)) + np.bincount(black, w * (1 - result), len(agents))
            with np.errstate(invalid="ignore"):
                out.append(won / (np.bincount(white, w, len(agents)) + np.bincount(black, w, len(agents))))
        return np.array(out)

    groups = {"13 networks": points(np.isin(agents, NETWORKS)), f"{len(agents)} agents": points(np.ones(len(agents), bool))}

    def panel(judges, what, file="grade"):
        scores = []
        for judge in judges:
            with np.load(FOLDER / f"{file}_{judge}.npz") as z:
                rows = np.split(z[what], cut)
            credit = [(v == v.max()) / (v == v.max()).sum() for v in rows] if what == "visits" else rows
            x = np.array([[c[k] for c, k in zip(credit, row)] for row in chosen], float)
            x -= x[reference].mean(0)
            x[index[judge]] = np.nan  # no network judges itself
            scores.append(x)
        return np.nanmean(scores, 0)

    def engine(what):
        moves, rows = load("moves"), load("stockfish")
        value = (lambda u, best, v: float(u == best)) if what == "best" else (lambda u, best, v: v[u] - max(v.values()))
        return np.array([[value(u, *row) for u, row in zip(moves[a], rows)] for a in agents])

    def original(judges, what):
        """the grades of the same networks with the search of Leela Chess Zero itself"""
        moves, scores = load("moves"), []
        value = (lambda u, best, v: float(u == best)) if what == "best" else (lambda u, best, v: v[u])
        for judge in judges:
            x = np.array([[value(u, *row) for u, row in zip(moves[a], load(f"lc0_{judge}"))] for a in agents])
            x -= x[reference].mean(0)
            x[index[judge]] = np.nan
            scores.append(x)
        return np.nanmean(scores, 0)

    def pairs(score, t):
        """right pairs, all pairs, and the 95% interval of their share"""
        m = again @ score.T / again.sum(1, keepdims=True)
        i, k = np.array([x for x in combinations(range(len(agents)), 2) if not np.isnan(t[0, x[0]] + t[0, x[1]])]).T
        d = t[:, i] - t[:, k]
        right = ((m[:, i] - m[:, k]) * d > 1e-11).sum(1), (d != 0).sum(1)
        return right[0][0], right[1][0], *np.percentile(100 * right[0][1:] / right[1][1:], [2.5, 97.5])

    mixed = ["maia-1300", "maia-1500", *TWO_LEELA]
    rows = {
        "Maia judges, same move": panel(FOUR_MAIA, "visits"),
        "the same with 400 visits": panel(FOUR_MAIA, "visits", "visits400"),
        "Leela judges, same move": panel(TWO_LEELA, "visits"),
        "two Maia and two Leela, same move": panel(mixed, "visits"),
        "Stockfish, same move": engine("best"),
        "Maia judges, mean loss": panel(FOUR_MAIA, "values"),
        "Leela judges, mean loss": panel(TWO_LEELA, "values"),
        "two Maia and two Leela, mean loss": panel(mixed, "values"),
        "Stockfish, mean loss": engine("loss"),
    }
    for name, judges in (("Maia", FOUR_MAIA), ("Leela", TWO_LEELA)):
        if all((FOLDER / f"lc0_{j}.json").exists() for j in judges):
            rows |= {f"{name}, search of lc0, {rule}": original(judges, what) for rule, what in (("same move", "best"), ("mean loss", "loss"))}
    print("Points between families in the round robin")
    points_of = {}
    for w, b, _, r, _ in games:
        points_of.setdefault((w, b), []).append((r + 1) / 2)
        points_of.setdefault((b, w), []).append((1 - r) / 2)
    maia, strong = [x for x in NETWORKS if x not in LEELA], ["stockfish-1000", "stockfish-10000"]
    for name, one, other in (
        ("Leela against Maia", LEELA, maia),
        ("Stockfish with 100 nodes against Leela", ["stockfish-100"], LEELA),
        ("Stockfish with 1,000 and 10,000 nodes against Leela", strong, LEELA),
        ("Stockfish with 1,000 and 10,000 nodes against Maia", strong, maia),
    ):
        print(f"  {name}: {100 * np.mean([np.mean(points_of[x, y]) for x in one for y in other]):.0f}%")
    print("Table 2: correctly ordered pairs, with 95% intervals over positions and openings")
    print(f"  {'':36}" + "".join(f"{g:30}" for g in groups).rstrip())
    with open(FOLDER / "table2.csv", "w", newline="") as file:
        out = csv.writer(file)
        out.writerow(["judges and rule", "agents", "right pairs", "pairs", "right pairs (%)", "from (%)", "to (%)"])
        for name, x in rows.items():
            line = f"  {name:36}"
            for group, t in groups.items():
                right, all_pairs, low, high = pairs(x, t)
                line += f"{100 * right / all_pairs:.1f}% ({right}/{all_pairs}) [{low:.0f}, {high:.0f}]".ljust(30)
                out.writerow([name, group, right, all_pairs, f"{100 * right / all_pairs:.1f}", f"{low:.1f}", f"{high:.1f}"])
            print(line.rstrip())
    family = {name: [index[x] for x in names] for name, names in (("Leela", LEELA), ("Maia", maia), ("Stockfish", strong))}
    print("Differences between the mean grades of families, in points (Stockfish: with 1,000 and 10,000 nodes)")
    print(f"  {'':36}{'Leela minus Maia':30}Stockfish minus Leela")
    for name, x in rows.items():
        m = (100 if "same move" in name or "400" in name or "Stockfish" in name else 50) * (again @ np.nan_to_num(x).T) / again.sum(1, keepdims=True)
        m[:, np.isnan(x[:, 0])] = np.nan
        line = f"  {name:36}"
        for one, other in (("Leela", "Maia"), ("Stockfish", "Leela")):
            gap = np.nanmean(m[:, family[one]], 1) - np.nanmean(m[:, family[other]], 1)
            line += f"{gap[0]:+.1f} [{np.percentile(gap[1:], 2.5):+.1f}, {np.percentile(gap[1:], 97.5):+.1f}]".ljust(30)
        print(line.rstrip())


def likeness():
    agents, moves, chosen, cut = stored()
    moves, chosen, t = moves[:13], chosen[:13], strength(NETWORKS)
    print("rank correlation over the other 12 networks")
    print("judge             same move with likeness, with strength     mean loss with likeness, with strength")
    for judge in [*FOUR_MAIA, *TWO_LEELA]:
        j = NETWORKS.index(judge)
        others = np.arange(13) != j
        with np.load(FOLDER / f"grade_{judge}.npz") as z:
            visits, values = np.split(z["visits"], cut), np.split(z["values"], cut)
        same = np.array([np.mean([(n[k] == n.max()) / (n == n.max()).sum() for n, k in zip(visits, row)]) for row in chosen])
        value = np.array([np.mean([v[k] for v, k in zip(values, row)]) for row in chosen])
        like = (moves == moves[j]).mean(1)
        a, b, c, d = (stats.spearmanr(x[others], y[others]).statistic for x in (same, value) for y in (like, t))
        print(f"{judge:12}      {a:+.2f}                     {b:+.2f}              {c:+.2f}                     {d:+.2f}")


def effort():
    """correctly ordered pairs by mean loss with other numbers of visits per move"""
    agents, _, chosen, cut = stored()
    print("mean loss: correctly ordered pairs of the 13 networks and of all agents, by the visits per move")
    for name, judges in (("four Maia", FOUR_MAIA), ("two Leela", TWO_LEELA)):
        for each in (1, 5, 25, 100):
            files = [FOLDER / (f"grade_{j}.npz" if each == 25 else f"values{each}_{j}.npz") for j in judges]
            if not all(f.exists() for f in files):
                continue
            scores = []
            for judge, file in zip(judges, files):
                with np.load(file) as z:
                    values = np.split(z["values"], cut)
                x = np.array([[v[k] for v, k in zip(values, row)] for row in chosen], float)
                x -= x[[i for i, a in enumerate(agents) if a in NETWORKS and a not in FOUR_MAIA + TWO_LEELA]].mean(0)
                x[agents.index(judge)] = np.nan  # no network judges itself
                scores.append(x.mean(1))
            s, out = np.nanmean(scores, 0), []
            for group in (NETWORKS, agents):
                t = strength(group)
                right = [(s[i] - s[k]) * (t[i] - t[k]) > 0 for i, k in combinations(range(len(group)), 2) if t[i] != t[k]]
                out.append(f"{100 * np.mean(right):.0f}%")
            print(f"  {name}, {each:3} visits per move: {out[0]:>4} {out[1]:>4}")


def smaller():
    """right pairs of all agents by the four Maia judges, in 1,000 random parts of the positions and openings"""
    agents, _, chosen, cut = stored()
    index, n = {x: i for i, x in enumerate(agents)}, chosen.shape[1]
    reference = [index[x] for x in NETWORKS if x not in FOUR_MAIA + TWO_LEELA]
    games = [g for name in ("tournament", "tournament_stockfish") for g in load(name)["games"]]
    white, black = np.array([[index[w], index[b]] for w, b, *_ in games]).T
    opening, result = np.array([[o, (r + 1) / 2] for *_, o, r, _ in games]).T
    opening, i, k = opening.astype(int), *np.array(list(combinations(range(len(agents)), 2))).T

    def points(use):
        w = use[opening]
        won = np.bincount(white, w * result, len(agents)) + np.bincount(black, w * (1 - result), len(agents))
        return won / (np.bincount(white, w, len(agents)) + np.bincount(black, w, len(agents)))

    def panel(what):
        scores = []
        for judge in FOUR_MAIA:
            with np.load(FOLDER / f"grade_{judge}.npz") as z:
                rows = np.split(z[what], cut)
            credit = [(v == v.max()) / (v == v.max()).sum() for v in rows] if what == "visits" else rows
            x = np.array([[c[k] for c, k in zip(credit, row)] for row in chosen], float)
            x -= x[reference].mean(0)
            x[index[judge]] = np.nan  # no network judges itself
            scores.append(x)
        return np.nanmean(scores, 0)

    def right(grade, t):
        d = t[i] - t[k]
        return 100 * ((grade[i] - grade[k]) * d > 1e-12)[d != 0].mean()

    rules, rng = (panel("visits"), panel("values")), np.random.default_rng(1)
    text = lambda x: f"{np.mean(x):.0f}% [{np.percentile(x, 2.5):.0f}, {np.percentile(x, 97.5):.0f}]"
    print("right pairs of all agents, four Maia judges: mean and range of 95% of 1,000 random parts")
    for positions, openings in ((n, 50), (1000, 50), (500, 50), (100, 50), (n, 25), (n, 10), (500, 10)):
        found = []
        for _ in range(1000 if (positions, openings) != (n, 50) else 1):
            use = np.zeros(50)
            use[rng.choice(50, openings, replace=False)] = 1
            some, t = rng.choice(n, positions, replace=False), points(use)
            found.append([right(x[:, some].mean(1), t) for x in rules])
        same, loss = np.array(found).T
        print(f"  {positions:5,} positions, {openings} openings: same move {text(same)}, mean loss {text(loss)}; mean loss better in {100 * np.mean(loss > same):.1f}%")


def search(judges, efforts):
    import chess_search as cs

    boards, played = [as_board(x) for *_, x in load("positions")], [set(x) for x in zip(*load("moves").values())]
    for judge in judges:
        for each in efforts:
            start = time.time()
            np.savez_compressed(FOLDER / f"values{each}_{judge}.npz", values=cs.separate(cs.Network(judge), boards, each, played, game=True))
            print(judge, each, f"{time.time() - start:.0f} s", flush=True)


def lc0(judges):
    """the best move of a search with 100 nodes, and the value of every played move after a separate one with 25"""
    boards, played = [as_board(x) for *_, x in load("positions")], [sorted(set(x)) for x in zip(*load("moves").values())]
    for judge in judges:
        start, rows, engine = time.time(), [], chess.engine.SimpleEngine.popen_uci(a.engine, stderr=-3)
        engine.configure({"WeightsFile": str(WEIGHTS / f"{judge}.pb.gz"), "Threads": 1, "MinibatchSize": 1, "MaxPrefetch": 0, "ScoreType": "Q"})
        look = lambda b, nodes: engine.analyse(b, chess.engine.Limit(nodes=nodes), game=object())
        for b, moves in zip(boards, played):
            value = {}
            for u in moves:
                c = b.copy()
                c.push_uci(u)
                over = ended(c) is not None
                value[u] = float(c.is_checkmate()) if over else look(c, 25)["score"].pov(b.turn).score(mate_score=10_000) / 10_000
            rows.append([look(b, 100)["pv"][0].uci(), value])
        engine.quit()
        (FOLDER / f"lc0_{judge}.json").write_text(json.dumps(rows))
        print(judge, f"{time.time() - start:.0f} s", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=("table", "likeness", "effort", "smaller", "search", "lc0"))
    p.add_argument("judges", nargs="*", metavar="JUDGE")
    p.add_argument("--each", type=int, nargs="+", default=[1, 5, 100])
    p.add_argument("--folder", default="full_board")
    p.add_argument("--engine")
    a = p.parse_args()
    FOLDER = HERE / "data" / a.folder
    if a.command == "search":
        search(a.judges, a.each)
    elif a.command == "lc0":
        lc0(a.judges)
    else:
        {"table": table, "likeness": likeness, "effort": effort, "smaller": smaller}[a.command]()
