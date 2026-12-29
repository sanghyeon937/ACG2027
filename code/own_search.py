"""An agent's own search as the judge: Sect. 5.1 and Fig. 2a (Experiments 1 and 2, 56 agents).

python code/own_search.py          prints the numbers from results/own_search.csv
python code/own_search.py --run    grades all agents again and writes that file (gcc, about 30 minutes on two cores)
"""

import sys
from two_games import *

RUNS = {"exp1": 8, "exp2": 6}  # agents per method and game
CONDITIONS = [(e, g) for g in GAMES for e in RUNS]
LEVELS = (0.45, 0.60, 0.75, 0.90)  # mean top probability after rescaling
SCORES = ["games: accuracy", "games: own search 100", "games: own search 1000", "games: own search 100, no win check"]
SCORES += ["random: accuracy", "random: top probability", "random: own search 100", "random: own search 1000"]
SCORES += ["random: own search 100, win check"] + [f"random: own search 100, matched {x:.2f}" for x in LEVELS]
SCORES += ["random: other judges 100", "random: shared mistakes, own search", "random: shared mistakes, other judges"]
SCORES += ["games: other judges 100", "games: PPO judges 100"]


def grade(agent):
    """An agent's scores (all but the last five), and its moves and its table as a judge: in the random positions and in
    those from own games."""
    experiment, game, method, i = agent
    network = f"{experiment}/{game}_{method}_{i}"
    checked = "search-wins" if game == "connect4" else "search"  # the search with the win check
    own = lambda visits, move: pick(same_move(visits), move).mean()

    positions = POSITIONS / f"{game}_{experiment}_games.set"
    P, searches = search(network, positions, 100, 1000, command=checked)
    move = P.argmax(1)
    scores = [pick(right_moves(game, positions), move).mean()] + [own(N, move) for N, _ in searches]
    scores += [own(search(network, positions, 100)[1][0][0], move)]
    games = move, same_move(searches[0][0])

    positions = POSITIONS / f"{game}_random.set"
    P, searches = search(network, positions, 100, 1000)
    move = P.argmax(1)
    scores += [pick(right_moves(game, positions), move).mean(), P.max(1).mean()]
    scores += [own(N, move) for N, _ in searches]
    scores += [own(search(network, positions, 100, command=checked)[1][0][0], move)]
    scores += [own(N, move) for N in matched(network, positions, 100, LEVELS)]
    return scores, (move, same_move(searches[0][0])), games


def grade_all():
    agents = [(e, g, m, i) for e, g in CONDITIONS for m in ("ppo", "az") for i in range(1, RUNS[e] + 1)]
    graded = dict(zip(agents, parallel(grade, agents)))
    lines = []
    for agent, (scores, (move, table), (game_move, _)) in graded.items():
        wrong = ~pick(right_moves(agent[1], POSITIONS / f"{agent[1]}_random.set"), move)
        judges = {a: x for a, x in graded.items() if a[:2] == agent[:2] and a != agent}
        own, others = pick(table, move), np.mean([pick(t, move) for _, (_, t), _ in judges.values()], 0)
        scores += [others.mean(), (own * wrong).mean(), (others * wrong).mean()]
        seen = {a: pick(t, game_move).mean() for a, (_, _, (_, t)) in judges.items()}  # positions from own games
        scores += [np.mean(list(seen.values())), np.mean([x for a, x in seen.items() if a[2] == "ppo"])]
        lines.append([*agent, *(f"{100 * x:.4f}" for x in scores)])
    write_csv("own_search.csv", ["experiment", "game", "method", "run", *SCORES], lines)


def wins_at_once():
    """share of the random Connect Four positions in which some move completes four in a row"""
    stones = np.fromfile(POSITIONS / "connect4_random.set", np.uint8).reshape(-1, 72)[:, :16].copy().view("<u8")
    mine, both = stones[:, 0], stones[:, 0] | stones[:, 1]
    found = np.zeros(len(stones), bool)
    for column in range(7):  # 7 bits per column, the lower 6 are cells
        stone = (both + np.uint64(1 << 7 * column)) & np.uint64(63 << 7 * column)
        for step in (1, 6, 7, 8):
            two = (mine | stone) & ((mine | stone) >> np.uint64(step))
            found |= (stone > 0) & ((two & (two >> np.uint64(2 * step))) > 0)
    return found.mean()


if __name__ == "__main__":
    if "--run" in sys.argv:
        grade_all()
    table = read_csv("own_search.csv")
    title = lambda e, g: f"  {GAMES[g] + ', Exp. ' + e[3]:23}"

    def scores(e, g, column):
        """scores of the AlphaZero-style and of the PPO agents"""
        find = lambda m: [r for r in table if (r["experiment"], r["game"], r["method"]) == (e, g, m)]
        return [np.array([float(r[column]) for r in find(m)]) for m in ("az", "ppo")]

    print("Random positions (Sect. 4)")
    for g in GAMES:
        record = np.fromfile(POSITIONS / f"{g}_random.set", np.uint8).reshape(-1, 72)
        right, legal = record[:, 20:28].copy().view("<i4").T
        print(f"  {GAMES[g]:14}{len(record):,}, several right moves in {100 * (right > 1).mean():.0f}%; ", end="")
        print(f"{100 * legal.mean():.0f} visits in separate searches with 100 visits per move")
    print(f"Connect Four positions in which some move wins at once: {100 * wins_at_once():.0f}%")

    print("\nFig. 2a: AlphaZero-style minus PPO in points [95% interval], and correctly ordered pairs")
    print(f"{'':25}{'true':22}{'own search, 100':22}{'own search, 1,000':22}pairs")
    parts = [("Random positions", "random", "", CONDITIONS)]
    parts += [("Random positions, win check", "random", ", win check", CONDITIONS[:2])]
    parts += [("Own games (Connect Four: win check)", "games", "", CONDITIONS)]
    parts += [("Own games, no win check", "games", ", no win check", CONDITIONS[:2])]
    for name, where, check, conditions in parts:
        print(name)
        for e, g in conditions:
            true = scores(e, g, f"{where}: accuracy")
            seen = [scores(e, g, f"{where}: own search {n}{check}") for n in ((100,) if check else (100, 1000))]
            print(title(e, g) + f"{text(gap(*true)):22}" + "".join(f"{text(gap(*s)):22}" for s in seen), end="")
            print(" " * 22 * bool(check) + ", ".join(f"{pairs(*true, *s)}/{RUNS[e] ** 2}" for s in seen))

    print("\nOther agents as judges, 100 visits: gap and pairs")
    print(f"{'':25}{'random positions, all':31}{'own games, all':31}own games, PPO judges only")
    for e, g in CONDITIONS:
        line = title(e, g)
        for column in ("random: other judges 100", "games: other judges 100", "games: PPO judges 100"):
            true, seen = scores(e, g, column.split(":")[0] + ": accuracy"), scores(e, g, column)
            line += f"{text(gap(*seen))}  {pairs(*true, *seen)}/{RUNS[e] ** 2}".ljust(31)
        print(line.rstrip())

    print("\nWhy: random positions, 100 visits")
    print(f"{'':25}{'accuracy':16}{'top probability':18}{'wrong moves that own search / others pick, too':48}", end="")
    print("share of the bias")
    print(f"{'':25}{'AZ, PPO':16}{'AZ, PPO':18}{'AZ':24}{'PPO':24}from shared mistakes")
    for e, g in CONDITIONS:
        true, seen, top = (scores(e, g, f"random: {x}") for x in ("accuracy", "own search 100", "top probability"))
        own, others = (scores(e, g, f"random: shared mistakes, {x}") for x in ("own search", "other judges"))
        print(title(e, g) + f"{true[0].mean():.1f}%, {true[1].mean():.1f}%".ljust(16), end="")
        print(f"{top[0].mean():.0f}%, {top[1].mean():.0f}%".ljust(18), end="")
        for t, a, b in zip(true, own, others):
            print(f"{(100 * a / (100 - t)).mean():.1f}% / {(100 * b / (100 - t)).mean():.1f}%".ljust(24), end="")
        print(f"{100 * gap(*own)[0] / (gap(*seen)[0] - gap(*true)[0]):.0f}%")

    print("\nOwn search with the mean top probability set to " + ", ".join(f"{100 * x:.0f}" for x in LEVELS) + "%")
    for e, g in CONDITIONS:
        seen = [scores(e, g, f"random: own search 100, matched {x:.2f}") for x in LEVELS]
        print(title(e, g) + "".join(f"{gap(*s)[0]:+6.1f}" for s in seen))
