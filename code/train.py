"""How the 218 agents and the positions of Connect Four and Othello were made.

The files in data/networks/ and data/positions/ come from these settings. Training amplifies the smallest differences in
rounding, so another processor or compiler gives slightly different networks for the same seed.

  python code/train.py agent NAME OUT.net              trains one agent, named by its file in data/networks/, for
                                                       example exp1/connect4_ppo_1, exp3/othello_az_short_9 or
                                                       entropy/connect4_ppo_0.2_1
  python code/train.py random GAME OUT.set             draws the random positions (GAME: connect4 or othello)
  python code/train.py games EXPERIMENT GAME OUT.set   draws positions from the own games of the agents (exp1 or exp2)
"""

import sys, tempfile
from two_games import *

VISITS = 64  # per move in the training of the AlphaZero-style agents
ENTROPY = "0.02"  # entropy coefficient of PPO
STONES = {"connect4": (12, 24), "othello": (16, 25)}  # on the board in the graded positions
SEED = {("connect4", "ppo"): 6100, ("connect4", "az"): 6200, ("othello", "ppo"): 6300, ("othello", "az"): 6400}
LONG = {"ppo": 10_000_000, "az": 3_000_000}  # self-play moves in Experiment 1 and in long training
SHORT = {("connect4", "ppo"): 3_333_333, ("connect4", "az"): 1_000_000}
SHORT |= {("othello", "ppo"): 333_333, ("othello", "az"): 100_000}


def settings(name):
    """seed, self-play moves, and entropy coefficient (PPO) or visits per move (AlphaZero-style)"""
    experiment, rest = name.split("/")
    game, method, *middle, i = rest.split("_")
    parameter = ENTROPY if method == "ppo" else VISITS
    if experiment == "exp1":
        seed, moves = SEED[game, method], LONG[method]
    elif experiment == "exp2":
        seed, moves = SEED[game, method] + 50, {"ppo": 30_000_000, "az": 10_000_000}[method]
    elif experiment == "exp3":
        short = middle[0] == "short"
        seed = 40000 + 1000 * short + 5000 * (method == "ppo")
        moves = SHORT[game, method] if short else LONG[method]
    else:  # entropy
        seed, moves, parameter = {"connect4": 992000, "othello": 991000}[game], SHORT[game, "ppo"], middle[0]
    return seed + int(i), moves, parameter


def train(name, out):
    game, method = name.split("/")[1].split("_")[:2]
    run(name, "train", method, *settings(name), RANDOM_MOVES[game], out)


def draw(jobs, shuffle, count, out):
    """Collects the positions of all jobs, removes repeated ones and shuffles them. A job: name of a network, seed,
    number of positions, and, for its own games, its file and the most random moves at the start."""
    with tempfile.TemporaryDirectory() as folder:

        def one(job):
            name, seed, n, *games = job
            file = Path(folder) / str(seed)
            run(name, "draw", file, seed, n, *STONES[name.split("/")[1].split("_")[0]], *games)
            return np.fromfile(file, np.uint8).reshape(-1, 72)

        P = np.concatenate(parallel(one, jobs))
    first = np.sort(np.unique(P[:, :16], axis=0, return_index=True)[1])
    P = P[first][np.random.default_rng(shuffle).permutation(len(first))][:count]
    P.tofile(out)
    print(f"{len(P):,} positions written to {out}")


def draw_random(game, out):
    """4,300 positions for each of three seeds, of which 12,000 are kept"""
    seed = {"connect4": 8100, "othello": 8300}[game]
    draw([(f"exp1/{game}", seed + s, 4300) for s in (1, 2, 3)], 8800 + (game == "othello"), 12000, out)


def draw_games(experiment, game, out):
    """500 positions from the own games of every agent"""
    jobs = []
    for i in range(1, {"exp1": 8, "exp2": 6}[experiment] + 1):
        for method in ("az", "ppo"):
            name = f"{experiment}/{game}_{method}_{i}"
            jobs.append((name, settings(name)[0] + 500, 500, NETWORKS / f"{name}.net", RANDOM_MOVES[game]))
    draw(jobs, 8900 + (game == "othello"), None, out)


if __name__ == "__main__":
    command, *arguments = sys.argv[1:] or [""]
    commands = {("agent", 2): train, ("random", 2): draw_random, ("games", 3): draw_games}
    if (command, len(arguments)) not in commands:
        sys.exit(__doc__)
    commands[command, len(arguments)](*arguments)
