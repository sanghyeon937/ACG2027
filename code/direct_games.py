"""Direct games between agents that play without search: Sects. 5.1 and 5.3.

Every agent of one group plays every agent of the other from random starts, twice from each with colors swapped.

python code/direct_games.py          prints the points from results/direct_games.csv
python code/direct_games.py --run    plays all games again and writes that file (gcc, about 1 minute on two cores)
"""

import sys
from two_games import *

# the two groups, agents per group, starts, first seed
MATCHES = {
    "Experiment 1, AlphaZero-style against PPO": ("exp1/{}_az_{}", "exp1/{}_ppo_{}", 8, 500, 9101),
    "Experiment 2, AlphaZero-style against PPO": ("exp2/{}_az_{}", "exp2/{}_ppo_{}", 6, 500, 9101),
    "Short training, AlphaZero-style against PPO": ("exp3/{}_az_short_{}", "exp3/{}_ppo_short_{}", 9, 100, 9101),
    "Entropy coefficient 0.005 against 0.2": ("entropy/{}_ppo_0.005_{}", "entropy/{}_ppo_0.2_{}", 9, 200, 40000),
}


def play(job):
    match, game, i, j = job
    a, b, _, starts, seed = MATCHES[match]
    a, b = a.format(game, i), b.format(game, j)
    seed += 100 * (i - 1) + j - 1
    files = [NETWORKS / f"{agent}.net" for agent in (a, b)]
    return [*job, *run(a, "match", *files, starts, seed, RANDOM_MOVES[game]).split()]


if __name__ == "__main__":
    if "--run" in sys.argv:
        jobs = []
        for match, (_, _, n, _, _) in MATCHES.items():
            jobs += [(match, g, i, j) for g in GAMES for i in range(1, n + 1) for j in range(1, n + 1)]
        header = ["match", "game", "agent of the first group", "of the second", "won", "drawn", "lost"]
        write_csv("direct_games.csv", header, parallel(play, jobs))
    table = read_csv("direct_games.csv")
    for match in MATCHES:
        print(f"{match}: points (a draw counts half)")
        shares = []
        for g in GAMES:
            rows = [r for r in table if (r["match"], r["game"]) == (match, g)]
            won, drawn, lost = (sum(int(r[k]) for r in rows) for k in ("won", "drawn", "lost"))
            shares.append(100 * (won + drawn / 2) / (won + drawn + lost))
            print(f"  {GAMES[g]:14}{shares[-1]:.1f}% to {100 - shares[-1]:.1f}% in {won + drawn + lost:,} games")
        print(f"  {'mean':14}{np.mean(shares):.1f}% to {100 - np.mean(shares):.1f}%")
