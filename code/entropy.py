"""One training setting is enough: Sect. 5.1 and Fig. 2b (90 PPO agents that differ only in the entropy coefficient).

python code/entropy.py          prints the numbers from results/entropy.csv (and results/remedies.npz)
python code/entropy.py --run    grades all agents again and writes entropy.csv (gcc, about 2 minutes on two cores)
"""

import sys
from two_games import *

COEFFICIENTS = ("0.005", "0.02", "0.05", "0.1", "0.2")
SCORES = ["accuracy", "top probability", "own search 100"]


def grade(agent):
    game, coefficient, i = agent
    positions = POSITIONS / f"{game}_random.set"
    P, ((visits, _),) = search(f"entropy/{game}_ppo_{coefficient}_{i}", positions, 100)
    move = P.argmax(1)
    scores = pick(right_moves(game, positions), move), P.max(1), pick(same_move(visits), move)
    return [*agent, *(f"{100 * x.mean(dtype=float):.4f}" for x in scores)]


if __name__ == "__main__":
    if "--run" in sys.argv:
        agents = [(g, c, i) for g in GAMES for c in COEFFICIENTS for i in range(1, 10)]
        write_csv("entropy.csv", ["game", "coefficient", "run", *SCORES], parallel(grade, agents))
    table = read_csv("entropy.csv")
    experiment3 = np.load(RESULTS / "remedies.npz")
    print("PPO agents, means in %; last column: pairs of one PPO agent and one short-trained AlphaZero-style agent of")
    print("Experiment 3 that own search orders like the accuracies of the two groups")
    for g in GAMES:
        az, az_own = 100 * experiment3[f"{g}|accuracy"], 100 * np.diag(experiment3[f"{g}|same move 100"])
        scores = {}  # coefficient -> accuracy, top probability and own-search score of nine agents
        print(f"\n{GAMES[g]}")
        print(f"  {'coefficient':14}{'accuracy':11}{'top probability':18}{'own search':13}pairs with AlphaZero-style")
        for c in COEFFICIENTS:
            rows = [r for r in table if (r["game"], r["coefficient"]) == (g, c)]
            scores[c] = accuracy, top, own = np.array([[float(r[k]) for r in rows] for k in SCORES])
            right = pairs(az[27:], accuracy, az_own[27:], own)
            print(f"  {c:14}{accuracy.mean():<11.1f}{top.mean():<18.1f}{own.mean():<13.1f}{right}/81")
        low, high = scores[COEFFICIENTS[0]], scores[COEFFICIENTS[-1]]
        print("  largest minus smallest coefficient: ", end="")
        print(f"accuracy {text(gap(high[0], low[0]))}, own search {text(gap(high[2], low[2]))}")
        accuracy, top, own = np.concatenate(list(scores.values()), 1)
        rank = lambda x: f"{stats.spearmanr(own, x).statistic:.2f}"
        print(f"  rank correlation of own search with the top probability {rank(top)}, with accuracy {rank(accuracy)}")
