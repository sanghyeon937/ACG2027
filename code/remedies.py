"""One judge, separate searches, mean loss: Sect. 5.3 and Table 3 (Experiment 3, 72 agents).

python code/remedies.py          prints the numbers from results/remedies.npz (about 15 seconds)
python code/remedies.py --run    grades all agents again and writes that file (gcc, about 25 minutes on two cores)
"""

import sys
from two_games import *

GROUPS = ["ppo_long", "ppo_short", "az_long", "az_short"]  # method and training, nine agents each
AGENTS = [f"{group}_{i}" for group in GROUPS for i in range(1, 10)]
MEMBERS = {group: np.arange(9 * k, 9 * k + 9) for k, group in enumerate(GROUPS)}
METHODS = [(az, ppo) for az in GROUPS[2:] for ppo in GROUPS[:2]]  # comparisons of the two methods
CLOSE = [("az_long", "ppo_long"), ("az_short", "ppo_short"), ("az_short", "ppo_long")]  # those of criteria C4 to C7
TOLERANCES = (0.02, 0.05, 0.1, 0.2, 0.3)
LEVELS = (0.45, 0.60, 0.75, 0.90)
RESAMPLES = 1500


def judge(job):
    """An agent's moves, its mean top probability, and for every rule its table as a judge: position x move -> score"""
    game, agent = job
    network, positions = f"exp3/{game}_{agent}", POSITIONS / f"{game}_random.set"
    P, searches = search(network, positions, 100, 700)
    tables = {f"same move {n}": same_move(N) for n, (N, _) in zip((100, 700), searches)}
    N, Q = searches[1]
    best = Q[np.arange(len(N)), N.argmax(1)][:, None]  # value of the most visited move
    tables["one search, tolerance"] = (N > 0) & (best - Q <= np.float32(0.1))
    value = rows(network, "separate", positions, 100)
    best = value.max(1, keepdims=True)
    tables |= {f"separate, tolerance {t}": value >= best - np.float32(t) for t in TOLERANCES}
    tables["mean loss"] = value - best
    tables["equal probabilities"] = same_move(search(network, positions, 100, command="search-equal")[1][0][0])
    tables |= {f"matched {x:.2f}": same_move(N) for x, N in zip(LEVELS, matched(network, positions, 100, LEVELS))}
    return P.argmax(1), P.max(1).mean(), {rule: t.astype(np.float32) for rule, t in tables.items()}


def grade_all():
    """scores[game|rule]: agent x judge; own search is on the diagonal"""
    scores = {}
    for g in GAMES:
        moves, top, tables = zip(*parallel(judge, [(g, a) for a in AGENTS]))
        right = right_moves(g, POSITIONS / f"{g}_random.set")
        scores[f"{g}|accuracy"] = np.array([pick(right, move).mean() for move in moves])
        scores[f"{g}|top probability"] = np.array(top)
        for rule in tables[0]:
            scores[f"{g}|{rule}"] = np.array([[pick(t[rule], m).mean(dtype=float) for t in tables] for m in moves])
    np.savez_compressed(RESULTS / "remedies.npz", **scores)


def share(scores, accuracy, weight, judges):
    """Correctly ordered pairs in %, averaged over the comparisons in which the AlphaZero-style group is more accurate
    and those in which the PPO group is.

    scores[game]: agent x judge, NaN if the agent is the judge; weight: how often each agent is in the sample;
    judges[game]: weight of each judge"""
    right, total = {"az": 0, "ppo": 0}, {"az": 0, "ppo": 0}
    for g in GAMES:
        for a, b in METHODS:
            if accuracy[g][MEMBERS[a]].mean() < accuracy[g][MEMBERS[b]].mean():
                a, b = b, a
            x, y = scores[g][MEMBERS[a]][:, None], scores[g][MEMBERS[b]][None]
            w = weight[g][MEMBERS[a]][:, None, None] * weight[g][MEMBERS[b]][None, :, None] * judges[g]
            w = w * ~np.isnan(x + y)
            method = a.split("_")[0]
            right[method] += (w * np.where(w > 0, (x > y) + 0.5 * (x == y), 0)).sum()
            total[method] += w.sum()
    return np.mean([100 * right[m] / total[m] for m in right])


def table3(scores, accuracy, weight):
    """own search, one other agent (mean over all), the most accurate agent, all other agents together"""
    other = {g: np.where(np.eye(36, dtype=bool), np.nan, scores[g]) for g in GAMES}
    own = {g: np.diag(scores[g])[:, None] for g in GAMES}
    best = {g: np.eye(36)[np.argmax(np.where(weight[g] > 0, accuracy[g], 0))] for g in GAMES}
    together = {}
    for g in GAMES:
        w = weight[g] * ~np.eye(36, dtype=bool)
        together[g] = ((scores[g] * w).sum(1) / w.sum(1))[:, None]
    one = {g: np.ones(1) for g in GAMES}
    judges = [(own, one), (other, weight), (other, best), (together, one)]
    return [share(s, accuracy, weight, j) for s, j in judges]


if __name__ == "__main__":
    if "--run" in sys.argv:
        grade_all()
    Z = np.load(RESULTS / "remedies.npz")
    accuracy = {g: Z[f"{g}|accuracy"] for g in GAMES}
    scores = lambda rule: {g: Z[f"{g}|{rule}"] for g in GAMES}
    once = {g: np.ones(36) for g in GAMES}
    others = lambda table: (table.sum(1) - np.diag(table)) / 35  # mean score from all other agents
    points = lambda x, a, b: 100 * (x[MEMBERS[a]].mean() - x[MEMBERS[b]].mean())  # group a minus group b

    print("Table 3: correctly ordered pairs of different methods in % [95% interval over training runs]")
    rng, samples = np.random.default_rng(11), []
    for _ in range(RESAMPLES):  # nine training runs drawn again from every group; they are both graded and judges
        draw = lambda: np.bincount(np.concatenate([rng.choice(m, 9) for m in MEMBERS.values()]), minlength=36)
        samples.append({g: draw() for g in GAMES})
    print(f"  {'rule, visits':32}{'own search':16}{'one other':16}{'most accurate':16}all others")
    lines = {"same move, 100": "same move 100", "same move, 700": "same move 700"}
    lines |= {"separate search, 700": "separate, tolerance 0.1", "mean loss, 700": "mean loss"}
    lines |= {"one search with tolerance, 700": "one search, tolerance"}
    for name, rule in lines.items():
        value = table3(scores(rule), accuracy, once)
        low, high = np.percentile([table3(scores(rule), accuracy, s) for s in samples], [2.5, 97.5], axis=0)
        print(f"  {name:32}" + "".join(f"{v:.0f} [{a:.0f}, {b:.0f}]".ljust(16) for v, a, b in zip(value, low, high)))
    exact = {g: accuracy[g][:, None] for g in GAMES}
    print(f"  the accuracies themselves: {share(exact, accuracy, once, {g: np.ones(1) for g in GAMES}):.0f}")
    print("  separate searches with other tolerances (Sect. 6):")
    for t in TOLERANCES:
        value = table3(scores(f"separate, tolerance {t}"), accuracy, once)
        print(f"  {t:<32}" + "".join(f"{v:<16.0f}" for v in value))

    print("\nMean accuracy and mean top probability in %")
    for name, value in (("accuracy", accuracy), ("top probability", scores("top probability"))):
        for g in GAMES:
            means = ", ".join(f"{group} {100 * value[g][m].mean():.1f}" for group, m in MEMBERS.items())
            print(f"  {name + ', ' + GAMES[g]:31}{means}")

    print("\nOwn search, long against short training of one method: correctly ordered pairs")
    for rule in ("same move 100", "separate, tolerance 0.1", "mean loss"):
        line = f"  {rule:26}"
        for g in GAMES:
            own, right = np.diag(scores(rule)[g]), 0
            for method in ("ppo", "az"):
                long, short = MEMBERS[f"{method}_long"], MEMBERS[f"{method}_short"]
                right += pairs(accuracy[g][long], accuracy[g][short], own[long], own[short])
            line += f"{GAMES[g]} {right}/162".ljust(23)
        print(line.rstrip())

    print("\nBias: seen minus true gap, AlphaZero-style minus PPO, in points")
    print("  A: both long training, B: both short, C: AlphaZero-style short, PPO long")
    print(f"  {'':38}{'Connect Four':21}Othello")
    print(f"  {'rule':26}{'judge':12}" + "".join(f"{x:7}" for x in "ABCABC") + "within 2 points")
    lines = ["same move 100", "separate, tolerance 0.1", "equal probabilities", *(f"matched {x:.2f}" for x in LEVELS)]
    for rule in lines:
        for who, seen in (("own search", np.diag), ("all others", others)):
            bias = [points(seen(scores(rule)[g]) - accuracy[g], a, b) for g in GAMES for a, b in CLOSE]
            print(f"  {rule:26}{who:12}" + "".join(f"{x:<+7.1f}" for x in bias) + f"{sum(np.abs(bias) <= 2)} of 6")

    print("\nJudges favor their own method: gap seen by AlphaZero-style minus gap seen by PPO judges, in points")
    for rule in ("same move 100", "separate, tolerance 0.1"):
        difference = []
        for g in GAMES:
            table = np.where(np.eye(36, dtype=bool), np.nan, scores(rule)[g])
            seen = np.nanmean(table[:, 18:], 1) - np.nanmean(table[:, :18], 1)  # AlphaZero-style minus PPO judges
            difference.append(100 * (seen[18:].mean() - seen[:18].mean()))
        print(
            f"  {rule:26}Connect Four {difference[0]:.1f}, Othello {difference[1]:.1f}, mean {np.mean(difference):.1f}"
        )

    print("\nSeparate searches by all other agents: score minus accuracy, in points (Sect. 6)")
    for g in GAMES:
        low = 100 * (others(scores("separate, tolerance 0.1")[g]) - accuracy[g])
        print(f"  {GAMES[g]:14}" + ", ".join(f"{k} {low[m].mean():.1f}" for k, m in MEMBERS.items()))
