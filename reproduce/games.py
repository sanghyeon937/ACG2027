"""Direct games without search between the agents (Sect. 5.1): share of points of the AlphaZero-style agents.

Every pair of one AlphaZero-style and one PPO agent plays random starts twice, with swapped colors: 500 starts in
Experiments 1 and 2, with the seeds of two_games/runner.py, and 100 starts in Experiment 3 (short training against
short, long against long). A draw counts half. The seeds of the paper's games in Experiment 3 are not stored here, so
there the shares can differ by a few tenths.
Compiles the program of the paper and plays the games again. Needs gcc and numpy.
usage: python reproduce/games.py [number of processes]
"""

import os, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
import numpy as np

H = os.path.dirname(os.path.abspath(__file__)) + "/../"
NET = H + "two_games/networks/"
GAMES = {
    "c4": ("Connect Four", 1, 20),
    "ot": ("Othello", 2, 16),
}  # name, number in the C program, most random moves at the start
CASES = [
    ("Experiment 1", "{}_{}_{}", 128, 8, 500),
    ("Experiment 2", "{}w_{}_{}", 256, 6, 500),
    ("Experiment 3, long", "exp3/{}_{}H_{}", 128, 9, 100),
    ("Experiment 3, short", "exp3/{}_{}L_{}", 128, 9, 100),
]


def points(x):
    tmp, g, form, h, i, j, starts = x
    f = lambda m, k: NET + form.format(g, m, k) + ".net"
    o = subprocess.run(
        [f"{tmp}/{g}{h}", "match", f("z", i), f("p", j), str(starts), str(9000 + 100 * i + j), str(GAMES[g][2])],
        check=True,
        capture_output=True,
        text=True,
    )
    won, drawn, lost = map(float, o.stdout.split())
    assert won + drawn + lost == 2 * starts
    return won + drawn / 2


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        for g in GAMES:
            for h, source in ((128, "gxk.c"), (256, "gxw.c")):
                subprocess.run(
                    [
                        "gcc",
                        "-O3",
                        "-march=native",
                        "-ffast-math",
                        f"-DGAME={GAMES[g][1]}",
                        f"-DHID={h}",
                        "-o",
                        f"{tmp}/{g}{h}",
                        H + "two_games/" + source,
                        "-lm",
                    ],
                    check=True,
                    capture_output=True,
                )
        with ThreadPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else os.cpu_count()) as ex:
            for name, form, h, n, starts in CASES:
                S = [
                    100
                    * np.mean(
                        list(
                            ex.map(
                                points,
                                [(tmp, g, form, h, i, j, starts) for i in range(1, n + 1) for j in range(1, n + 1)],
                            )
                        )
                    )
                    / (2 * starts)
                    for g in GAMES
                ]
                print(
                    f"{name:20} Connect Four {S[0]:.1f}%, Othello {S[1]:.1f}%, mean {np.mean(S):.1f}% (PPO {100 - np.mean(S):.1f}%); {2 * starts * n * n} games each",
                    flush=True,
                )
