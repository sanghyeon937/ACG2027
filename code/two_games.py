"""Shared by the scripts on Connect Four and Othello: runs two_games.c, grades moves, compares groups of agents.

A network is named by its file in data/networks/, for example exp1/connect4_ppo_1.
"""

import csv, os, subprocess, sys, tempfile, threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent.parent
NETWORKS, POSITIONS, RESULTS = HERE / "data" / "networks", HERE / "data" / "positions", HERE / "results"
GAMES = {"connect4": "Connect Four", "othello": "Othello"}
MOVES = {"connect4": 7, "othello": 36}
RANDOM_MOVES = {"connect4": 20, "othello": 16}  # most random moves at the start of a game
UNITS = {"exp1": 128, "exp2": 256, "exp3": 128, "entropy": 128}  # in each of the two hidden layers
lock = threading.Lock()


# ---------------------------------------------------------------- two_games.c


def program(game, units):
    """two_games.c, compiled into build/ if needed"""
    source, out = HERE / "code" / "two_games.c", HERE / "build" / f"{game}_{units}"
    with lock:
        if not out.exists() or out.stat().st_mtime < source.stat().st_mtime:
            out.parent.mkdir(exist_ok=True)
            command = ["gcc", "-O3", "-ffast-math", f"-DGAME={1 + (game == 'othello')}", f"-DHIDDEN={units}"]
            command += ["-o", out, source, "-lm"]
            try:
                if subprocess.run([*command, "-march=native"], capture_output=True).returncode:
                    subprocess.run(command, check=True)  # a compiler without -march=native
            except FileNotFoundError:
                sys.exit("This needs gcc.")
    return out


def run(network, command, *arguments):
    """Runs a command of two_games.c, compiled for the game and the size of this network; returns what it prints."""
    experiment, name = network.split("/")
    call = [program(name.split("_")[0], UNITS[experiment]), command, *map(str, arguments)]
    r = subprocess.run(call, capture_output=True, text=True)
    if r.returncode:
        sys.exit(f"two_games.c {command} {network}: {r.stderr.strip()}")
    return r.stdout


def rows(network, command, positions, *arguments):
    """what a command writes for a network: one row per position"""
    with tempfile.TemporaryDirectory() as folder:
        out = Path(folder) / "out"
        run(network, command, NETWORKS / f"{network}.net", positions, out, *arguments)
        return np.fromfile(out, "<f4").reshape(os.path.getsize(positions) // 72, -1)


def search(network, positions, *visits, command="search"):
    """the network's probabilities, and for each number of visits two tables: visits and mean values of the moves"""
    k, z = MOVES[network.split("/")[1].split("_")[0]], rows(network, command, positions, *visits)
    parts = [z[:, i : i + k] for i in range(0, z.shape[1], k)]
    return parts[0], list(zip(parts[1::2], parts[2::2]))


def matched(network, positions, visits, levels):
    """visits of every move after the mean top probability is set to each level"""
    z = rows(network, "matched", positions, visits, *levels)
    return [t[:, : t.shape[1] // 2] for t in z.reshape(len(levels), len(z), -1)]


# ---------------------------------------------------------------- grading


def right_moves(game, positions):
    """table position x move: does the move keep the best result?"""
    z = np.fromfile(positions, np.uint8).reshape(-1, 72)
    best, results = z[:, 28:32].copy().view("<i4"), z[:, 32 : 32 + MOVES[game]].view(np.int8)
    return results == best


def same_move(visits):
    """credit of every move under the same-move rule: the most visited move is right, ties share the credit"""
    top = visits == visits.max(1, keepdims=True)
    return top / top.sum(1, keepdims=True)


def pick(table, moves):
    """the entry of the played move in every position"""
    return table[np.arange(len(moves)), moves]


# ---------------------------------------------------------------- comparing two groups of agents


def gap(a, b):
    """mean of a minus mean of b, with the 95% interval over training runs (Welch)"""
    interval = stats.ttest_ind(a, b, equal_var=False).confidence_interval()
    return a.mean() - b.mean(), interval.low, interval.high


def pairs(true_a, true_b, a, b):
    """pairs in which the agent of the truly more accurate group scores higher"""
    return int(((a[:, None] - b) * np.sign(true_a.mean() - true_b.mean()) > 0).sum())


def text(gap):
    return "{:+.1f} [{:+.1f}, {:+.1f}]".format(*gap)


# ---------------------------------------------------------------- running and storing


def parallel(function, jobs):
    """runs one job per processor core at a time and shows how many are done"""
    out = []
    with ThreadPoolExecutor(os.cpu_count()) as pool:
        for i, x in enumerate(pool.map(function, jobs), 1):
            out.append(x)
            print(f"\r{i}/{len(jobs)}", end="", file=sys.stderr, flush=True)
    print(file=sys.stderr)
    return out


def write_csv(name, header, lines):
    with open(RESULTS / name, "w", newline="") as h:
        w = csv.writer(h, lineterminator="\n")
        w.writerow(header)
        w.writerows(lines)


def read_csv(name):
    with open(RESULTS / name, newline="") as h:
        return list(csv.DictReader(h))
