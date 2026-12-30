"""Do the networks get the same inputs here as in Leela Chess Zero? Compares the probabilities of all legal moves and the
value of the position with those of Leela Chess Zero itself, for all 13 networks.

  python code/chess_inputs_check.py LC0        LC0: path of Leela Chess Zero (https://lczero.org; 0.32.1 was used)

Positions, for every network: 150 of the full-board experiment, with their games, and 50 of the four-piece ones.
Option: --folder NAME of the full-board experiment below data/ (default: full_board).
"""

import argparse, json, re, subprocess
import chess
import numpy as np

import chess_search as cs
from chess_data import HERE, NETWORKS, load_positions
from chess_full_board import as_board, written

LINE = re.compile(r"info string (\S+)\s+\((\d+)\s*\).*?\(P:\s*([\d.]+)%\)")
VALUE = re.compile(r"info string node .*\(V:\s*(-?[\d.]+)\)")


class Reference:
    """Leela Chess Zero, asked for one evaluation per position"""

    def __init__(self, path, network):
        command = [path, f"--weights={cs.WEIGHTS / network}.pb.gz", "--policy-softmax-temp=1", "--verbose-move-stats", "--threads=1"]
        self.program = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)

    def __call__(self, b, game):
        """{number of the move: probability in %}, value"""
        place = f"startpos moves {written(b)}" if game else f"fen {b.fen()}"
        self.program.stdin.write(f"ucinewgame\nposition {place}\ngo nodes 1\n")
        self.program.stdin.flush()
        p, v = {}, None
        for line in self.program.stdout:
            if m := VALUE.match(line):
                v = float(m[1])
            elif m := LINE.match(line):
                p[int(m[2])] = float(m[3])
            elif line.startswith("bestmove"):
                return p, v


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("lc0")
    a.add_argument("--folder", default="full_board")
    a = a.parse_args()
    rng = np.random.default_rng(0)
    games = [as_board(x) for *_, x in json.loads((HERE / "data" / a.folder / "positions.json").read_text())]
    endgames = [chess.Board(p.fen) for p in load_positions("A")]
    count = {k: sum(f(b) for b in games) for k, f in (("castling", lambda b: any(map(b.is_castling, b.legal_moves))), ("en passant", chess.Board.has_legal_en_passant), ("repeated", cs.repeated))}
    print("full-board positions:", len(games), "of which with", ", ".join(f"{k}: {v}" for k, v in count.items()))
    print(f"{'':12}{'full board: largest difference':>36}{'four pieces: largest difference':>36}")
    print(f"{'network':12}" + 2 * f"{'probability':>16}{'value':>10}{'same move':>10}")
    for name in NETWORKS:
        network, reference, row = cs.Network(name), Reference(a.lc0, name), ""
        for boards, number, game in ((games, 150, True), (endgames, 50, False)):
            use = [boards[i] for i in rng.choice(len(boards), min(number, len(boards)), replace=False)]
            scores, values = network(cs.encode([(cs.past(b) if game else [cs.pieces(b)], b) for b in use]))
            dp, dv, same = [], [], []
            for b, s, v in zip(use, scores, values):
                moves = list(b.legal_moves)
                numbers, p = [cs.move_number(m, b) for m in moves], 100 * cs.probabilities(s, moves, b)
                q, w = reference(b, game)
                assert sorted(numbers) == sorted(q), (b.fen(), numbers, q)
                q = np.array([q[k] for k in numbers])
                dp.append(abs(p - q).max())
                dv.append(abs(v - w))
                same.append(q[p.argmax()] == q.max())
            row += f"{max(dp):15.3f}%{max(dv):10.4f}{sum(same):6}/{len(use)}"
        print(f"{name:12}{row}", flush=True)
        reference.program.communicate("quit\n")


if __name__ == "__main__":
    main()
