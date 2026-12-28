"""Draws the sets A, B and C of chess positions and finds the exact result of every move in the endgame tables.

For each of 30 combinations of four pieces, kings included, up to 90 random positions whose moves differ in their
result; shuffled, and the first 2,000 kept. chess_download.py fetches the tables.
The stored positions were drawn with python-chess 1.11.2; version 2.1.0 judges the legality of a position in another
way, so some positions differ.

  python code/chess_positions.py A      (or B or C; writes data/chess/positions_A.csv)
"""

import random, sys
import chess, chess.syzygy
from chess_data import HERE, Position, load_positions, save_positions

SEED = {"A": 2027, "C": 2028, "B": 2029}
EARLIER = {"A": "", "C": "A", "B": "AC"}  # sets drawn before; their positions are left out
PIECES = "KBBvK KBNvK KBPvK KBvKB KBvKN KBvKP KNNvK KNPvK KNvKN KNvKP KPPvK KPvKP KQBvK KQNvK KQPvK KQQvK KQRvK KQvKB "
PIECES += "KQvKN KQvKP KQvKQ KQvKR KRBvK KRNvK KRPvK KRRvK KRvKB KRvKN KRvKP KRvKR"


def outcome(board, tables):
    """for the side to move: 1 win, 0 draw, -1 loss"""
    if board.is_checkmate():
        return -1
    if board.is_stalemate() or board.is_insufficient_material():
        return 0
    value = tables.probe_wdl(board)
    return (value > 0) - (value < 0)


def results(board, tables):
    out = {}
    for move in board.legal_moves:
        board.push(move)
        out[move.uci()] = -outcome(board, tables)
        board.pop()
    return out


def place(pieces, rng):
    """puts the pieces on random squares; None if the position is not legal"""
    stronger, weaker = pieces.split("v")
    white = rng.random() < 0.5
    men = [(x, white) for x in stronger] + [(x, not white) for x in weaker]
    squares = rng.sample(range(64), len(men))
    board = chess.Board(None)
    for (x, side), square in zip(men, squares):
        if x == "P" and square // 8 in (0, 7):
            return None
        board.set_piece_at(square, chess.Piece(chess.PIECE_SYMBOLS.index(x.lower()), side))
    board.turn = rng.random() < 0.5
    return board if board.is_valid() else None


def draw(name, tables, count=2000, each=90, tries=20000):
    used = {p.fen for earlier in EARLIER[name] for p in load_positions(earlier)}
    rng, out = random.Random(SEED[name]), []
    for pieces in PIECES.split():
        found, seen = 0, set()
        for _ in range(tries):
            if found == each:
                break
            board = place(pieces, rng)
            if board is None or board.fen() in seen:
                continue
            seen.add(board.fen())
            r = results(board, tables)
            if len(set(r.values())) > 1 and board.fen() not in used:
                out.append(Position(pieces, board.fen(), r))
                found += 1
    rng.shuffle(out)
    return out[:count]


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in SEED:
        sys.exit(__doc__)
    name = sys.argv[1]
    with chess.syzygy.open_tablebase(str(HERE / "chess_networks" / "syzygy")) as tables:
        save_positions(name, draw(name, tables))
