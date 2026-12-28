"""The chess data made with Stockfish 19 (https://stockfishchess.org).

  python code/chess_stockfish.py values SET STOCKFISH   best move and value of every move (SET: A or C, about 3 hours)
  python code/chess_stockfish.py games STOCKFISH        games of the 13 networks against Stockfish (about 1 hour)

STOCKFISH is the path of the program. The results go to data/chess/.
"""

import sys
import chess, chess.engine
from chess_data import NETWORKS, load_positions, pack, write
from chess_search import Network, choose, choose_by_value

GAMES, MOST_MOVES = 120, 75


def open_engine(path, hash_size):
    engine = chess.engine.SimpleEngine.popen_uci(path)
    engine.configure({"Threads": 1, "Hash": hash_size})
    return engine


def text(score, side):
    """the value for this side: in centipawns, or # and the number of moves to mate"""
    s = score.pov(side)
    return f"#{s.mate()}" if s.is_mate() else str(s.score())


def value(board, move, engine):
    after = board.copy(stack=False)
    after.push(move)
    if after.is_checkmate():
        return "#1"
    if after.is_stalemate() or after.is_insufficient_material():
        return "0"
    return text(engine.analyse(after, chess.engine.Limit(nodes=200_000), game=object())["score"], board.turn)


def values(fen, engine):
    """The best move at depth 20, and the value of every move, each searched on its own with 200,000 nodes. The memory
    of the engine is cleared before every search."""
    board = chess.Board(fen)
    best = engine.analyse(board, chess.engine.Limit(depth=20), game=object())["pv"][0]
    return best.uci(), {m.uci(): value(board, m, engine) for m in board.legal_moves}


def ended(board, winner):
    if board.is_checkmate():
        return winner
    if board.is_stalemate() or board.is_insufficient_material():
        return "draw"
    if board.is_repetition(3):
        return "repeat"
    return "fifty" if board.halfmove_clock >= 100 else None


def play(pick, network, positions, engine):
    """From won positions the network, without search, moves first; Stockfish answers with 20,000 nodes per move.

    The network avoids positions that it has already reached. After 75 of its moves a game counts as unfinished."""
    boards = [chess.Board(p.fen) for p in positions]
    seen = [{b.epd()} for b in boards]
    result, moves = [None] * len(boards), [0] * len(boards)

    def options(k):
        new = []
        for m in boards[k].legal_moves:
            after = boards[k].copy(stack=False)
            after.push(m)
            if after.epd() not in seen[k]:
                new.append(m)
        return new or list(boards[k].legal_moves)

    for _ in range(MOST_MOVES):
        active = [k for k, r in enumerate(result) if r is None]
        if not active:
            break
        for k, move in zip(active, pick(network, [boards[k] for k in active], [options(k) for k in active])):
            b = boards[k]
            b.push(move)
            moves[k] += 1
            seen[k].add(b.epd())
            result[k] = ended(b, "win")
            if result[k] is None:
                b.push(engine.play(b, chess.engine.Limit(nodes=20_000)).move)
                result[k] = ended(b, "loss")
    return [r or "unfinished" for r in result], moves


if __name__ == "__main__":
    command, *arguments = sys.argv[1:] or [""]
    if command == "values" and len(arguments) == 2:
        name, path = arguments
        engine = open_engine(path, 128)
        found = (values(p.fen, engine) for p in load_positions(name))
        write(f"stockfish_{name}", ["best move", "values"], ([best, pack(v)] for best, v in found))
        engine.quit()
    elif command == "games" and len(arguments) == 1:
        positions = load_positions("C")
        won = [i for i, p in enumerate(positions) if p.best == 1][:GAMES]
        lines = []
        for name in NETWORKS:
            for kind, pick in (("policy", choose), ("value", choose_by_value)):
                engine = open_engine(arguments[0], 16)
                games = play(pick, Network(name), [positions[i] for i in won], engine)
                lines += [[name, kind, i, r, n] for i, r, n in zip(won, *games)]
                engine.quit()
                print(name, kind, "done", flush=True)
        write("games", ["network", "play", "position", "result", "moves"], lines)
    else:
        sys.exit(__doc__)
