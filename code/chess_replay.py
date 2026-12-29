"""Plays the games of games.csv again and asks the endgame tables after every move whether the network still has a won
position. Writes data/chess/games_won.csv (about 8 minutes) and stops if a result differs from games.csv.

  python code/chess_replay.py STOCKFISH        STOCKFISH: path of Stockfish 19 (https://stockfishchess.org)

Needs the networks and tables of chess_download.py. Only the games by the most probable move (`policy`) are replayed.
"""

import sys
import chess, chess.engine, chess.syzygy
from chess_data import HERE, NETWORKS, load_positions, read, write
from chess_positions import outcome
from chess_search import Network, choose
from chess_stockfish import GAMES, MOST_MOVES, ended, open_engine


def replay(network, positions, engine, tables):
    """the loop of play() in chess_stockfish.py; also returns, for every move of the network, whether the position was
    won before and after it, and whether the last position of the game was still won"""
    boards = [chess.Board(p.fen) for p in positions]
    seen, result, log = [{b.epd()} for b in boards], [None] * len(boards), [[] for _ in boards]
    side = [b.turn for b in boards]
    won = lambda k: outcome(boards[k], tables) == (1 if boards[k].turn == side[k] else -1)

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
        for k, move in zip(active, choose(network, [boards[k] for k in active], [options(k) for k in active])):
            b, before = boards[k], won(k)
            b.push(move)
            log[k].append((before, won(k)))
            seen[k].add(b.epd())
            result[k] = ended(b, "win")
            if result[k] is None:
                b.push(engine.play(b, chess.engine.Limit(nodes=20_000)).move)
                result[k] = ended(b, "loss")
    return [r or "unfinished" for r in result], log, [won(k) for k in range(len(boards))]


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    positions = load_positions("C")
    numbers = [i for i, p in enumerate(positions) if p.best == 1][:GAMES]
    stored = {(r["network"], int(r["position"])): (r["result"], int(r["moves"])) for r in read("games") if r["play"] == "policy"}
    lines = []
    with chess.syzygy.open_tablebase(str(HERE / "chess_networks" / "syzygy")) as tables:
        for name in NETWORKS:
            engine = open_engine(sys.argv[1], 16)
            for i, result, log, end in zip(numbers, *replay(Network(name), [positions[i] for i in numbers], engine, tables)):
                if stored[name, i] != (result, len(log)):
                    sys.exit(f"{name}, position {i}: {result} after {len(log)} moves, stored {stored[name, i]}")
                kept = [after for before, after in log if before]
                lost = next((n for n, (before, after) in enumerate(log, 1) if before and not after), "")
                lines.append([name, i, result, len(log), len(kept), sum(kept), lost, int(end)])
            engine.quit()
            print(name, "done", flush=True)
    header = ["network", "position", "result", "moves", "moves in won positions", "win kept", "first lost at move", "won at the end"]
    write("games_won", header, lines)
