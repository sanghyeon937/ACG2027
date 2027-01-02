"""Chess networks (Maia, Leela) and their PUCT search.

The search is that of two_games.c: Q + 1.5 P sqrt(1 + sum of visits) / (1 + visits), with Q = 0 for unvisited moves.
The networks run in onnxruntime, without a GPU. chess_download.py fetches them. They get the inputs that Leela Chess
Zero gives them (compared in chess_inputs_check.py). Four-piece positions count as set up by hand: the current position
stands in for the earlier ones, also in Leela Chess Zero. With game=True the boards hold the moves of a game.

  python code/chess_search.py moves SET          the moves that the networks choose without search
  python code/chess_search.py visits SET         how often each judge visits every move
  python code/chess_search.py separate SET       value of every move after a separate search

SET is A, B, C or D; the results go to data/chess/. Options:
  --judges NAME...  networks to use, such as maia-1100 (default: all 13)
  --visits N        visits per search (default: 100)
  --by-value        moves: play the move with the best value one move ahead, instead of the most probable one
  --equal           visits: equal probabilities for all moves
  --temperature T   visits: policy temperature
  --empty           moves, visits: leave the inputs for earlier positions empty instead of repeating the oldest one
  --drawn           visits: only positions whose best result is a draw (the others get 0)
  --played          separate: only the moves that the 13 networks play (the others get NaN); enough for the ranking
"""

import argparse, gzip, math, struct, zlib
import chess, numpy as np
from chess_data import HERE, NETWORKS, load_moves, load_positions, save_moves, save_table, write

WEIGHTS = HERE / "chess_networks"
C_PUCT = 1.5


# ---------------------------------------------------------------- network files (.pb.gz, format of Leela Chess Zero)


def fields(b):
    """splits a protobuf message into {field number: [value, ...]}"""
    p, out = 0, {}

    def varint():
        nonlocal p
        value = shift = 0
        while True:
            c = b[p]
            p += 1
            value |= (c & 127) << shift
            shift += 7
            if c < 128:
                return value

    while p < len(b):
        tag = varint()
        number, kind = tag >> 3, tag & 7
        if kind == 0:
            value = varint()
        elif kind == 1:
            value, p = b[p : p + 8], p + 8
        elif kind == 2:
            n = varint()
            value, p = b[p : p + n], p + n
        elif kind == 5:
            value, p = struct.unpack("<f", b[p : p + 4])[0], p + 4
        else:
            raise ValueError(f"unknown protobuf type {kind}")
        out.setdefault(number, []).append(value)
    return out


def weights(b):
    """one array of weights, stored as 16-bit integers between its smallest and its largest value"""
    m = fields(b)
    low, high = m[1][0], m[2][0]
    return low + (high - low) * np.frombuffer(m[3][0], "<u2").astype(np.float32) / 65535


def convolution(b, size):
    """weights and bias of a convolution, with its batch normalization folded in"""
    m = fields(b)
    w = weights(m[1][0])
    bias = weights(m[2][0]) if 2 in m else 0
    if 3 not in m:
        return w.reshape(len(bias), -1, size, size), bias
    mean, variance = weights(m[3][0]), weights(m[4][0])
    n = len(mean)
    gamma = weights(m[5][0]) if 5 in m else np.ones(n, np.float32)
    beta = weights(m[6][0]) if 6 in m else np.zeros(n, np.float32)
    scale = gamma / np.sqrt(variance + 1e-5)
    w = w.reshape(n, -1, size, size) * scale[:, None, None, None]
    return w.astype(np.float32), (beta + (bias - mean) * scale).astype(np.float32)


class Network:
    """Maps the input planes (see encode) to scores of 1,858 moves and the value for the side to move, from -1 to 1."""

    def __init__(self, name):
        import onnxruntime
        from onnx import TensorProto, helper, numpy_helper

        self._helper, self._numpy_helper = helper, numpy_helper
        with gzip.open(WEIGHTS / f"{name}.pb.gz") as h:
            w = fields(fields(h.read())[10][0])
        self.nodes, self.constants = [], []
        x = self.op("Relu", self.conv("x", w[1][0], 3))
        channels = numpy_helper.to_array(self.constants[1]).shape[0]
        for block in w.get(2, []):  # residual blocks, some with squeeze-and-excitation
            m = fields(block)
            y = self.conv(self.op("Relu", self.conv(x, m[1][0], 3)), m[2][0], 3)
            if 3 in m:
                s = fields(m[3][0])
                z = self.op("Flatten", self.op("GlobalAveragePool", y))
                z = self.linear(self.op("Relu", self.linear(z, s[1][0], s[2][0])), s[3][0], s[4][0])
                z = self.op("Reshape", z, self.constant(np.array([0, 2 * channels, 1, 1])))
                part = lambda a, b: self.op("Slice", z, *(self.constant(np.array([i])) for i in (a, b, 1)))
                y = self.op(
                    "Add", self.op("Mul", self.op("Sigmoid", part(0, channels)), y), part(channels, 2 * channels)
                )
            x = self.op("Relu", self.op("Add", x, y))
        if 11 in w:  # networks with a convolutional policy head
            p = self.op("Flatten", self.conv(self.op("Relu", self.conv(x, w[11][0], 3)), w[3][0], 3))
            p = self.op("Gather", p, self.constant(PLANE_OF_MOVE), axis=1)
        else:
            p = self.linear(self.op("Flatten", self.op("Relu", self.conv(x, w[3][0], 1))), w[4][0], w[5][0])
        v = self.op("Flatten", self.op("Relu", self.conv(x, w[6][0], 1)))
        v = self.linear(self.op("Relu", self.linear(v, w[7][0], w[8][0])), w[9][0], w[10][0])
        self.wins_draws_losses = len(weights(w[10][0])) == 3
        v = self.op("Softmax", v, axis=1) if self.wins_draws_losses else self.op("Tanh", v)
        info = lambda name, shape: helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)
        graph = helper.make_graph(
            self.nodes, name, [info("x", [None, 112, 8, 8])], [info(p, None), info(v, None)], self.constants
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self.session = onnxruntime.InferenceSession(
            model.SerializeToString(), options, providers=["CPUExecutionProvider"]
        )

    def constant(self, a):
        self.constants.append(self._numpy_helper.from_array(np.ascontiguousarray(a), f"c{len(self.constants)}"))
        return self.constants[-1].name

    def op(self, kind, *inputs, **attributes):
        self.nodes.append(self._helper.make_node(kind, list(inputs), [f"t{len(self.nodes)}"], **attributes))
        return self.nodes[-1].output[0]

    def conv(self, x, b, size):
        w, bias = convolution(b, size)
        return self.op("Conv", x, self.constant(w), self.constant(bias), pads=[size // 2] * 4)

    def linear(self, x, w, bias):
        w, bias = weights(w), weights(bias)
        return self.op("Gemm", x, self.constant(w.reshape(len(bias), -1)), self.constant(bias), transB=1)

    def __call__(self, x):
        p, v = self.session.run(None, {"x": x})
        return p, v[:, 0] - v[:, 2] if self.wins_draws_losses else v[:, 0]


# ---------------------------------------------------------------- numbers of the moves, input planes

STEPS = [(0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1)]  # directions of the queen
JUMPS = [(1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)]  # knight


def number_moves():
    """the number of each of the 1,858 moves, and its cell in a convolutional policy head"""
    name = chess.SQUARE_NAMES
    moves = []
    for a in range(64):
        for b in range(64):
            x, y = abs(a % 8 - b % 8), abs(a // 8 - b // 8)
            if a != b and (x == 0 or y == 0 or x == y or x + y == 3):
                moves.append(name[a] + name[b])
    for a in range(48, 56):  # promotion to a knight has the number of the plain move
        for b in (a + 7, a + 8, a + 9):
            if b // 8 == 7 and abs(a % 8 - b % 8) <= 1:
                moves += [name[a] + name[b] + piece for piece in "qrb"]
    number = {m: i for i, m in enumerate(moves)}
    planes = [((x * k, y * k), "") for x, y in STEPS for k in range(1, 8)]
    planes += [(jump, "") for jump in JUMPS] + [((x, 1), piece) for x in (-1, 0, 1) for piece in "rbq"]
    cell = np.full(len(moves), -1)
    for i, ((x, y), piece) in enumerate(planes):
        for a in range(64):
            c, r = a % 8 + x, a // 8 + y
            if 0 <= c < 8 and 0 <= r < 8 and (not piece or a // 8 == 6):
                cell[number[name[a] + name[8 * r + c] + piece]] = 64 * i + a
    assert len(moves) == 1858 and (cell >= 0).all()
    return number, cell


NUMBER, PLANE_OF_MOVE = number_moves()


def move_number(move, board):
    """the board is flipped if Black is to move; castling is coded as the king taking its own rook"""
    a, b = move.from_square, move.to_square
    if board.is_castling(move):
        b = a | 7 if b > a else a & 56
    if not board.turn:
        a, b = a ^ 56, b ^ 56
    piece = chess.piece_symbol(move.promotion) if move.promotion and move.promotion != chess.KNIGHT else ""
    return NUMBER[chess.SQUARE_NAMES[a] + chess.SQUARE_NAMES[b] + piece]


def pieces(b, repeated=False):
    """one bitboard per kind of piece: white pawns, knights, bishops, rooks, queens, king, then Black's; the last one is
    full if the position has occurred before in the game"""
    kinds = (b.pawns, b.knights, b.bishops, b.rooks, b.queens, b.kings)
    boards = [k & b.occupied_co[side] for side in (chess.WHITE, chess.BLACK) for k in kinds]
    return np.array([*boards, chess.BB_ALL if repeated else 0], np.uint64)


def repeated(b, times=2):
    """has this position occurred so often in the game?"""
    return b.halfmove_clock >= 4 * (times - 1) and b.is_repetition(times)


def drawn(b):
    """third occurrence of a position or fifty moves of both sides without a capture or a pawn move"""
    return repeated(b, 3) or b.halfmove_clock >= 100 and not b.is_checkmate()


def past(board):
    """the last eight positions of a game, newest first; nothing stands in for those before the first move"""
    out, undone = [pieces(board, repeated(board))], []
    while board.move_stack and len(out) < 8:
        undone.append(board.pop())
        out.append(pieces(board, repeated(board)))
    if len(out) < 8 and board.board_fen() == chess.STARTING_BOARD_FEN:
        out += [np.zeros(13, np.uint64)] * (8 - len(out))
    while undone:
        board.push(undone.pop())
    return out


def castling(b):
    """may the side to move castle on the queen's side and on the king's side, and may the other side?"""
    rights, us = b.clean_castling_rights(), 0 if b.turn else 56
    return [rights >> square & 1 for square in (us, us + 7, 56 - us, 63 - us)]


def encode(items, empty=False):
    """The 112 input planes. items: (pieces of the last positions, newest first; board).
    With fewer than eight positions the oldest one is repeated, or, if empty, the planes stay empty."""
    n = len(items)
    boards, x = np.zeros((n, 8, 13), np.uint64), np.zeros((n, 112, 8, 8), np.float32)
    for i, (history, b) in enumerate(items):
        for t in range(8):
            if t < len(history) or not empty:
                boards[i, t] = history[min(t, len(history) - 1)]
        if b.castling_rights:
            x[i, 104:108] = np.array(castling(b))[:, None, None]
        x[i, 108], x[i, 109] = not b.turn, b.halfmove_clock
    black = np.array([not b.turn for _, b in items])
    if black.any():
        flipped = boards[black].byteswap()
        boards[black] = np.concatenate([flipped[:, :, 6:12], flipped[:, :, :6], flipped[:, :, 12:]], 2)
    bits = np.unpackbits(boards.view(np.uint8).reshape(n, 8, 13, 8), axis=-1, bitorder="little")
    x[:, :104], x[:, 111] = bits.reshape(n, 104, 8, 8), 1
    return x


# ---------------------------------------------------------------- search


class Node:
    __slots__ = ("moves", "P", "N", "W", "child", "result")

    def __init__(self, board):
        self.moves = list(board.legal_moves)
        self.result = finished(board, self.moves)
        self.child = [None] * len(self.moves)
        self.N, self.W = np.zeros(len(self.moves), np.float32), np.zeros(len(self.moves), np.float32)


def finished(board, moves):
    """the result for the side to move if the game is over, otherwise None"""
    if not moves:
        return -1.0 if board.is_check() else 0.0
    return 0.0 if board.is_insufficient_material() else None


def probabilities(scores, moves, board, temperature=1):
    s = scores[[move_number(m, board) for m in moves]] / temperature
    s = np.exp(s - s.max())
    return s / s.sum()


def back(path, value):
    """value: for the side to move after the last move of the path"""
    for node, k in reversed(path):
        value = -value
        node.N[k] += 1
        node.W[k] += value


def search(network, boards, visits, prior=probabilities, empty=False, batch=256, game=False):
    """visits and sum of values of every move, position by position, in the order of legal_moves in python-chess"""
    out = []
    for start in range(0, len(boards), batch):
        first = boards[start : start + batch]
        roots, planes = [Node(b) for b in first], [past(b) if game else [pieces(b)] for b in first]
        p, _ = network(encode(list(zip(planes, first)), empty))
        for root, b, scores in zip(roots, first, p):
            root.P = prior(scores, root.moves, b)
        for _ in range(visits):
            waiting = []
            for root, board, x in zip(roots, first, planes):
                b = board.copy(stack=game and board.halfmove_clock)  # enough to notice repeated positions
                node, path, history = root, [], x[::-1]
                seen = {b._transposition_key()}
                while True:
                    Q = np.divide(node.W, node.N, out=np.zeros_like(node.W), where=node.N > 0)
                    k = int(np.argmax(Q + C_PUCT * node.P * math.sqrt(1 + node.N.sum()) / (1 + node.N)))
                    path.append((node, k))
                    b.push(node.moves[k])
                    history.append(pieces(b, game and repeated(b)))
                    key = b._transposition_key()
                    if key in seen or game and drawn(b):  # a position repeated in the search counts as a draw
                        back(path, 0.0)
                        break
                    seen.add(key)
                    if node.child[k] is None:
                        node.child[k] = new = Node(b)
                        if new.result is None:
                            waiting.append((path, new, (history[:-9:-1], b)))
                            break
                    node = node.child[k]
                    if node.result is not None:
                        back(path, node.result)
                        break
            if waiting:
                p, v = network(encode([item for *_, item in waiting], empty))
                for (path, node, (_, b)), scores, value in zip(waiting, p, v):
                    node.P = prior(scores, node.moves, b)
                    back(path, float(value))
        out += [(root.N, root.W) for root in roots]
    return out


def batches(items, size=256):
    return (items[i : i + size] for i in range(0, len(items), size))


def choose(network, boards, options=None, empty=False, game=False):
    """the most probable move, without search; options: the moves to choose from (default: all legal moves)"""
    moves = []
    for part in batches(list(zip(boards, options or [list(b.legal_moves) for b in boards]))):
        p, _ = network(encode([(past(b) if game else [pieces(b)], b) for b, _ in part], empty))
        for (b, legal), scores in zip(part, p):
            moves.append(legal[int(np.argmax(scores[[move_number(m, b) for m in legal]]))])
    return moves


def top_probability(network, boards):
    """mean probability of the most probable move"""
    top = []
    for part in batches(boards):
        p, _ = network(encode([([pieces(b)], b) for b in part]))
        top += [probabilities(scores, list(b.legal_moves), b).max() for b, scores in zip(part, p)]
    return np.mean(top)


def after_moves(boards, options, game=False):
    """Plays every move of the options. Returns its value where it ends the game, and the other positions to evaluate
    as (number of the board, number of the move, position)."""
    values, places = [np.zeros(len(moves), np.float32) for moves in options], []
    for i, (b, moves) in enumerate(zip(boards, options)):
        for k, m in enumerate(moves):
            c = b.copy(stack=game)
            c.push(m)
            result = 0.0 if game and drawn(c) else finished(c, list(c.legal_moves))
            if result is None:
                places.append((i, k, c))
            else:
                values[i][k] = -result
    return values, places


def choose_by_value(network, boards, options=None):
    """the move with the best value of the position after it"""
    options = options or [list(b.legal_moves) for b in boards]
    values, places = after_moves(boards, options)
    for part in batches(places):
        _, v = network(encode([([pieces(c), pieces(boards[i])], c) for i, _, c in part]))
        for (i, k, _), value in zip(part, v):
            values[i][k] = -value
    return [moves[int(np.argmax(v))] for moves, v in zip(options, values)]


def separate(network, boards, visits, played=None, game=False):
    """value of every move for the side that plays it, after a separate search; if it ends the game, its result.
    played: for every position the moves to search; the others get NaN"""
    options = [[m for m in b.legal_moves if not played or m.uci() in played[i]] for i, b in enumerate(boards)]
    values, places = after_moves(boards, options, game)
    for (i, k, _), (_, W) in zip(places, search(network, [c for *_, c in places], visits, game=game)):
        values[i][k] = -W.sum() / visits
    found = [dict(zip(moves, v)) for moves, v in zip(options, values)]
    return np.array([x.get(m, np.nan) for x, b in zip(found, boards) for m in b.legal_moves], np.float32)


def equal(seed):
    """equal probabilities for all moves; 0.1% random differences break ties"""
    rng = np.random.default_rng(zlib.crc32(seed.encode()))

    def prior(scores, moves, board):
        p = 1 + 1e-3 * rng.random(len(moves))
        return p / p.sum()

    return prior


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("command", choices=("moves", "visits", "separate"))
    a.add_argument("set", choices="ABCD")
    a.add_argument("--judges", nargs="+", metavar="NAME", choices=NETWORKS, default=NETWORKS)
    a.add_argument("--visits", type=int, default=100)
    a.add_argument("--temperature", type=float, default=1)
    for option in ("--by-value", "--equal", "--empty", "--drawn", "--played"):
        a.add_argument(option, action="store_true")
    a = a.parse_args()
    positions = load_positions(a.set)
    boards = [chess.Board(p.fen) for p in positions]
    name = a.set + "_value" * a.by_value + "_equal" * a.equal + "_empty" * a.empty
    if a.temperature != 1:
        name += f"_temperature{a.temperature:g}"
    if a.command == "moves":
        pick = choose_by_value if a.by_value else lambda net, b: choose(net, b, empty=a.empty)
        save_moves(name, {x: [m.uci() for m in pick(Network(x), boards)] for x in a.judges})
        if name == "A":
            write("top_probability_A", a.judges, [[f"{top_probability(Network(x), boards):.4f}" for x in a.judges]])
        a.judges = []
    for judge in a.judges:
        network = Network(judge)
        if a.command == "separate":
            played = [set(row) for row in zip(*load_moves(a.set).values())] if a.played else None
            save_table(f"separate{a.visits}_{name}" + "_played" * a.played, judge, separate(network, boards, a.visits, played))
            continue
        prior = lambda *x: probabilities(*x, a.temperature)
        if a.equal:
            prior = equal(judge if a.visits == 100 else f"{judge}-{a.visits}")
        use = [i for i, p in enumerate(positions) if p.best == 0 or not a.drawn]
        N, Q = ([np.zeros(len(p.results), np.float32) for p in positions] for _ in range(2))
        for i, (n, w) in zip(use, search(network, [boards[i] for i in use], a.visits, prior, a.empty)):
            N[i], Q[i] = n, w / np.maximum(n, 1)
        save_table(f"visits{a.visits}_{name}", judge, np.concatenate(N).astype(np.int32))
        if a.equal and a.visits > 100:  # mean values, for the tolerance
            save_table(f"values{a.visits}_{name}", judge, np.concatenate(Q))
