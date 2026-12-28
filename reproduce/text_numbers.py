"""Numbers that only the text of the paper gives (Sects. 4 to 5.4), in the order of the paper.

Two games: positions, concentration, Connect Four positions with and without an immediate win, judges and agents of
one kind, own search with mean loss.
Chess: positions, accuracies, drawn positions by right moves and pieces, empty inputs, won positions, Stockfish, two
uses of the networks, games.

Reads the networks and positions in two_games/, followup3/ (exp3_scores.npz, win_everynode.csv, win_check.py), the
stored searches of the chess networks (chess/main/, positions in chess/ and test5/new_positions/,
checks/out/empty_*.pkl), results/chess_four_maia_scores.npz, the stored Stockfish values (stockfish/out/), the moves
of the 13 chess networks (stockfish/top_*.pkl by policy, stockfish/val2_*.pkl by value) and the games from won
positions (checks/out/play*.pkl).
Needs numpy; no Stockfish, no chess networks.
The intervals are resampled again here, so their last digit can differ from the paper by 0.1.
usage: python reproduce/text_numbers.py
"""

import csv, os, pickle, sys
import numpy as np

H = os.path.dirname(os.path.abspath(__file__)) + "/../"
sys.path[:0] = [H + "stockfish/", H + "followup3/"]
import sfan, win_check

NET = sfan.CN
LEELA, MAIA = range(9, 13), range(9)
load = lambda f: pickle.load(open(H + f, "rb"))


def interval(d, B=20000):
    """mean of d and its 95% interval over resampled positions"""
    rng = np.random.default_rng(0)
    n = len(d)
    m = np.concatenate([d[rng.integers(0, n, (500, n))].mean(1) for _ in range(B // 500)])
    return "%+.1f [%+.1f, %+.1f]" % (d.mean(), *np.percentile(m, [2.5, 97.5]))


def t975(df, B=400001):
    """97.5% point of Student's t with df degrees of freedom, by integrating its density"""
    x = np.linspace(0, 60, B)
    y = (1 + x * x / df) ** (-(df + 1) / 2)
    c = np.cumsum((y[1:] + y[:-1]) / 2)
    return x[1:][np.searchsorted(c / c[-1], 0.95)]


def welch(a, b):
    """mean of a minus mean of b with its Welch 95% interval over training runs"""
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    df = (va + vb) ** 2 / (va**2 / (len(a) - 1) + vb**2 / (len(b) - 1))
    d = a.mean() - b.mean()
    w = t975(df) * np.sqrt(va + vb)
    return "%+.1f [%+.1f, %+.1f]" % (d, d - w, d + w)


def pairs(score, truth, P=None):
    """correctly ordered pairs of networks (one Leela, one Maia unless P lists others); pairs with equal accuracy are
    left out"""
    P = [(i, j) for i, j in P or [(l, m) for l in LEELA for m in MAIA] if truth[i] != truth[j]]
    return sum((score[i] - score[j]) * (truth[i] - truth[j]) > 1e-12 for i, j in P), len(P)


def rank(x):
    x = np.asarray(x, float)
    return np.array([(x < v).sum() + ((x == v).sum() + 1) / 2 for v in x])


def grade(name, moves=None):
    """exact accuracy, agreement with the best move at depth 20, agreement with the move of highest win probability
    (every move evaluated on its own, as in ChessBench; ties share credit) and loss in win probability, network by
    position"""
    pos, R = sfan.load(name)
    moves = moves or sfan.tops(name, pos)
    n = len(pos)
    best = np.array([max(p[2].values()) for p in pos])
    W = [{m: sfan.win(x) for m, x in R[i]["B"].items()} for i in range(n)]
    top = [max(w.values()) for w in W]
    tie = [[m for m in w if w[m] == t] for w, t in zip(W, top)]
    f = lambda g: np.array([[g(i, moves[a][i]) for i in range(n)] for a in range(13)], float)
    return dict(
        best=best,
        accuracy=f(lambda i, m: pos[i][2][m] == best[i]),
        agreement=f(lambda i, m: m == R[i]["A"]),
        chessbench=f(lambda i, m: (m in tie[i]) / len(tie[i])),
        loss=f(lambda i, m: W[i][m] - top[i]),
    )


def top_probability(net, game, hidden):
    """mean probability of the most probable legal move of a network of the two games on the 12,000 random positions,
    in %"""
    A, C = (7, 42) if game == "c4" else (36, 36)
    p = np.fromfile(H + f"two_games/positions/{game}_T.set", np.uint8).reshape(-1, 72)
    stones = p[:, :16].copy().view("<u8")
    legal = p[:, 32:72].copy().view(np.int8)[:, :A] > -9
    bit = np.array(
        (
            [(i // 6) * 7 + i % 6 for i in range(42)]
            if game == "c4"
            else [8 * (i // 6 + 1) + i % 6 + 1 for i in range(36)]
        ),
        np.uint64,
    )
    x = np.concatenate([(stones[:, [k]] >> bit) & np.uint64(1) for k in (0, 1)], 1).astype(np.float32)
    w = np.fromfile(H + f"two_games/networks/{net}.net", "<f4")
    L = []
    for d in ((2 * C, hidden), (hidden,), (hidden, hidden), (hidden,), (A + 1, hidden), (A + 1,)):
        L.append(w[: np.prod(d)].reshape(d))
        w = w[np.prod(d) :]
    x = np.maximum(x @ L[0] + L[1], 0)
    x = np.maximum(x @ (L[2].T if hidden == 128 else L[2]) + L[3], 0)
    z = np.where(legal, (x @ L[4].T + L[5])[:, :A], -1e30)
    z -= z.max(1, keepdims=True)
    return 100 * (1 / np.exp(z).sum(1)).mean()


# the two games
Z = np.load(H + "followup3/exp3_scores.npz")
GAMES = {"c4": "Connect Four", "ot": "Othello"}
G = dict(PPO_long=slice(0, 9), PPO_short=slice(9, 18), AZ_long=slice(18, 27), AZ_short=slice(27, 36))
EQUAL = [("AZ_long", "PPO_long"), ("AZ_short", "PPO_short")]
UNEQUAL = [("AZ_long", "PPO_short"), ("AZ_short", "PPO_long")]
ONE_METHOD = [("PPO_long", "PPO_short"), ("AZ_long", "AZ_short")]


def gap(g, rule, a, b):
    """mean of group a minus mean of group b in points: accuracy (rule 'truth') or own-search score"""
    x = Z[f"{g}|truth" if rule == "truth" else f"{g}|{rule}|own"].astype(float)
    return 100 * (x[G[a]].mean() - x[G[b]].mean())


def ordered(rule, groups, games=GAMES):
    """pairs of agents of two groups that own search orders like the accuracies of the groups"""
    n = 0
    for g in games:
        s = Z[f"{g}|{rule}|own"]
        for a, b in groups:
            n += ((s[G[a]][:, None] - s[G[b]][None]) * np.sign(gap(g, "truth", a, b)) > 0).sum()
    return "%d of %d" % (n, 81 * len(groups) * len(games))


print("Sect. 4: positions with several right moves, and how often a random mover would be right")
for g in GAMES:
    discs, n, legal = (
        np.fromfile(H + f"two_games/positions/{g}_T.set", np.uint8).reshape(-1, 72)[:, 16:28].copy().view("<i4").T
    )
    print(
        "  %-12s %d positions with %d to %d discs: %.0f%%, %.0f%%"
        % (GAMES[g], len(n), discs.min(), discs.max(), 100 * (n > 1).mean(), 100 * (n / legal).mean())
    )
for name, f in (
    ("original", "chess/ord.pkl"),
    ("new", "test5/new_positions/ord3.pkl"),
    ("second set", "chess/ord2.pkl"),
):
    q = load(f)
    v = [list(p[2].values()) for p in q]
    n = np.array([x.count(max(x)) for x in v])
    legal = np.array([len(x) for x in v])
    print(
        "  Chess, %-10s %d positions with %d combinations of pieces, %d drawn: %.0f%%, %.0f%%"
        % (
            name,
            len(q),
            len({p[0] for p in q}),
            sum(max(x) == 0 for x in v),
            100 * (n > 1).mean(),
            100 * (n / legal).mean(),
        )
    )
print("Sect. 5.1, Experiment 3: pairs that own search (same move, 100 visits) orders correctly")
print(
    "  two methods, equal training: %s; one method, long and short training: %s"
    % (ordered("same 100", EQUAL), ordered("same 100", ONE_METHOD))
)
print(
    "Sect. 5.1, Experiment 3: true gap AZ minus PPO, "
    + "; ".join("%s long %+.1f, short %+.1f" % (GAMES[g], *(gap(g, "truth", *k) for k in EQUAL)) for g in GAMES)
)
print("Sect. 5.1: mean top probability on random positions, mean of every group in %")
for e, hidden, n, names in (
    ("1", 128, 8, dict(PPO="{}_p_{}", AZ="{}_z_{}")),
    ("2", 256, 6, dict(PPO="{}w_p_{}", AZ="{}w_z_{}")),
    (
        "3",
        128,
        9,
        dict(PPO_long="exp3/{}_pH_{}", PPO_short="exp3/{}_pL_{}", AZ_long="exp3/{}_zH_{}", AZ_short="exp3/{}_zL_{}"),
    ),
):
    mean = {
        (g, k): np.mean([top_probability(f.format(g, i), g, hidden) for i in range(1, n + 1)])
        for g in GAMES
        for k, f in names.items()
    }
    print(
        "  Experiment %s  " % e
        + "; ".join("%s: " % GAMES[g] + ", ".join("%s %.0f" % (k, mean[g, k]) for k in names) for g in GAMES)
    )
print("Sect. 5.1, Experiment 3: bias of own search toward PPO between groups with equal training")
equal, unequal = [], []
for rule in ["same 100"] + ["matched %d%% 100" % p for p in (45, 60, 75, 90)]:
    b, c = ([gap(g, "truth", *k) - gap(g, rule, *k) for g in GAMES for k in q] for q in (EQUAL, UNEQUAL))
    if "matched" in rule:
        equal += b
        unequal += c
    print("  %-16s Connect Four long %5.1f, short %5.1f; Othello long %5.1f, short %5.1f" % (rule, *b))
print(
    "  matched: %.1f to %.1f; between groups with unequal training: %.2f to %.2f"
    % (min(equal), max(equal), min(unequal), max(unequal))
)
print(
    "Sect. 5.1, Connect Four: random positions in which a move wins at once %.0f%%"
    % (100 * win_check.immed(H + "two_games/positions/c4_T.set").any(1).mean())
)
WIN = list(csv.DictReader(open(H + "followup3/win_everynode.csv")))
column = lambda k, method, *key: 100 * np.array(
    [float(r[k]) for r in WIN if (r["experiment"], r["positions"], r["visits"]) == key and r["method"] == method]
)
both = lambda k, *key: (column(k, "AlphaZero-style", *key), column(k, "PPO", *key))
print(
    "Sect. 5.1, Connect Four, Experiment 1, random positions without a move that wins at once: AZ minus PPO, true %s, seen by own search with the win check %s"
    % tuple(welch(*both(k + " (no immediate win)", "1", "random", "100")) for k in ("true", "every node"))
)
for e in "12":
    print(
        "Sect. 5.1, Connect Four, Experiment %s, all random positions: AZ minus PPO, true %s, seen by own search with the win check %s"
        % (e, *(welch(*both(k, e, "random", "100")) for k in ("true", "win check every node")))
    )
print(
    "Sect. 5.1, Connect Four, positions from own games: pairs that own search orders correctly, without and with the win check"
)
for e in "12":
    for visits in ("100", "1000"):
        T, *S = [both(k, e, "own games", visits) for k in ("true", "without win check", "win check every node")]
        sign = np.sign(T[0].mean() - T[1].mean())
        print(
            "  Experiment %s, %4s visits: %s"
            % (
                e,
                visits,
                " and ".join("%d of %d" % (((z[:, None] - p[None]) * sign > 0).sum(), len(z) * len(p)) for z, p in S),
            )
        )
print("Sect. 5.2, Experiment 3: gap AZ minus PPO seen by AZ judges, minus the same gap seen by PPO judges")
for rule in ("same 100", "separate"):
    d = []
    for g in GAMES:
        M = 100 * Z[f"{g}|{rule}"].astype(float)
        by = lambda j: np.nanmean(M[18:, j], 1).mean() - np.nanmean(M[:18, j], 1).mean()
        d.append(by(slice(18, 36)) - by(slice(0, 18)))
    print("  %-9s Connect Four %.1f, Othello %.1f, mean %.1f" % (rule, *d, np.mean(d)))
print(
    "Sect. 5.3, Experiment 3, separate searches by all other agents: score minus accuracy of every group (points), bias in the three comparisons (AZ minus PPO)"
)
for g in GAMES:
    M = 100 * Z[f"{g}|separate"].astype(float)
    M[np.arange(36), np.arange(36)] = np.nan
    d = np.nanmean(M, 1) - 100 * Z[f"{g}|truth"].astype(float)
    print(
        "  %-12s " % GAMES[g]
        + ", ".join("%s %.1f" % (k, d[v].mean()) for k, v in G.items())
        + "; long %s, short %s, AZ short against PPO long %s"
        % tuple(welch(d[G[a]], d[G[b]]) for a, b in EQUAL + UNEQUAL[1:])
    )
print(
    "Sect. 5.3, Othello, own search with mean loss: one method, long and short training, %s pairs right"
    % ordered("mean loss", ONE_METHOD, ["ot"])
)
print(
    "Sect. 5.3: long-trained PPO minus short-trained AlphaZero-style agents in Othello, matched:",
    ", ".join("%+.1f" % gap("ot", "matched %d%% 100" % p, "PPO_long", "AZ_short") for p in (45, 60, 75, 90)),
)

# chess; a position is (pieces, FEN, exact result of every move), and every network plays its most probable move
pos = load("chess/ord.pkl")
best = np.array([max(p[2].values()) for p in pos])
drawn = best == 0
pieces = np.array([p[0] for p in pos])
many = np.array([sum(v == b for v in p[2].values()) for p, b in zip(pos, best)]) >= 9
own = {c: load(f"chess/main/{c}_ord_own.pkl")["R"] for c in NET}
choice = lambda r: r["mv"][int(np.argmax(r["P"]))]
move = {c: [choice(r) for r in own[c]] for c in NET}
right = {c: 100.0 * np.array([p[2][m] == b for p, m, b in zip(pos, move[c], best)]) for c in NET}
a = [right[c].mean() for c in NET]
print(
    "\nSect. 5.4, original positions: right moves of the Maia networks %.1f to %.1f%%, of the Leela networks %.1f to %.1f%%"
    % (min(a[:9]), max(a[:9]), min(a[9:]), max(a[9:]))
)
print(
    "  Leela minus Maia, interval over positions %s, over networks %s"
    % (
        interval(np.mean([right[c] for c in NET[9:]], 0) - np.mean([right[c] for c in NET[:9]], 0)),
        welch(np.array(a[9:]), np.array(a[:9])),
    )
)
crit = load("chess/crit.pkl")
top_value = [max(p[2].values()) for p in crit]
searches = [load(f"chess/main/{c}_crit_own.pkl")["R"] for c in NET]
played = [[choice(r) for r in R] for R in searches]
correct = np.array([[p[2][m] == b for p, m, b in zip(crit, q, top_value)] for q in played], float)
S = np.full((9, 13, len(crit)), np.nan)
for j in range(9):
    for i, r in enumerate(searches[j]):
        n = np.asarray(r["marks"][0][0])
        share = dict(zip(r["mv"], (n == n.max()) / (n == n.max()).sum()))
        for c in range(13):
            if c != j:
                S[j, c, i] = share[played[c][i]]
S = np.nanmean(S, 0)
right_moves = np.array([sum(v == b for v in p[2].values()) for p, b in zip(crit, top_value)])
lead = lambda x: 100 * (x[9:].mean(0) - x[:9].mean(0))
print(
    "Sect. 5.4, first chess plan, %d positions with at most a third of the moves right (%.0f%% with one right move): Leela minus Maia, true %s, seen by the nine Maia judges %s, pairs right %d/%d"
    % (
        len(crit),
        100 * (right_moves == 1).mean(),
        interval(lead(correct)),
        interval(lead(S)),
        *pairs(S.mean(1), correct.mean(1)),
    )
)
S = []
for j in (
    "maia-1100",
    "maia-1300",
    "maia-1500",
    "maia-1900",
):  # the same-move rule with 100 visits; ties share credit, a judge never grades itself
    top = [np.asarray(r["marks"][0][0]) for r in own[j]]
    share = [dict(zip(r["mv"], (n == n.max()) / (n == n.max()).sum())) for r, n in zip(own[j], top)]
    S.append([[np.nan] * len(pos) if c == j else [100 * s[m] for s, m in zip(share, move[c])] for c in NET])
seen, true = (
    x[9:].mean(0) - x[:9].mean(0) for x in (np.nanmean(np.array(S, float), 0), np.array([right[c] for c in NET]))
)
S, hit = [], []
for j in NET[:9]:  # all nine Maia judges, 100 visits
    top = [np.asarray(r["marks"][0][0]) for r in own[j]]
    share = [dict(zip(r["mv"], (n == n.max()) / (n == n.max()).sum())) for r, n in zip(own[j], top)]
    S.append([[np.nan] * len(pos) if c == j else [100 * s[m] for s, m in zip(share, move[c])] for c in NET])
    hit.append(100 * np.mean([sum(v for m, v in share[i].items() if pos[i][2][m] == 0) for i in np.flatnonzero(drawn)]))
nine, exact = np.nanmean(np.array(S, float), 0)[:, drawn].mean(1), np.array([right[c][drawn].mean() for c in NET])
print(
    "Sect. 5.4, drawn positions, nine Maia judges, right in %.1f to %.1f%% of them: Leela minus Maia with intervals over networks, true %s, seen %s, pairs right %d/%d"
    % (min(hit), max(hit), welch(exact[9:], exact[:9]), welch(nine[9:], nine[:9]), *pairs(nine, exact))
)
kinds = [k for k in sorted(set(pieces[drawn])) if (drawn & (pieces == k)).sum() > 10]
six = sorted(kinds, key=lambda k: seen[drawn & (pieces == k)].mean())[:6]
u = drawn & np.isin(pieces, six)
print("Sect. 5.4, drawn positions, four Maia judges with 100 visits: Leela minus Maia")
print(
    "  all %d positions %s; %d with nine or more right moves %s; the others %s"
    % (
        drawn.sum(),
        interval(seen[drawn]),
        (drawn & many).sum(),
        interval(seen[drawn & many]),
        interval(seen[drawn & ~many]),
    )
)
print(
    "  the six combinations of pieces (of %d) with the largest deficits (%s; %d positions) %s; the others %s, true %s"
    % (
        len(set(pieces[drawn])),
        ", ".join(six),
        u.sum(),
        interval(seen[u]),
        interval(seen[drawn & ~u]),
        interval(true[drawn & ~u]),
    )
)
for c in ("maia-1100", "maia-1900"):
    e = load(f"checks/out/empty_{c}.pkl")["R"]
    x = 100 * np.mean([pos[i][2][choice(e[i])] == 0 for i in np.flatnonzero(drawn)])
    print(
        "  right moves of %s itself, without search: %.1f%%, with empty inputs for earlier positions %.1f%%"
        % (c, right[c][drawn].mean(), x)
    )
print(
    "Sect. 5.4, won positions, four Maia judges: correctly ordered pairs where the Leela network is more accurate, and where the Maia network is"
)
Q = np.load(H + "results/chess_four_maia_scores.npz")
for s, f, name in (
    ("first", "chess/ord.pkl", "original positions"),
    ("new", "test5/new_positions/ord3.pkl", "new positions"),
):
    w = np.array([max(p[2].values()) for p in load(f)]) == 1
    t = Q[s + "|exact"][:, w].mean(1)
    lead = [[(l, m) for l in LEELA for m in MAIA if z * (t[l] - t[m]) > 1e-12] for z in (1, -1)]
    for k, rule in (
        ("mean loss", "minus the loss in value"),
        ("separate searches with the tolerance", "separate search, 25 per move"),
    ):
        x = np.nanmean(Q[f"{s}|{rule}"][:, w], 1)
        print("  %-18s %-36s %d/%d and %d/%d" % (name, k, *pairs(x, t, lead[0]), *pairs(x, t, lead[1])))

D = {s: grade(s) for s in ("ord", "ord2")}
always = np.r_[np.zeros(9), np.ones(4)]
every = [(i, j) for i in range(13) for j in range(i)]
print("Sect. 5.4, all positions, all pairs of the 13 networks that a rule orders like the accuracies")
for s, name in (("first", "original positions"), ("new", "new positions")):
    t = Q[s + "|exact"].mean(1)
    print(
        "  %-18s four Maia judges: " % name
        + ", ".join(
            "%s %d/%d" % (k, *pairs(np.nanmean(Q[f"{s}|{rule}"], 1), t, every))
            for k, rule in (("mean loss", "minus the loss in value"), ("same move, 100 visits", "same move, 100"))
        )
    )
for s, name in (("ord", "original positions"), ("ord2", "second set")):
    t = D[s]["accuracy"].mean(1)
    print(
        "  %-18s Stockfish: " % name
        + ", ".join(
            "%s %d/%d" % (k, *pairs(D[s][q].mean(1), t, every))
            for k, q in (("mean loss", "loss"), ("best move", "agreement"), ("each move on its own", "chessbench"))
        )
    )

print("\nSect. 5.4, Stockfish: correctly ordered pairs of one Leela and one Maia network")
for s, name in (("ord", "original positions"), ("ord2", "second set")):
    d = D[s]
    for part, u in (("all", d["best"] > -9), ("drawn", d["best"] == 0), ("won", d["best"] == 1)):
        t = d["accuracy"][:, u].mean(1)
        lead = 100 * (d["agreement"][9:][:, u].mean(0) - d["agreement"][:9][:, u].mean(0))
        print(
            "  %-18s %-5s %4d: " % (name, part, u.sum())
            + ", ".join(
                "%s %d/%d" % (k, *pairs(d[q][:, u].mean(1), t))
                for k, q in (("best move", "agreement"), ("each move on its own", "chessbench"), ("mean loss", "loss"))
            )
            + ", always Leela %d/%d" % pairs(always, t)
            + "; best move, Leela minus Maia "
            + interval(lead)
        )
for s, name, f in (("ord", "original positions", "chess/ord.pkl"), ("ord2", "second set", "chess/ord2.pkl")):
    d = D[s]
    u = d["best"] == 0
    few = u & (np.array([sum(v == max(p[2].values()) for v in p[2].values()) for p in load(f)]) < 9)
    print(
        "  %-18s drawn: each move on its own, Leela minus Maia %s; best move in the %d positions with fewer than nine right moves %d/%d"
        % (
            name,
            interval(100 * (d["chessbench"][9:][:, u].mean(0) - d["chessbench"][:9][:, u].mean(0))),
            few.sum(),
            *pairs(d["agreement"][:, few].mean(1), d["accuracy"][:, u].mean(1)),
        )
    )
within = [(i, j) for f in (LEELA, MAIA) for i in f for j in f if j < i]
for s, name in (("ord", "original positions"), ("ord2", "second set")):
    u = D[s]["best"] == 0
    t = D[s]["accuracy"][:, u].mean(1)
    print(
        "  %-18s drawn, pairs within the two families: " % name
        + ", ".join(
            "%s %d/%d" % (k, *pairs(D[s][q][:, u].mean(1), t, within))
            for k, q in (("best move", "agreement"), ("mean loss", "loss"))
        )
    )
d = D["ord"]
t, a, l = (d[k].mean(1) for k in ("accuracy", "agreement", "loss"))
ok = lambda x, i, j: (x[i] - x[j]) * (t[i] - t[j]) > 1e-12
diff = [(i, j) for i in LEELA for j in MAIA if ok(a, i, j) != ok(l, i, j)]
print(
    "  original positions, all: best move and mean loss differ on %d pairs, %d of them with 591226"
    % (len(diff), sum(NET[i] == "lc0-591226" for i, _ in diff))
)

print(
    "\nSect. 5.4, the move with the best value one move ahead minus the most probable move, second set (intervals: last digit +-0.1)"
)
V = grade("ord2", [load("stockfish/val2_%s.pkl" % c) for c in NET])
P = D["ord2"]
up = (V["accuracy"] - P["accuracy"]).mean(1)
for k, c in (("accuracy", 100), ("agreement", 100), ("loss", 1)):
    x = c * (V[k] - P[k])
    m = x.mean(1)
    print(
        "  %-10s %s; up in %d networks, down in %d, same sign as accuracy in %d"
        % (k, interval(x.mean(0)), (m > 0).sum(), (m < 0).sum(), (m * up > 0).sum())
    )

print("\nSect. 5.4, games from 120 won positions per network against Stockfish")
wins = {}
for kind, name in (("play2", "repetitions barred"), ("play", "repetitions allowed")):
    for mode in ("policy", "value"):
        r = [load("checks/out/%s_%s_%s.pkl" % (kind, c, mode))[2] for c in NET]
        w = wins[kind, mode] = np.array([sum(x == "win" for x in q) for q in r])
        print(
            "  %-19s by %-6s %4d of %d games won; Leela %d to %d, Maia %d to %d; Leela ahead in %d of 36 pairs"
            % (
                name,
                mode,
                w.sum(),
                sum(map(len, r)),
                w[9:].min(),
                w[9:].max(),
                w[:9].min(),
                w[:9].max(),
                (w[9:][:, None] > w[:9][None]).sum(),
            )
        )
for kind, name in (("play2", "repetitions barred"), ("play", "repetitions allowed")):
    p, v = wins[kind, "policy"], wins[kind, "value"]
    print(
        "  %-19s by policy, mean wins of the Leela networks %.1f, of the Maia networks %.1f; %d of 13 networks win fewer games by value"
        % (name, p[9:].mean(), p[:9].mean(), (v < p).sum())
    )
print("  rank correlation of the wins by policy (repetitions barred) with")
for s, name in (("ord", "original positions"), ("ord2", "second set")):
    for part, v in (("drawn", 0), ("won", 1)):
        u = D[s]["best"] == v
        print(
            "    %-18s %-5s: " % (name, part)
            + ", ".join(
                "%s %.2f" % (n, np.corrcoef(rank(D[s][k][:, u].mean(1)), rank(wins["play2", "policy"]))[0, 1])
                for n, k in (("mean loss", "loss"), ("best move", "agreement"), ("accuracy", "accuracy"))
            )
        )
