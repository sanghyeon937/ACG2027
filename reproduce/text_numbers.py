"""Numbers that only the text of the paper gives (Sects. 5.1 and 5.3: matched concentration; Sect. 5.4: Stockfish, two uses of the
networks, games).

Reads followup3/exp3_scores.npz, the stored Stockfish values (stockfish/out/), the moves of the 13 chess networks (stockfish/top_*.pkl by
policy, stockfish/val2_*.pkl by value) and the games from won positions (checks/out/play*.pkl). Needs numpy; no Stockfish, no networks.
The intervals are resampled again here, so their last digit can differ from the paper by 0.1.
usage: python reproduce/text_numbers.py
"""
import os, pickle, sys
import numpy as np

H = os.path.dirname(os.path.abspath(__file__)) + '/../'
sys.path.insert(0, H + 'stockfish/')
import sfan

NET = sfan.CN; LEELA, MAIA = range(9, 13), range(9); rng = np.random.default_rng(0)


def interval(d, B=20000):
    """mean of d and its 95% interval over resampled positions"""
    n = len(d); m = np.concatenate([d[rng.integers(0, n, (500, n))].mean(1) for _ in range(B // 500)])
    return '%+.1f [%+.1f, %+.1f]' % (d.mean(), *np.percentile(m, [2.5, 97.5]))


def pairs(score, truth):
    """correctly ordered pairs of one Leela and one Maia network; pairs with equal accuracy are left out"""
    P = [(l, m) for l in LEELA for m in MAIA if truth[l] != truth[m]]
    return sum((score[l] - score[m]) * (truth[l] - truth[m]) > 1e-12 for l, m in P), len(P)


def rank(x):
    x = np.asarray(x, float)
    return np.array([(x < v).sum() + ((x == v).sum() + 1) / 2 for v in x])


def grade(name, moves=None):
    """exact accuracy, agreement with the best move at depth 20, agreement with the move of highest win probability (every move evaluated on
    its own, as in ChessBench; ties share credit) and loss in win probability, network by position"""
    pos, R = sfan.load(name); moves = moves or sfan.tops(name, pos); n = len(pos)
    best = np.array([max(p[2].values()) for p in pos]); W = [{m: sfan.win(x) for m, x in R[i]['B'].items()} for i in range(n)]
    top = [max(w.values()) for w in W]; tie = [[m for m in w if w[m] == t] for w, t in zip(W, top)]
    f = lambda g: np.array([[g(i, moves[a][i]) for i in range(n)] for a in range(13)], float)
    return dict(best=best, accuracy=f(lambda i, m: pos[i][2][m] == best[i]), agreement=f(lambda i, m: m == R[i]['A']),
                chessbench=f(lambda i, m: (m in tie[i]) / len(tie[i])), loss=f(lambda i, m: W[i][m] - top[i]))


print('Sect. 5.1, Experiment 3: bias of own search toward PPO between groups with equal training')
Z = np.load(H + 'followup3/exp3_scores.npz')
G = dict(PPO_long=slice(0, 9), PPO_short=slice(9, 18), AZ_long=slice(18, 27), AZ_short=slice(27, 36)); low = []
for rule in ['same 100'] + ['matched %d%% 100' % p for p in (45, 60, 75, 90)]:
    b = []
    for g in ('c4', 'ot'):
        t, s = 100 * Z[g + '|truth'], 100 * Z['%s|%s|own' % (g, rule)]
        b += [t[G['AZ_' + k]].mean() - t[G['PPO_' + k]].mean() - s[G['AZ_' + k]].mean() + s[G['PPO_' + k]].mean() for k in ('long', 'short')]
    low += b if 'matched' in rule else []
    print('  %-16s Connect Four long %5.1f, short %5.1f; Othello long %5.1f, short %5.1f' % (rule, *b))
print('  matched: %.1f to %.1f' % (min(low), max(low)))
print('Sect. 5.3: long-trained PPO minus short-trained AlphaZero-style agents in Othello, matched:',
      ', '.join('%+.1f' % (100 * (Z['ot|matched %d%% 100|own' % p][G['PPO_long']].mean() - Z['ot|matched %d%% 100|own' % p][G['AZ_short']].mean())) for p in (45, 60, 75, 90)))

print('\nSect. 5.4, Stockfish: correctly ordered pairs of one Leela and one Maia network')
D = {s: grade(s) for s in ('ord', 'ord2')}; always = np.r_[np.zeros(9), np.ones(4)]
for s, name in (('ord', 'original positions'), ('ord2', 'second set')):
    d = D[s]
    for part, u in (('all', d['best'] > -9), ('drawn', d['best'] == 0), ('won', d['best'] == 1)):
        t = d['accuracy'][:, u].mean(1); gap = 100 * (d['agreement'][9:][:, u].mean(0) - d['agreement'][:9][:, u].mean(0))
        print('  %-18s %-5s %4d: ' % (name, part, u.sum()) + ', '.join('%s %d/%d' % (k, *pairs(d[q][:, u].mean(1), t)) for k, q in
              (('best move', 'agreement'), ('each move on its own', 'chessbench'), ('mean loss', 'loss'))) + ', always Leela %d/%d' % pairs(always, t)
              + '; best move, Leela minus Maia ' + interval(gap))
d = D['ord']; t, a, l = (d[k].mean(1) for k in ('accuracy', 'agreement', 'loss')); ok = lambda x, i, j: (x[i] - x[j]) * (t[i] - t[j]) > 1e-12
diff = [(i, j) for i in LEELA for j in MAIA if ok(a, i, j) != ok(l, i, j)]
print('  original positions, all: best move and mean loss differ on %d pairs, %d of them with 591226' % (len(diff), sum(NET[i] == 'lc0-591226' for i, _ in diff)))

print('\nSect. 5.4, the move with the best value one move ahead minus the most probable move, second set (intervals: last digit +-0.1)')
V = grade('ord2', [pickle.load(open(H + 'stockfish/val2_%s.pkl' % c, 'rb')) for c in NET]); P = D['ord2']; up = (V['accuracy'] - P['accuracy']).mean(1)
for k, c in (('accuracy', 100), ('agreement', 100), ('loss', 1)):
    x = c * (V[k] - P[k]); m = x.mean(1)
    print('  %-10s %s; up in %d networks, down in %d, same sign as accuracy in %d' % (k, interval(x.mean(0)), (m > 0).sum(), (m < 0).sum(), (m * up > 0).sum()))

print('\nSect. 5.4, games from 120 won positions per network against Stockfish')
wins = {}
for kind, name in (('play2', 'repetitions barred'), ('play', 'repetitions allowed')):
    for mode in ('policy', 'value'):
        r = [pickle.load(open(H + 'checks/out/%s_%s_%s.pkl' % (kind, c, mode), 'rb'))[2] for c in NET]
        w = wins[kind, mode] = np.array([sum(x == 'win' for x in q) for q in r])
        print('  %-19s by %-6s %4d of %d games won; Leela %d to %d, Maia %d to %d; Leela ahead in %d of 36 pairs' % (
            name, mode, w.sum(), sum(map(len, r)), w[9:].min(), w[9:].max(), w[:9].min(), w[:9].max(), (w[9:][:, None] > w[:9][None]).sum()))
print('  rank correlation of the wins by policy (repetitions barred) with')
for s, name in (('ord', 'original positions'), ('ord2', 'second set')):
    for part, v in (('drawn', 0), ('won', 1)):
        u = D[s]['best'] == v
        print('    %-18s %-5s: ' % (name, part) + ', '.join('%s %.2f' % (n, np.corrcoef(rank(D[s][k][:, u].mean(1)), rank(wins['play2', 'policy']))[0, 1]) for n, k in
              (('mean loss', 'loss'), ('best move', 'agreement'), ('accuracy', 'accuracy'))))
