"""Check Corollary 1 on the chess endgames: D > 2e for every pair of networks with different accuracies.

D is the share of positions in which two networks play different moves, e the error rate of the less
accurate one. With error rates e_A <= e_B, both are right with different moves in a share
d >= D - (e_A + e_B) = D - (2e - delta), so D > 2e implies d > delta (Proposition 1).

Run from the root of the repository:  python code/corollary_check.py
"""
from itertools import combinations

import numpy as np

import chess_results as R

for name, label in (("A", "first 2,000 positions"), ("B", "new 2,000 positions")):
    s = R.Set(name)
    moves, right = np.array(s.chosen), s.accuracy.astype(bool)
    error = 1 - right.mean(1)
    ratio, holds, bound = [], 0, True
    for a, b in combinations(range(len(moves)), 2):
        if error[a] == error[b]:
            continue
        D = np.mean(moves[a] != moves[b])
        d = np.mean(right[a] & right[b] & (moves[a] != moves[b]))
        e = max(error[a], error[b])
        ratio.append(D / (2 * e))
        holds += D > 2 * e
        bound &= d >= D - error[a] - error[b] - 1e-12
    print(f"{label}: D > 2e in {holds} of {len(ratio)} pairs, smallest D/(2e) = {min(ratio):.2f}, "
          f"bound on d holds in all pairs: {bound}")
