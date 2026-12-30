*English translation of [`../plans/plan11_searching_networks.md`](../plans/plan11_searching_networks.md), made on 30 December 2026. The Korean file is the original.*

# Added plan 11: when the graded networks search, too (written before the run)

- Written: 2026-12-30 15:45 (Korean time)
- File fingerprints (first 16 digits of SHA-256): code of the experiment and its analysis chess_searching_networks.py 8510b3a5339a1636, code that it uses chess_full_board.py d6407a67ab9452fc, chess_search.py ebe5b1dd41f16770 and chess_results.py 05b1e79d93a97a2d
- The same Stockfish 19 as in plan 9 values new moves and decides games that have not ended.

## Why
In plans 9 and 10 all graded networks played their most probable move without search. Real programs usually search. So we ask two questions. (1) If the networks search, too, does the same-move rule stop reversing their order? (2) Does mean loss still find the order then?

## What has been seen
- All results of plans 9 and 10.
- What can be computed from the stored searches was computed first, on 2026-12-30 at 15:26 (Korean time), and its results are the reason for this plan.
  - Endgames: if the 13 networks play after a search of 100 visits, 99.2–99.5% of Maia's moves and 99.9–100.0% of Leela's are right. By the same-move rule the Maia judges still put Leela behind (set A −20.3, set B −19.3 points; none of the 36 pairs of a Leela and a Maia network right). By mean loss, too, the Maia judges did not find the order (8 and 13 of the 36 pairs). In set A the Leela judges ordered all 36 pairs correctly by mean loss, Stockfish 27.
  - Full board: difference between Leela and Maia when the six networks that serve as judges search. Same-move rule: Maia judges −21.2, Leela judges +21.0, Stockfish +7.8. Mean loss, in the 92–93% of the positions that already have all values: Maia judges 0.0, Leela judges +1.4, Stockfish +0.9.
- Not seen yet: games between searching networks, hence the share of right pairs; the moves of the other six networks after a search, and their grades; mean loss when the Maia judges search every move longer.
- That the program runs was tested only with four openings outside this experiment, 39 positions of the pilot, six networks and searches of 4 to 8 visits.

## Conditions
- 12 agents: the networks with the search of the judges (100 visits), playing the most visited move. The largest network, 752187, is left out because its search takes three times as long as that of the other Leela networks.
- Strength: all pairs play both colors from the first 20 of the 50 openings of plan 9: 66 pairs, 2,640 games. Games that have not ended after 200 plies are decided by Stockfish by the rule of plan 9 (100,000 nodes, won from 300 centipawns).
- Positions to grade: the 1,950 of plan 9.
- Judges: the four Maia networks, the two Leela networks and Stockfish of plan 9, with their stored searches; only moves without a value are searched on their own in the same way. No network judges itself. The levels of the judges are set by the six networks that never judge.
- 95% intervals come from drawing positions and openings again 4,000 times, as in plan 9.
- Looked at without a criterion: mean loss when the four Maia judges search every move of the agents with 400 visits instead of 25 (full board and endgames).

## Criteria
"Right pairs" are the share of the 66 pairs of agents that are graded in the order of their points in their round robin. The "difference" is the mean of the three Leela networks minus that of the nine Maia networks.

1. H1. In the round robin all three Leela networks finish above all nine Maia networks.
2. H2. By the same-move rule the Maia judges put Leela behind Maia (interval of the difference below 0).
3. H3. By the same-move rule the Maia judges order fewer than half of the pairs correctly (upper end of the interval below 50%).
4. H4. By mean loss the Maia judges order fewer pairs correctly than the Leela judges, and fewer than Stockfish (intervals of both differences above 0).
5. H5. By mean loss the Leela judges and Stockfish each order at least 85% of the pairs correctly.

H1 to H4 are expected to pass. For H5 there is no expectation.

## How the results will be used
- Whatever the result, it is published in the repository, and the paper reports it.
- The endgame results alone, which have been seen, already limit the statement that mean loss brings back the order with every judge: it holds for agents that do not search.
- If H2 or H3 is not met, the paper says that on the full board the reversal shrinks when the agents search.
- If H4 is not met, the paper says that the failure of weak judges was found only in the endgames. If it is met, the advice to use mean loss is limited to judges whose values are better than the agents' own.
- If H5 is not met, the paper says how often mean loss is right when the agents search.
- The number of criteria rises from 67 to 72.

## Commands
```
S="python code/chess_searching_networks.py"; O="--engine stockfish"
$S games --jobs 4;  $S adjudicate $O;  $S moves
$S grade maia-1100 maia-1300 maia-1500 maia-1900 lc0-703810 lc0-744204 stockfish $O
$S deeper --each 400 maia-1100 maia-1300 maia-1500 maia-1900
$S report
```
