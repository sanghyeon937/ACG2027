*English translation of [`../plans/plan5_new_chess_positions.md`](../plans/plan5_new_chess_positions.md), made on 29 December 2026. The Korean file is the original.*

# Added plan 5: testing the two chess remedies on new positions (written before the run, 2026-12-27)

The chess remedies had been tested on 2,000 positions for which the results of other methods had already been seen. So they are tested again on new positions that have never been used.

## Conditions
- Positions: 2,000 new positions with 4 pieces. They are drawn like the confirmation positions (up to 90 from each of 30 combinations of pieces, only positions in which the result depends on the move, shuffled, the first 2,000), seed 2029. Positions that overlap with any used so far (trials, 400, 1,500, 500, the two sets of 2,000) are dropped.
- Graded networks: 9 Maia and 4 Leela networks. They play the most probable move. The exact answers come from the Syzygy tablebases.
- Judges: Maia 1100, 1300, 1500, 1900. A network does not grade itself. If several moves have the same number of visits, they share the credit.
- Ways of grading
  - (a) Same move, 100 visits
  - (b) Search without preference (500 visits), accepting differences in value up to 0.1
  - (c) A separate search of 25 visits for every move, accepting differences in value up to 0.1
  - (d) Mean loss by the values of (c) (mean difference in value between the best move and the played move)
- The difference is the mean of the 4 Leela networks minus the mean of the 9 Maia networks; the interval is the 95% interval from drawing the positions again 2,000 times.

## Criteria
1. Graded by (a), Leela is behind (interval below 0).
2. Graded by (c), Leela is ahead (interval above 0).
3. Graded by (b), Leela is ahead (interval above 0).
4. If (a) is split by the number of right moves, Leela is ahead where only one move is right (interval above 0) and behind where two or more are (interval below 0).
5. Graded by (d), Leela is ahead (the loss is smaller and the interval excludes 0).

If the interval of the true difference in accuracy contains 0, there is no verdict on 1, 2, 3 and 5. All five are expected to pass. If 2 or 3 does not pass, the abstract and the advice will claim that much less for the chess remedies. So far there are 41 criteria; with these five, 46.

## To be reported without a criterion
Correct pairs out of 36, correct pairs among those with a clear true difference, the value for the answer "Leela is always ahead", and the rank correlation over the 13 networks.
