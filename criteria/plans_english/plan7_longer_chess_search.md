*English translation of [`../plans/plan7_longer_chess_search.md`](../plans/plan7_longer_chess_search.md), made on 29 December 2026. The Korean file is the original.*

# Added plan 7: is the order still reversed if the chess judges search 1,000 and 10,000 visits? (written before the run)

- Written: 2026-12-27 19:44 (Korean time)
- File fingerprints (first 16 digits of SHA-256): analysis code an12.py 9641a618a924c3f9, run code t12.py ccf81549c233acc3, grading code long.py f42f7df62aa5809c, search code cz.py c6c150a790267cfd, positions ord.pkl 0425dc7cec28c2d0

## Why
The paper says that Maia judges that are right more than 99% of the time reversed the order of Leela and Maia. So far there are only results for 100 and 500 visits. This test is added to see whether the same thing remains with longer searches. The results for 100 and 500 visits in the same positions have already been seen. In the drawn positions, Leela minus Maia was −13.9 [−16.7, −11.4] with 100 visits and −11.5 [−14.2, −8.9] with 500 (true +3.8). The results for 1,000 and 10,000 visits have not been seen in any position.

## Conditions
- Positions: the first 2,000 of the paper (seed 2027). 600 are drawn (a draw with best play), 1,400 won.
- Judges: Maia 1100, 1300, 1500, 1900, the same four as in the other tests of the paper. A network does not grade itself.
- Graded agents: 9 Maia and 4 Leela networks. They play the most probable move.
- Grading: same-move rule. Right if it is the most visited move; if several moves have the same number of visits, they share the credit.
- Search: the same code and settings as in the earlier tests (c = 1.5, value 0 for unvisited moves, no noise). 1,000 visits in all 2,000 positions, 10,000 visits in the 600 drawn positions.
- The difference is the mean of the 4 Leela networks minus the mean of the 9 Maia networks. The interval is the 95% interval from drawing the positions again 2,000 times.
- Only to measure speed and memory, 8 positions of another set (seed 2028) were run once. Their results were not looked at.
- The analysis code was tested on the stored results for 100 visits and gave the values above again (−13.9; the ends of the interval differ by 0.1–0.2 because the random numbers of the resampling differ).

## Criteria
1. In the drawn positions, the 95% interval of the difference seen by judges with 1,000 visits is below 0.
2. In the drawn positions, the 95% interval of the difference seen by judges with 10,000 visits is below 0.

Criterion 1 is expected to pass. For 2 there is no expectation. So far there are 48 criteria; with these two, 50.

## How the result will be used
- If both pass, the two values go into Sect. 5.4, and the abstract says that searching longer did not repair it.
- If one does not pass, Sect. 5.4 says, with the values, that the shortfall shrinks with long searches but mean loss restores the order with about 500 visits. The abstract is limited by the words "after a short search".
- Either way the result goes into the paper, and the number at the mark (F) is corrected.

## To be reported without a criterion
With 1,000 visits, the difference in all positions, in won positions, in positions with fewer than 9 right moves and with only one. The values for 300, 500 and 3,000 visits. The number of correct pairs. The accuracy of the judges.
