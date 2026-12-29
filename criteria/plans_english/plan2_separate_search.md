*English translation of [`../plans/plan2_separate_search.md`](../plans/plan2_separate_search.md), made on 29 December 2026. The Korean file is the original.*

# Added plan: grading by a separate search of every move

- Written: 2026-12-27 02:28 (Korean time). The agents of Experiment 2 are still being trained, and not one grading result has been made.
- File fingerprints (first 16 digits of SHA-256): grading code b5732c307996f06a, chess grading code 20037cd22b983dfc
- Reason: in an analysis with the agents of Experiment 1 that was not in the plan, searching every possible move separately with 100 visits and grading by the difference in value got the ranking right both in self-grading and in outside grading. This result is tested in Experiment 2 and in chess. The method of counting moves with the same value as right together already exists in chess research (Equal-value Matching in Haworth et al., 2015).

## Added criteria

- **B8. With a separate search of every move the ranking is right.** In both games of Experiment 2, every move is searched with 100 visits and counted as right if its value is within 0.1 of the best move. In self-grading and in outside grading, each, the interval of the difference in scores (AlphaZero-style − PPO) is above 0 and at least 90% of the pairs are in the right order.
- **B9. The correction of outside grading is more accurate together with this method.** In the correction with 300 exact answers from late positions, if the inputs are changed to "the difference in value from the search of every move, and the best value", the mean calibration error of the two cases of outside grading is smaller than with the 4 earlier inputs (the interval of the difference per agent is below 0, in both games).
- **D5. In ordinary chess positions, too, the ranking of outside grading comes back.** In the 400 positions of the reference evaluation, every move is searched with 25 visits and counted as right if its value is within 0.1. The judges are 9 Maia networks and Leela 591226, 703810 and 744204. Where the judge is not the graded network itself, Leela gets a higher score than Maia in at least 90% of the cases (in truth Leela was more accurate in all 36 pairs; with the same-move rule it was 21%).
