*English translation of [`../plans/plan3_experiment3.md`](../plans/plan3_experiment3.md), made on 29 December 2026. The Korean file is the original. "Long" and "short" training are "much" and "little" training in the original.*

# Added test plan 3: agents with different amounts of training, and "search without preference"

Written: 2026-12-27 01:18 (computer clock). Written before the 72 agents below were trained. The first plan (01:04) had 3 amounts of training × 6 agents; it was changed to this design before a single grading result had been seen. About 30 agents trained first were used only for their true accuracy, to choose the amount of short training; their grading scores were not computed.

## Already seen before writing
- With the 56 earlier agents, self-grading without preference had the right order in all 200 pairs. But in all these pairs the AlphaZero-style agent is more accurate, so a method biased toward AlphaZero-style could get them all right, too.
- Bias of the earlier agents (graded difference − true difference; positive favors AlphaZero-style; percentage points), in the order Connect Four Experiments 1 and 2, Othello Experiments 1 and 2: self-grading without preference +3.4, +2.0, 0.0, −0.5. Self-grading with a separate search of every move +5.2, +5.5, +5.3, +7.4.
- In a Connect Four comparison in which PPO (Experiment 2) is truly 3.8 percentage points more accurate than AlphaZero-style (Experiment 1): self-grading without preference got the order right (+1.9), and when other agents graded without preference, the bias was 0.0. Self-grading with a separate search of every move did not get the order right (−0.2, 18 of 48 pairs).
- So criterion 4 will probably not be passed in Connect Four. The criterion is not widened.

## 72 new agents
2 games × 2 methods × 2 amounts of training (long, short) × 9 new seeds. 128 hidden units.
| | Connect Four long | Connect Four short | Othello long | Othello short |
|---|---|---|---|---|
| AlphaZero-style | 3 million moves | 1 million moves | 3 million moves | 100,000 moves |
| PPO | 10 million moves | 3.33 million moves | 10 million moves | 330,000 moves |

The graded positions are the same 12,000 random positions as in Experiment 1. 100 visits. If several moves have the same number of visits, the expected value of choosing one at random is used. In the search without preference, all moves get the same probability, but with random differences of at most 0.1%, so that moves with a low number are not picked first inside the search either. The share of positions in which the judge chose a right move is reported as well. Intervals are Welch t 95% intervals with one training run as one sample.

## Criteria
1. In all 4 comparisons of the two methods with the same amount of training (long with long, short with short), ordinary self-grading favors PPO relative to the true difference (the 95% interval of the bias is on PPO's side of 0).
2. In all 4 comparisons of two groups of the same method with different amounts of training, the order of ordinary self-grading is the true one (both 95% intervals exclude 0 and have the same direction). If the true difference is not clear, no verdict.
3. If PPO (long) is truly more accurate than AlphaZero-style (short) (95% interval above 0), self-grading without preference also puts PPO ahead (95% interval above 0). If it is not truly more accurate, no verdict.
4. The bias of self-grading without preference has its 95% interval within ±2 percentage points in all 6 comparisons (long with long, short with short, PPO long against AlphaZero-style short, 2 games).
5. In chess, if 9 Maia networks grade without preference, Leela is ahead (2,000 positions, 95% interval from resampled positions above 0).
6. The mean of other agents that grade without preference has the 95% interval of its bias within ±2 percentage points in all 6 comparisons. The other agents are the remaining 35 of the same game.

Questions (no criterion): Does self-grading with a separate search of every move get the order right in comparison 3? If other agents search every move separately, is the bias within ±2 percentage points? How does self-grading corrected with 300 exact answers from late positions do? What if all judges come from one method?

±2 percentage points was chosen to be smaller than 3.0 percentage points, the smallest true difference in the earlier experiments.

## Addition (2026-12-27 01:19, without having read a single grading score of the new agents)
Seen while testing the analysis code with the agents of the earlier Experiment 1: when other agents grade without preference, the bias was +1.5 [+1.2, +1.8] in Connect Four and +3.5 [+3.2, +3.9] in Othello. So criterion 6 will probably not be passed in Othello. The criterion is left as it is. When other agents search every move separately, it was +1.2 [+0.9, +1.4] and +0.6 [+0.3, +0.8], so this question is raised to a criterion.

7. The mean of other agents that grade with a separate search of every move has the 95% interval of its bias within ±2 percentage points in all 6 comparisons.
