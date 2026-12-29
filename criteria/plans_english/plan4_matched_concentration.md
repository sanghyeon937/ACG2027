*English translation of [`../plans/plan4_matched_concentration.md`](../plans/plan4_matched_concentration.md), made on 29 December 2026. The Korean file is the original.*

# Added test plan 4: self-grading with matched concentration (Experiment 3) and chess grading without preference

Written: 2026-12-27 03:54 (computer clock). Written before the two tests were run. Grading with matched concentration had not been tested in Experiment 3, and "grading without preference that accepts small differences in value" had not been tested in chess; these tests do that.

## Already seen before writing
- Experiments 1 and 2: with the concentration of the judge's probabilities set to one of the values 45, 60, 75 and 90%, self-grading got the order right in all four conditions. But in all four conditions the AlphaZero-style agents are more accurate, so a method biased toward AlphaZero-style could get them all right, too.
- Experiment 3: self-grading without preference with 100 visits: 697 of 972 pairs, largest bias 6.4 percentage points. Ordinary self-grading: 527 of 972 pairs, 13.4 percentage points.
- Chess (2,000 positions): four Maia networks (1100, 1300, 1500, 1900) grading by the same-move rule −16.5 percentage points, with a separate search of 25 visits for every move +2.3. In the first 1,000 positions, accepting small differences in value after 500 visits −9.4. Nine Maia networks searching 100 visits without preference and grading by the same-move rule −0.1 [−0.7, 0.4].

## Test A: self-grading with matched concentration in Experiment 3
The 72 new agents are used again. The judge's probabilities are given a temperature so that the mean of the highest probability over 12,000 positions is 45, 60, 75 or 90%; then 100 visits and the same-move rule. The code is that of Experiments 1 and 2.
- Criterion 1. In the comparison in which PPO with long training is truly more accurate than AlphaZero-style with short training (two games), all four levels put PPO ahead (95% interval above 0).
- Criterion 2. In all 6 comparisons of criterion 4 of plan 3 (long with long, short with short, PPO long against AlphaZero-style short, 2 games), the 95% interval of the bias is within ±2 percentage points at all four levels.

## Test B: accepting small differences in value in chess search without preference
Four Maia networks, the 2,000 confirmation positions. All moves get the same probability (random differences of at most 0.1%), 500 visits. A move is right if the judge visited it and its value is at most 0.1 below that of the most visited move.
- Criterion 3. Leela is ahead (95% interval from resampled positions above 0).

To be reported without a criterion: the result when other agents grade with matched concentration, the same-move rule after 100 and 500 visits of the same search, and the result of 500 visits with the original probabilities extended to 2,000 positions.

Expectation: criterion 1 passes, criterion 2 does not, criterion 3 passes.
