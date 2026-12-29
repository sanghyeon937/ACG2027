*English translation of [`../plans/plan_chess1_networks.md`](../plans/plan_chess1_networks.md), made on 29 December 2026. The Korean file is the original.*

# Plan of the test with public chess networks (written before seeing the results)

- Written: 2026-12-27 00:37 (Korean time)
- File fingerprints (first 16 digits of SHA-256): search code c6c150a790267cfd, run code 852213650df71d6f, analysis code e4504768e2967cb1, positions 1b68b4a13fb2c853 99fe198895b8659f a5f58a4dae240b78

## Material

- 13 networks: 9 Maia networks 1100–1900 (trained on games between humans, public repository of CSSLab) and 591226, 703810, 744204 and 752187 from the releases of Leela Chess Zero. 791556 was left out because its policy output has another structure.
- Exact answers: Syzygy endgame tables from the python-chess repository (3 and 4 pieces). Positions with 5 or more pieces, for which there is no table, are not used.
- Evaluation positions: 4 pieces, the same number drawn at random for each kind. The main evaluation has 1,500 positions in which at most a third of the moves are right; the reference evaluation has 400 drawn from all positions in which the result depends on the move.
- Answers for the correction: 500 positions with 3 pieces in which at most a third of the moves are right
- Search: the same rule as in the two earlier games (100 visits, c = 1.5, value 0 for unvisited moves). It differs from the default settings of the Leela program.
- The concentration is changed only for Maia 1100, 1300, 1500, 1700 and 1900 (0.45 and 0.90, positions of the main evaluation).
- The networks are fixed public files, so intervals come from drawing the positions again 2,000 times (bootstrap).

## Criteria

- **D1. It takes its own side.** In positions where several moves are right and the agent is right, the same move is picked more often in self-grading than in outside grading. This holds for all 13, and the interval of the mean difference is above 0 (main evaluation).
- **D2. Outside grading marks scores down.** The signed error of outside grading is negative for all 13, and the interval of the mean is below 0 (main and reference evaluation).
- **D3. Concentration raises the score.** The move that the network chooses stays the same, but if the concentration is raised from 0.45 to 0.90, the self-graded score rises for all 5, and the interval of the mean difference is above 0.
- **D4. Answers from easy endgames repair outside grading.** With a correction from 3-piece answers, the error of the accuracy estimated by outside grading in 4-piece positions (absolute value, mean over 13) falls, and the interval of the difference is below 0.

The share of correctly ordered pairs is reported as it is, without a verdict. The patterns of D1 and D2 were already seen in a trial (552 positions, 5 networks). D3 and D4 have not been seen.
