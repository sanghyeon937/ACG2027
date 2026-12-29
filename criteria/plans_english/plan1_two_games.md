*English translation of [`../plans/plan1_two_games.md`](../plans/plan1_two_games.md), made on 29 December 2026. The Korean file is the original.*

# Plan of the self-grading experiment (written before seeing the results)

- Written: 2026-12-27 00:17 (Korean time)
- File fingerprints (first 16 digits of SHA-256): experiment code 44ab059ad48b0c36, code for the large networks f8d98b37b212fb08, analysis code 63b4e7ac8756215c, order of the runs 2c27b548a69b3e05
- This hypothesis was found while analyzing the 32 agents of the earlier main experiment again. So it is tested with agents from new seeds and on new positions. The earlier agents and positions are not used.

## Question

If the moves of an agent are graded by the agent's own search, is the ranking of the two training methods reversed? What if other agents grade them? Can 300 exact answers from late positions repair it?

## Conditions

- Games, training methods and search settings are the same as in the earlier main experiment.
- Experiment 1: 128 hidden units, PPO 10 million moves, AlphaZero-style 3 million moves (64 visits), 8 agents per game and method. Seeds 6101–6108, 6201–6208 (Connect Four), 6301–6308, 6401–6408 (Othello)
- Experiment 2: 256 hidden units, PPO 30 million moves, AlphaZero-style 10 million moves, 6 agents per game and method. Seeds: the values above plus 50
- Positions: per game 12,000 new random positions from the middle of the game and 3,000 late positions. All agents are graded in the same positions. As a secondary set, 500 positions per agent collected from games that the agents played.
- Grading: right if the move that the search visits most is the agent's move. Self-grading uses the agent's own network, outside grading the networks of all other agents.
- Correction: 300 exact answers from late positions, logistic regression with 4 inputs (as in the earlier main experiment). Drawn 20 times.
- The difference is AlphaZero-style − PPO. One training run is one sample, with Welch t intervals.

## Criteria (passed only if met in both games; 100 visits, random positions)

- **A1. Self-grading reverses the ranking.** The interval of the true difference in accuracy is above 0, and the interval of the difference in self-graded scores is below 0.
- **A2. It stays reversed with ten times the search.** With 1,000 visits, the interval of the difference in self-graded scores is below 0.
- **A3. Outside grading gets the ranking right.** The interval of the difference in outside scores is above 0, and at least 90% of the pairs of agents, judge by judge, are in the right order.
- **A4. The outside score itself cannot be trusted either.** In all four cases (2 methods of the agent × 2 methods of the judge), the interval of the signed error of outside grading is below −5 percentage points.
- **A5. A correction restores the ranking.** The interval of the difference in corrected scores is above 0, and with a single draw of the 300 answers at least 90% of the pairs are in the right order.
- **A6. Why it takes its own side.** (a) In positions where the agent is right and several moves are right, and (b) in positions where the agent is wrong, the judge picks the agent's move more often in self-grading than in outside grading. For both methods, (a) is at least 10 percentage points, and the intervals of (a) and (b) are above 0.
- **A7. Concentration is the cause.** If the concentration of the probabilities that the search uses is made the same (mean of four levels), the interval of the difference in self-graded scores is above 0.

In Experiment 2 the same criteria are called B1–B7. If the true ranking in Experiment 2 is not AlphaZero-style > PPO, B1–B3, B5 and B7 are recorded as not applicable.

To be reported as secondary results: A1–A6 in the positions from actual play, the results of direct games, whether judges are more generous to agents trained with their own method, the calibration error, and the small agents graded by the large networks.

Already seen in a preliminary analysis: in the Connect Four positions from actual play, PPO networks got the ranking wrong even as outside judges. A3 is a criterion for random positions only.

No seeds are changed or added. Items that do not pass are reported as they are.
