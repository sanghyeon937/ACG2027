*English translation of [`../plans/plan_chess2_new_positions_and_stockfish.md`](../plans/plan_chess2_new_positions_and_stockfish.md), made on 29 December 2026. The Korean file is the original.*

# Plan of the added chess experiment (written before seeing the results, 2026-12-27)

## Background
When the earlier chess experiment (400 ordinary positions) was split again, the only judges that reversed the ranking were the Maia networks, which learned from human games. This was found after seeing the results, so it is tested on new positions. It is also tested whether grading by Stockfish, as it is really used in chess research, gets the ranking right.

## Positions and agents
- 2,000 new ordinary positions: 4-piece endgames, the same method as in the earlier experiment, seed 2027. All positions used before are left out.
- Agents: the most probable moves of the same 13 networks as before (9 Maia, 4 Leela).
- Exact answers: win, draw or loss from the Syzygy endgame tables. A move is right if it keeps the best result.
- All differences are the mean of Leela − the mean of Maia. The 95% intervals come from drawing the positions again 2,000 times.

## Judges
- Networks: the same search as before, 100 visits. A network does not judge itself.
- Stockfish 19, 1 thread, 128 MB hash, no endgame tables, started anew for every position.
  - A. As in LLM Chess: depth 20, is it the same as the one best move (MultiPV=1)?
  - B. As in ChessBench: every move is evaluated separately; is it the same as the move with the highest win probability? The paper used 50 ms per move; here 200,000 nodes per move (about 50 ms on this machine), so that the same values come out again. Win probability = 100/(1+exp(−0.00368208×centipawns)), mate is 100 or 0. If several moves have the same win probability, the expected value of choosing one at random (1/number) is used.
  - C. Repaired method: right if the win probability in the evaluation of B is at most 10 percentage points below that of the best move (Lichess's threshold for an "inaccuracy").

## Criteria to be tested on the new positions
- R0. Leela is truly more accurate: interval above 0. (If not, the verdicts below have no meaning.)
- R1. If Maia judges, the ranking is reversed: interval below 0.
- R2. If Leela judges, the order is right: interval above 0.
- R3. Even with half of each family, it is reversed: interval below 0.

## Stockfish: questions without a predicted direction
- S1. The difference with method A. Interval below 0: "reversed"; containing 0: "difference erased"; above 0: "right".
- S2. The difference with method B. Recorded by the same rule.

## Stockfish: criteria with a prediction
- S3. Both A and B mark scores down: although the best move is right in at least 98%, the scores of all 13 networks are more than 5 percentage points below their true accuracy.
- S4. Method C gets the order right (interval above 0), and the mean absolute error of its scores is smaller than with A and B.

## Secondary analysis
- The earlier positions (1,500 with few right moves, 400 ordinary) are graded with the same rules.
- Won and drawn positions are looked at separately, because in won positions choosing the move that wins faster may be a skill.
- The share of correctly ordered pairs among all pairs of the 13 networks.
