*English translation of [`../plans/plan_chess3_two_uses.md`](../plans/plan_chess3_two_uses.md), made on 29 December 2026. The Korean file is the original.*

# Plan of the added chess experiment 2 (written before seeing the results, 2026-12-27)

## Why
In the earlier 2,000 positions, among the 34 pairs of networks with a clear difference in accuracy, all 12 that Stockfish (as in LLM CHESS) got wrong involved Leela 591226. The other 22 pairs were all right. So the claim that "agreement with Stockfish is out of step with the ranking" rested on a single network. But when two uses of the same network were compared, playing by the value output was more accurate and yet agreed less with Stockfish. This was found after seeing the results, so it is tested on new positions.

## Method
- 2,000 new ordinary positions: 4-piece endgames, the same method as before, seed 2028. All positions used before are left out.
- Two ways of playing: (a) the most probable move, (b) the move with the best value output after playing one move ahead. All 13 networks play both ways.
- The exact answers and the settings of Stockfish are those of `체스-추가계획.md` (now [`plan_chess2_new_positions_and_stockfish.md`](plan_chess2_new_positions_and_stockfish.md)).
- All differences are (b) − (a), averaged over the 13 networks. The intervals come from drawing the positions again 2,000 times.

## Criteria
- T1. (b) is truly more accurate: interval above 0.
- T2. The score as in LLM CHESS is lower for (b): interval below 0.
- T3. T1 and T2 both hold without 591226, too.
- T4. Graded by the difference in win probability, (b) is higher: interval above 0.
- Question: which way the difference goes with the method of ChessBench is not predicted.
- Secondary: the drawn positions are looked at separately.
