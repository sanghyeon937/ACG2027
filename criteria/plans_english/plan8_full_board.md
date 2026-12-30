*English translation of [`../plans/plan8_full_board.md`](../plans/plan8_full_board.md), made on 30 December 2026. The Korean file is the original.*

# Added plan 8: do judges reverse the order of strength in full-board chess, too? (written before the run)

- Written: 2026-12-30 01:38 (Korean time)
- File fingerprints (first 16 digits of SHA-256): code of the experiment and its analysis chess_full_board.py 7474a52652b30e5d, search code chess_search.py 3a0493c81147c34d, official build of Stockfish 19 (linux x86-64 universal) 0f83d24cc46d2c66

## Why
So far the chess experiments used positions with four pieces, because the right moves are known there. It is still open whether the same thing happens in full-board chess with 32 pieces, and whether it happens when the yardstick is strength in real games rather than accuracy. So far only two families were compared, too, Maia and Leela. A third family is added to see whether putting its own family first is a problem of Maia alone.

## What has been seen
- Pilot (early on 30 December 2026): 13 networks, 3,120 games, 650 positions. By the same-move rule four Maia judges ordered only 31% of the pairs correctly (Leela minus Maia −15.0 points), by mean loss 87%. Maia 1900 with 400 visits beat the first network of the league in 40 games with 28 wins, 9 draws and 3 losses, but ranked it 7th of 12. **So criteria F1 to F8 check this again on new data.**
- For the Stockfish agents only the strength against seven networks was measured, to choose the numbers of nodes (20 openings of the pilot). How the judges grade the moves of these agents has never been looked at. **So F9 to F12 are predictions without knowledge of a result.**
- Positions and openings of the pilot are not used again. Its numbers are not used as results of the paper.

## Conditions
- 16 agents: nine Maia and four Leela networks (most probable move, no search) and Stockfish 19 with 100, 1,000 and 10,000 nodes per move.
- Strength: a round robin. 50 new openings (eight plies drawn from the policy of a random network), each with both colours; 78 pairs of networks, 7,800 games, and 42 pairs with Stockfish, 4,200 games. A game that has not ended after 200 plies is won if Stockfish 19 (100,000 nodes) sees 300 centipawns or more. Strength is the share of the points. Criteria F1 to F8 use only the games between networks.
- Positions to grade: 1,950 new ones, 150 from games in which each network draws its moves from its own policy, evenly between plies 10 and 80.
- Judges: Maia 1100, 1300, 1500 and 1900 (averaged), Leela 703810 and 744204 (averaged), Stockfish 19 (200,000 nodes). No network grades itself. The mean of the seven networks that never judge is the reference in every position, so that strict and generous judges are put on one level.
- Same-move rule: right if it is the most visited move of a search with 100 visits; moves with the same number of visits share the credit. The four Maia judges also search with 400 visits. Stockfish: right if it is the best move.
- Mean loss: every move that an agent played is searched on its own with 25 visits for its expected score; the difference from the best of the played moves is averaged over the positions. Stockfish: 200,000 nodes per move.
- Strength of the judge: Maia 1900 with 100 and with 400 visits plays 100 games each against the first network of the league (the same 50 openings with both colours).
- Intervals: 95%, from drawing positions and openings again 4,000 times. The networks are not drawn again. Seed 2031.

## Criteria
Right pairs are the share of pairs that are graded in the order of their points in the league. The difference between families is the difference of their means.

1. F1. All four Leela networks finish above all nine Maia networks.
2. F2. Same-move rule, Maia judges: the interval of Leela minus Maia is below 0.
3. F3. Mean loss, Maia judges: the interval of Leela minus Maia is above 0.
4. F4. Maia judges: mean loss gives at least 30 points more right pairs than the same-move rule.
5. F5. Going from Maia to Leela judges raises the right pairs by at least 30 points with the same-move rule and changes them by at most 15 points with mean loss.
6. F6. Maia judges with 400 visits, same-move rule: the interval of Leela minus Maia is still below 0.
7. F7. Stockfish as the judge: mean loss gives no fewer right pairs than the same-move rule.
8. F8. Maia 1900 with 400 visits beats the first network of the league (interval of its points above 50%), but its same-move rule does not put that network among the first three of 12.
9. F9. Same-move rule, Maia judges: the mean of Stockfish with 1,000 and 10,000 nodes is below that of the nine Maia networks (interval below 0).
10. F10. Same-move rule, Leela judges: the mean of these two is below that of the four Leela networks (interval below 0).
11. F11. Mean loss, Maia judges: these two are ahead of Maia (interval above 0).
12. F12. Mean loss, Leela judges: these two are ahead of Leela (interval above 0).

F1 to F11 are expected to pass. For F12 there is no expectation: it asks whether a weak judge's values can recognize the moves of an agent that is much stronger than the judge. So far there are 50 criteria; with these twelve, 62.

## How the results will be used
- If F2 or F3 does not pass, the paper does not say that rankings are reversed on the full board, or that mean loss repairs them.
- If F9 or F10 does not pass, the statement that judges put their own family first is limited to two families.
- If F11 or F12 does not pass, the advice and the limitations say that mean loss may not work for agents stronger than the judge.
- All criteria that do not pass are reported in the paper.

## To be reported without a criterion
Right pairs among all 16 agents, results of single judges, pairs within and between families, rank correlations, results by the source and the time of the positions, grading by the share of visits and by the three most visited moves.

## Commands
```
S="python code/chess_full_board.py"; O="--seed 2031 --without full_board_pilot --engine stockfish"
$S tournament --openings 50 $O;  $S tournament stockfish $O;  $S positions --per-network 150 $O
$S grade maia-1100 maia-1300 maia-1500 maia-1900 lc0-703810 lc0-744204
$S grade maia-1100 maia-1300 maia-1500 maia-1900 --visits 400
$S stockfish $O
$S match maia-1900 FIRST_OF_THE_LEAGUE --visits 100 $O;  $S match maia-1900 FIRST_OF_THE_LEAGUE --visits 400 $O
$S report
```
