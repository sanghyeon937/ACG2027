*English translation of [`../plans/plan9_full_board_again.md`](../plans/plan9_full_board_again.md), made on 30 December 2026. The Korean file is the original.*

# Added plan 9: the full-board experiment again, with corrected inputs of the networks (written before the run)

- Written: 2026-12-30 09:42 (Korean time)
- File fingerprints (first 16 digits of SHA-256): code of the experiment and its analysis chess_full_board.py d6407a67ab9452fc, search code chess_search.py ebe5b1dd41f16770, official build of Stockfish 19 (linux x86-64 universal) 0f83d24cc46d2c66

## Why again
After plan 8 had been run and analyzed, we found that the networks had been given wrong inputs. The code written for positions with four pieces had been used for full-board chess as it was.
- The inputs that tell whether castling is possible were always empty, and the probability of castling was read from the output of another move (the plain king move to g1 or c1). So the networks castled in only 0–0.6% of the games in which they could have. Stockfish did in 75–76%.
- The current position stood in for the seven earlier ones, and nothing marked a position that had occurred before.

So the first run of plan 8 is not used as a result of the paper. The pilot had the same fault.

The experiments on positions with four pieces are free of it: there is no castling, and for a position that is set up without a game, Leela Chess Zero also lets the current position stand in for the earlier ones. The corrected code reproduced the part of the stored results that we made again exactly.

## What has been seen
- All results of the first run. All twelve criteria were met (F7 as a tie). So the criteria are not predictions of an unknown result this time. They check whether the corrected experiment gives the same result on new data.
- With the corrected code only the inputs were tested. No results of games or grades have been looked at.

## What changes
- Inputs of the networks: the last eight positions, a mark for positions that have occurred before, castling rights and the count for the fifty-move rule. Castling is read from the output for the king taking its own rook. Another implementation (lczerolens 0.5.1) gave the same inputs and the same move numbers in all of 27,027 positions. Compared with Leela Chess Zero 0.32.1, the probabilities of the moves agreed within 0.08 percentage points and the values within 0.0001 for all 13 networks (150 positions from games and 50 with four pieces for each).
- All agents and judges know the earlier moves of the game, Stockfish too. In the search, too, the third occurrence of a position and the fifty-move rule give a draw.
- 50 new openings and 1,950 new positions to grade, with seed 2032, without those of the pilot and the first run.
- Maia 1900 with 100 and with 400 visits plays against the first network of this round robin.

All other conditions, the analysis and the criteria F1 to F12 are those of [plan 8](plan8_full_board.md).

## How the results will be used
- The paper gives the numbers of this run only. It says that the first run had a fault, and whether the two runs led to the same verdicts.
- If a criterion is not met, the claims are cut back as plan 8 says.
- The verdicts on F1 to F12 are those of this run. The number of criteria stays 62.

## Commands
```
S="python code/chess_full_board.py"; O="--seed 2032 --without full_board_pilot full_board_first_run --engine stockfish"
$S tournament --openings 50 $O;  $S tournament stockfish $O;  $S positions --per-network 150 $O
$S grade maia-1100 maia-1300 maia-1500 maia-1900 lc0-703810 lc0-744204
$S grade maia-1100 maia-1300 maia-1500 maia-1900 --visits 400
$S stockfish $O
$S match maia-1900 FIRST_OF_THE_LEAGUE --visits 100 $O;  $S match maia-1900 FIRST_OF_THE_LEAGUE --visits 400 $O
$S report
```
