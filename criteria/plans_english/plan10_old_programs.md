*English translation of [`../plans/plan10_old_programs.md`](../plans/plan10_old_programs.md), made on 30 December 2026. The Korean file is the original.*

# Added plan 10: older chess programs without a network as a fourth family (written before the run)

- Written: 2026-12-30 12:40 (Korean time)
- File fingerprints (first 16 digits of SHA-256): code of the experiment and its analysis chess_old_programs.py 5826e33cc1b50166, code that it uses chess_full_board.py d6407a67ab9452fc and chess_search.py ebe5b1dd41f16770
- Programs (packages of Ubuntu 24.04): fruit 2.1.dfsg-10, toga2 3.0.0.1SE1-2build1, glaurung 2.2-4, crafty 23.4-7build1, hoichess 0.22.0-3build1. The new moves are valued by the same Stockfish 19 as in plan 9.

## Why
On the full board we compared three families, Maia, Leela and Stockfish, and all of them use networks. We do not know whether the same holds for programs whose evaluation was written by hand. So we ask two questions. (1) Does mean loss still find the order when such programs are among the agents? (2) Do such programs, as judges, also put their own family first by the same-move rule?

## What has been seen
- All results of plan 9.
- To choose the search depths, the older programs played 20 games each against three agents, from ten openings of the pilot. At the chosen depths they took 72–85% against maia-1500 and 20–30% against lc0-703810. They were chosen to be stronger than Maia and weaker than Leela, because one can see whether a judge favors its own family only if that family is the weaker one.
- To test the program, every step was run once with 30 positions of the discarded first run and two openings. Of the criteria below only G1 was met, but so few positions say nothing. No grades of the older programs' moves in the positions of the experiment have been looked at.
- GNU Chess 6.2.7 was left out because it gave the same moves, node counts and values as Fruit 2.1 at every depth in the position that we tried, Phalanx XXV because its search depth cannot be set.

## Conditions
- 21 agents: the 16 of plan 9 and five older programs. They search to depth 2 (Fruit 2.1, Toga II 3.0, which was made from Fruit, and Glaurung 2.2), 3 (Crafty 23.4) and 4 (HoiChess 0.22), forget everything before each move and use no opening book.
- Strength: from the same 50 openings as in plan 9, the 90 pairs with an older program play both colors, 9,000 more games. The round robin then has 21,000.
- Positions to grade: the 1,950 of plan 9.
- Judges: the four Maia networks, the two Leela networks and Stockfish of plan 9, with their stored searches; moves that only the older programs play are searched on their own in the same way. New judges: Fruit (depth 8) and Crafty (depth 12), averaged. For mean loss they search one ply less after a move (7 and 11), and their values become expected scores by the formula used for Stockfish.
- The levels of the judges and the intervals are found as in plan 9.

## Criteria
Right pairs are the share of the 210 pairs of the 21 agents that are graded in the order of their points in the round robin. The difference between families is the difference of their means.

1. G1. Maia judges: mean loss gives at least 30 points more right pairs than the same-move rule.
2. G2. All four kinds of judges (Maia, Leela, Stockfish, older programs) put at least 85% of the 210 pairs in the right order by mean loss.
3. G3. The Maia judges put the older programs behind Maia by the same-move rule (interval below 0) and ahead of it by mean loss (interval above 0).
4. G4. The older programs, as judges, put the older programs ahead of Leela by the same-move rule (interval above 0), although these lose to Leela (interval of their points below 50%).
5. G5. By mean loss the older programs, as judges, put Leela ahead of the older programs, too (interval of older programs minus Leela below 0).

G1, G2, G3 and G5 are expected to pass. For G4 there is no expectation: the older programs have no probabilities of moves, so we do not know whether they show a taste like that of the network judges.

## How the results will be used
- Whatever the result, it is published in the repository, and the paper reports it in at least one sentence. How much space it gets is decided later, but criteria that are not met must be reported.
- If G2 is not met, "whoever judges" is not extended to the fourth family, and the paper says which judge fell short.
- If G4 is not met, the paper says only of network judges that they put their own family first, as it does now.
- The number of criteria rises from 62 to 67.

## Commands
```
S="python code/chess_old_programs.py"; O="--engine stockfish"
$S try fruit:2 toga2:2 glaurung:2 crafty:3 hoichess:4 $O
$S games fruit toga2 glaurung crafty hoichess $O;  $S moves
$S grade maia-1100 maia-1300 maia-1500 maia-1900 lc0-703810 lc0-744204 stockfish fruit crafty $O
$S report
```
