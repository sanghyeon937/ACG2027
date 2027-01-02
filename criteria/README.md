# Criteria written down before the results

[`criteria.csv`](criteria.csv) lists the 72 criteria with their results: 61 were met, 11 were not. The last column names the section of the paper that uses the result; it is empty for those that the paper leaves out for space, all of them met. The intervals are those of the original runs; most come from random resampling, so their last digit can differ from the published ones by 0.1.

`plans/` holds the fourteen original plans, in Korean, and [`plans_english/`](plans_english) their English translations. The first ten were written on 27 December 2026, plans 8 to 11 on 30 December 2026, each before the results that it concerns. They have no independent time stamp.

| Plan | About | Criteria | Met |
|---|---|---|---|
| `plan1_two_games.md` | Experiments 1 and 2: own search, other agents as judges, matched top probability, correction with solved positions | 14 | 11 |
| `plan2_separate_search.md` | separate searches in Experiment 2 and in chess; added after Experiment 1 | 3 | 3 |
| `plan3_experiment3.md` | Experiment 3: long and short training, search with equal probabilities; one chess criterion | 7 | 3 |
| `plan4_matched_concentration.md` | matched top probability in Experiment 3; equal probabilities and tolerance in chess | 3 | 1 |
| `plan_chess1_networks.md` | the 13 chess networks, on earlier positions | 4 | 4 |
| `plan_chess2_new_positions_and_stockfish.md` | the 2,000 test positions (set A), Stockfish as judge | 6 | 6 |
| `plan_chess3_two_uses.md` | play by policy and by value, on another 2,000 positions (set C) | 4 | 3 |
| `plan5_new_chess_positions.md` | the remedies on 2,000 new chess positions (set B) | 5 | 5 |
| `plan6_chess_own_search.md` | own search in chess, on set B | 2 | 2 |
| `plan7_longer_chess_search.md` | chess judges with 1,000 and 10,000 visits | 2 | 2 |
| `plan8_full_board.md` | full-board chess against a round robin, with Stockfish as a third family; judged on the run of plan 9 | 12 | 12 |
| `plan9_full_board_again.md` | the same experiment again, with corrected inputs of the networks and new openings and positions | | |
| `plan10_old_programs.md` | five older chess programs without a network as a fourth family, as agents and as judges | 5 | 4 |
| `plan11_searching_networks.md` | the graded networks search, too, with 100 visits per move | 5 | 5 |

- Times: plans 1, 2 and 6 to 11 and the first chess plan give Korean time (UTC+9), plans 3 and 4 the clock of the computer that ran the experiments (UTC), the other three only the date.
- In plans 4 to 7, the sentences that say why the test was added were reworded or shortened on 27 and 28 December 2026, after the results. Their conditions, criteria and numbers were not changed. The other ten are unchanged except for their file names.
- Plan 8 was carried out twice. After the first run we found that the networks had been given wrong inputs, so that they hardly ever castled ([plan 9](plans_english/plan9_full_board_again.md) says how). We discarded that run, corrected the programs and repeated the whole experiment with new openings and positions. The verdicts on F1 to F12 in `criteria.csv` and in the paper are those of the second run. Both runs:

  | | First run (discarded) | Second run |
  |---|---|---|
  | F1 | met: +15.7% of the points | met: +32.2% of the points |
  | F2 | met: -16.7 [-18.2, -15.1] | met: -16.6 [-18.3, -14.9] |
  | F3 | met: +0.6 [+0.5, +0.8] | met: +1.1 [+0.9, +1.3] |
  | F4 | met: +62.8 [+48.7, +66.7] | met: +61.5 [+51.3, +65.4] |
  | F5 | met: +64.1 [+52.6, +67.9]; -3.8 [-9.0, +7.7] | met: +59.0 [+51.3, +65.4]; -5.1 [-9.0, +2.6] |
  | F6 | met: -11.3 [-12.9, -9.7] | met: -10.5 [-12.2, -8.9] |
  | F7 | met as a tie: +0.0 [-3.8, +20.5] | met: +1.3 [-9.0, +3.8] |
  | F8 | met: 74 [68, 80]% of the points; place 9 | met: 76 [69, 83]% of the points; place 8 |
  | F9 | met: -21.4 [-23.2, -19.5] | met: -23.0 [-24.9, -21.2] |
  | F10 | met: -12.6 [-14.4, -10.7] | met: -13.1 [-14.8, -11.4] |
  | F11 | met: +1.1 [+0.9, +1.3] | met: +1.3 [+1.1, +1.6] |
  | F12 | met: +1.1 [+0.9, +1.4] | met: +0.9 [+0.6, +1.1] |

- One verdict of plan 10 changed when we corrected a mistake after the run. Crafty states its values from White's point of view, and we had read them as those of the side to move. We noticed it because Crafty alone did worse by mean loss (69%) than by the same-move rule (79%). Positions in which one side is a queen ahead confirmed it, and so did Stockfish's values, with which Crafty's correlated at -0.96 where White moves and at +0.97 where Black moves (corrected: +0.98 and +0.97). With the values as first read, the older programs as judges put 81% [76, 85] of the pairs in the right order by mean loss, and G2 was not met; with the corrected ones it is 85% [82, 90], and G2 is just met. G5 is not met either way (+0.2 [+0.1, +0.4] and +0.2 [-0.0, +0.3]). G1, G3 and G4 do not use these values. The corrected program graded all positions once more from the start; its values, in `data/old_programs/`, equal those of the first reading turned round. The program, the values and the report of the first reading are in `data/old_programs/first_reading/`.
- Plans 9 and 10 name the SHA-256 prefixes of `code/chess_full_board.py` and `code/chess_search.py`, which have not changed since, and of `code/chess_old_programs.py`; the version that plan 10 names is in `data/old_programs/first_reading/`, the one in `code/` differs from it only in how it reads Crafty's values. Those that plan 8 names are the programs of the first run, in `data/full_board_first_run/programs/`.
- Criteria F1 to F8 repeat a pilot with the same networks (`data/full_board_pilot/`, with the same fault as the first run) on new openings and positions. F9 to F12 concern Stockfish as an agent, whose grades had not been looked at before the first run.
- Plan 11 was written after a first look at searches that were already stored; the plan lists what had been seen. It names the SHA-256 prefixes of `code/chess_searching_networks.py` and of `code/chess_full_board.py`, `code/chess_search.py` and `code/chess_results.py`; the last three have not changed since. After the run we corrected one part of the report, which concerns no criterion: for the endgames with 400 visits per move, it had averaged the values themselves over the judges, although the judges differ in level and no network judges itself. Now it averages the loss against the best move that a network plays, as elsewhere. With this, the Maia judges order 27 of the 36 pairs of a Leela and a Maia network correctly in both sets, not 23. The version that the plan names is in `data/searching_networks/as_planned/`. Openings 1 to 12, the moves of the six networks that never judge, and the searches with 400 visits per move on the full board and for set B were computed on an ARM processor, everything else on an x86 one, with the same versions of numpy and onnxruntime. Searched again on the x86 processor, all 11,700 moves of the six networks were the same.
- File names and SHA-256 prefixes in the other plans refer to the programs and positions of that time. They are in the [full record](https://github.com/sanghyeon937/perfect-judge/tree/02f825c9d5f5fc663f8aca044c8b6d2eea6de996); its `criteria/check_fingerprints.py` compares the prefixes with the files.
