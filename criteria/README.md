# Criteria and plans

`criteria.csv` lists the 50 criteria with the result and the outcome of each. `(F)` marks the ten that were not met; the last column names the section of the paper that says so.

`plans_ko/` holds the plans in Korean. All were written on 27 December 2026, before the results that they concern. Plans 1, 2, 6 and 7 and the first chess plan give Korean time (UTC+9), plans 3 and 4 the clock of the computer that ran the experiments (UTC), and the other three only the date. They have no independent time stamp. Six plans are unchanged except for their file names. In four (`plan4_matched_concentration.md`, `plan5_new_chess_positions.md`, `plan6_chess_own_search.md`, `plan7_longer_chess_search.md`), the sentences that say why the test was added were reworded or shortened on 27 and 28 December 2026, after the results; their conditions, criteria, numbers and SHA-256 prefixes were not changed.

| Plan | Original file name | About | Criteria | Met |
|---|---|---|---|---|
| `plan1_two_games.md` | 자기채점-계획.md | Experiments 1 and 2: own search, other agents as judges, correction with solved late positions, matched concentration | 14 | 11 |
| `plan2_separate_search.md` | 자기채점-추가계획.md | a separate search for every move, in Experiment 2 and in chess; added after Experiment 1 | 3 | 3 |
| `plan3_experiment3.md` | 자기채점-추가계획3.md | Experiment 3: agents trained for different lengths, search without the judge's preference; one chess criterion | 7 | 3 |
| `plan4_matched_concentration.md` | 자기채점-추가계획4.md | matched concentration in Experiment 3; chess search without preference and with the tolerance | 3 | 1 |
| `plan_chess1_networks.md` | 체스-계획.md | 13 public chess networks | 4 | 4 |
| `plan_chess2_new_positions_and_stockfish.md` | 체스-추가계획.md | the 2,000 test positions; Stockfish as judge | 6 | 6 |
| `plan_chess3_two_uses.md` | 체스-추가계획2.md | two ways to use the same networks, on another 2,000 positions | 4 | 3 |
| `plan5_new_chess_positions.md` | 자기채점-추가계획5.md | the chess remedies on 2,000 new positions | 5 | 5 |
| `plan6_chess_own_search.md` | 자기채점-추가계획6.md | own search in chess on the new positions | 2 | 2 |
| `plan7_longer_chess_search.md` | 자기채점-추가계획7.md | chess judges with 1,000 and 10,000 visits | 2 | 2 |

`python criteria/check_fingerprints.py` compares the SHA-256 prefixes written in the plans with the files of this repository.
