# Criteria written down before the results

[`criteria.csv`](criteria.csv) lists the 50 criteria with their results: 40 were met, 10 were not. The KICS paper gives these totals. The last column names the section of a longer English manuscript, which was not submitted, that uses the result; it is empty for the 13 that the manuscript leaves out for space. The intervals are those of the original runs; most come from random resampling, so their last digit can differ from the published ones by 0.1.

`plans/` holds the ten original plans, in Korean, and [`plans_english/`](plans_english) their English translations. All plans were written on 27 December 2026, each before the results that it concerns. They have no independent time stamp.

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

- Times: plans 1, 2, 6 and 7 and the first chess plan give Korean time (UTC+9), plans 3 and 4 the clock of the computer that ran the experiments (UTC), the other three only the date.
- In plans 4 to 7, the sentences that say why the test was added were reworded or shortened on 27 and 28 December 2026, after the results. Their conditions, criteria and numbers were not changed. The other six are unchanged except for their file names.
- File names and SHA-256 prefixes in the plans refer to the programs and positions of that time. They are in the [full record](https://github.com/sanghyeon937/KICS2027/tree/02f825c9d5f5fc663f8aca044c8b6d2eea6de996); its `criteria/check_fingerprints.py` compares the prefixes with the files.
