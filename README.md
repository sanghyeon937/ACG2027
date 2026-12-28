# Who Judges the Player?

Code, trained networks, positions and criteria for the paper

> Sanghyeon An: **Who Judges the Player? Grading Moves by Search Agreement Can Reverse the Ranking of Game Agents.** Manuscript for Advances in Computer Games (ACG) 2027.

When the right move is unknown, game agents are sometimes graded by whether a search picks the same move. The paper tests this same-move rule in Connect Four, 6×6 Othello and four-piece chess endgames, where exact answers exist. The rule can reverse a ranking. What worked in all three games was one judge for all agents that searches each played move separately, with the mean loss in value as the score.

## Check the numbers of the paper

These commands need only Python 3 with numpy (`table1.py`, `games.py` and `tolerance.py` also gcc, `draw_figures.py` also matplotlib). No GPU, no chess networks and no Stockfish are needed.

| In the paper | Command | Reads | Time on 2 cores |
|---|---|---|---|
| Table 1 and Sect. 5.2: the agents of Experiments 1 and 2, graded by their own search and by each other | `python reproduce/table1.py` | the 56 networks and the positions; runs every search again | about 10 min |
| Sect. 5.1: direct games of Experiments 1 to 3 | `python reproduce/games.py` | the 128 networks; plays the games again | 1 min |
| Sect. 5.1: PPO agents trained with other entropy coefficients | `python followup4/entropy.py` | `followup4/entropy.csv` | 1 s |
| Sect. 5.1: the same agents against AlphaZero-style agents, with matched concentration and in direct games | `python followup4/entropy_more.py` | three tables in `followup4/`, `followup3/exp3_scores.npz` | 1 s |
| Table 2: rules and judges in Experiment 3 | `python reproduce/table2.py` | `followup3/exp3_scores.npz` | 30 s |
| Table 3 and Fig. 3: chess judges, and the number of right moves | `python reproduce/chess.py` | the stored searches in `chess/main/` | 10 s |
| Sect. 5.4: chess judges with up to 10,000 visits | `python test7/judge.py` | the stored visit counts in `test7/` | 5 s |
| Sect. 5.4: chess judges with other policy temperatures | `python followup4/temperature.py` | the stored visit counts in `followup4/` | 5 s |
| Sect. 5.4: chess judges with empty inputs for earlier positions | `python checks/empty_history.py` | the stored searches in `checks/out/` | 5 s |
| Sect. 5.4: mean loss from Stockfish | `python followup3/sf_mean_loss.py` | the stored values in `stockfish/out/` | 5 s |
| Sect. 6: value tolerances from 0.02 to 0.3 | `python checks/tolerance.py` | the 128 networks and the positions; runs every search again | about 16 min |
| Sects. 4 to 5.4: the other numbers of the text | `python reproduce/text_numbers.py` | networks, positions and stored results of all parts | 10 s |
| Figs. 2 and 3 | `python figures/draw_figures.py results/chess_drawn_won.csv exp3/result.pkl <folder>` | the two files named in the command | 5 s |
| The 50 criteria and their outcomes | [`criteria/criteria.csv`](criteria/criteria.csv) | | |

`results/chess_drawn_won.csv` holds the chess gaps of Fig. 3 and most of those in Sect. 5.4, with intervals over positions and the number of correctly ordered pairs, for all, drawn and won positions. Table 3 comes from `reproduce/chess.py`.

These numbers of the results have no command of their own here. [`criteria/criteria.csv`](criteria/criteria.csv) gives the intervals of own search on random positions, also with 1,000 visits (Sect. 5.1), and the nine chess judges without preference (−0.1 points, Sect. 5.4). The others are Experiment 3 with the win check (65 pairs, 82%), Othello with 10,000 visits, the effect of concentration alone (7–18 points) and the other search settings of Sect. 5.1. The search programs behind them are here; [`DETAILS.md`](DETAILS.md) describes them.

## Criteria written down before the results

[`criteria/`](criteria/) holds the ten plans and a table of the 50 criteria: 40 were met, 10 were not. The plans are the original Korean files; in four of them the sentences that say why the test was added were reworded after the results, and their conditions, criteria and numbers were not changed (see [`criteria/README.md`](criteria/README.md)). The table gives every criterion in English. Five plans record the SHA-256 prefixes of the code and positions that they refer to; `python criteria/check_fingerprints.py` compares them with the files here. The plans have no independent time stamp.

## Folders

`exp3/` and `test4/` to `test7/` hold the runs of plans 3 to 7. `followup1/` to `followup4/` and `checks/` hold post hoc checks.

| Folder | Contents |
|---|---|
| `reproduce/` | scripts that check the numbers of the paper |
| `criteria/` | criteria, outcomes, original plans |
| `results/` | chess gaps of the paper; scores of 13 networks by four Maia judges, position by position |
| `figures/` | Figs. 2 and 3 of the paper |
| `two_games/` | Connect Four and Othello: exact solver, training, search, analysis; `networks/` (128 agents), `positions/` |
| `chess/` | reading the networks, search, positions; `main/` holds the searches of 13 networks |
| `stockfish/` | grading with Stockfish 19; `out/` holds its stored values |
| `exp3/` | plan 3: Experiment 3, training and grading of 72 agents, analysis written before the scores were read |
| `test4/` | plan 4: matched concentration in Experiment 3; chess search without preference and with the tolerance |
| `test5/` | plan 5: the chess remedies on 2,000 new positions (`new_positions/`); post hoc: other search settings (`settings_and_measures/`) |
| `test6/` | plan 6: own search of the chess networks on the new positions; also a second solver without pruning (`plain.cpp`) |
| `test7/` | plan 7: chess judges with 1,000 and 10,000 visits |
| `followup1/`, `followup2/`, `followup3/` | 700 visits, start value of unvisited moves, policy temperature, positions whose moves all have the same result, a check for immediate wins, the most accurate judge |
| `followup4/` | 90 more PPO agents, trained with five entropy coefficients (`networks/`), their own-search scores, also with matched concentration, and direct games between them; chess judges with policy temperatures 1.359, 2 and 2.2 |
| `checks/` | larger search trees, other value tolerances, games from won chess positions against Stockfish and chess judges with empty inputs for earlier positions (`out/`) |

[`DETAILS.md`](DETAILS.md) describes every script and file format.

## Notes

- License: MIT, see [`LICENSE`](LICENSE). It covers the files in this repository.
- The chess networks are not included. `python chess/get_files.py` downloads them and the endgame tables from their official sources; their own licenses apply. Stockfish 19 is the official release `sf_19`.
- Times: the experiments ran on a computer whose clock is set to UTC. The log files (`exp3/t4.log`, `test5/new_positions/log`, `test6/log`, `test7/log`) and plans 3 and 4 give this clock; plans 1, 2, 6 and 7 and the first chess plan give Korean time (UTC+9); the other three give only the date. So plan 3 (01:18 UTC) was written at 10:18 Korean time, after Experiment 2. Plans 6 and 7 were written at 17:51 and 19:44 Korean time, and their runs started at 08:51 and 10:44 UTC, within the same minute.
- Fig. 1 shows position 3920 (counting from 0) of `two_games/positions/c4_T.set`; the judge is `two_games/networks/c4_z_7.net` with 100 visits.
- Some files are Python pickles. Load pickles only from sources that you trust.
- The driver scripts (`runner.py`, `t4.py` to `t12.py` and others) are kept as they were run and show the exact order of the runs. They take the folders of their intermediate files as arguments, and some need files that are not here: `runner.py` leaves out the positions of an earlier experiment and expects its folder.
- The commands and seeds that drew the first chess position sets (`crit`, `gen`, `gold`, `dev3`, `dev4`) were not kept; the sets themselves are here. The later sets were drawn by `chess/mkord.py`, `chess/mkord2.py` and `test5/new_positions/mkord3.py`.
