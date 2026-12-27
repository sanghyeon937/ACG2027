# Who Judges the Player?

Code, trained networks, positions and criteria for the paper

> Sanghyeon An: **Who Judges the Player? Grading Moves by Search Agreement Can Reverse the Ranking of Game Agents.** Manuscript for Advances in Computer Games (ACG) 2027.

When the right move is unknown, game agents are often graded by whether a search picks the same move. The paper tests this same-move rule in Connect Four, 6×6 Othello and four-piece chess endgames, where exact answers exist. The rule can reverse a ranking. What worked in all three games was one judge for all agents that searches each played move separately, with the mean loss in value as the score.

## Check the numbers of the paper

These commands need only Python 3 with numpy (the first one also gcc). No GPU, no chess networks and no Stockfish are needed.

| In the paper | Command | Reads | Time on 2 cores |
|---|---|---|---|
| Table 1: own search, random positions and the agents' own games | `python reproduce/table1.py` | the 56 networks and the positions; runs every search again | about 11 min |
| Table 2: rules and judges in Experiment 3 | `python reproduce/table2.py` | `followup3/exp3_scores.npz` | 30 s |
| Table 3 and Fig. 3: chess, judges and number of right moves | `python reproduce/chess.py` | the stored searches in `chess/main/` | 10 s |
| Sect. 5.4: the same judges with up to 10,000 visits | `python test7/judge.py` | the stored visit counts in `test7/` | 5 s |
| Sect. 5.4: mean loss from Stockfish | `python followup3/sf_mean_loss.py` | the stored values in `stockfish/out/` | 5 s |
| Figs. 2 and 3 | `python figures/draw_figures.py results/chess_drawn_won.csv exp3/result.pkl <folder>` (needs matplotlib) | the tables | 5 s |
| The 50 criteria and their outcomes | [`criteria/criteria.csv`](criteria/criteria.csv) | | |

`results/chess_drawn_won.csv` holds every chess gap of the paper with its interval and the number of correctly ordered pairs, for all, drawn and won positions.

## Criteria written down before the results

[`criteria/`](criteria/) holds the ten plans and a table of the 50 criteria: 40 were met, 10 were not. The plans are the original Korean files; in four of them the sentences that say why the test was added were reworded after the results, and their conditions, criteria and numbers were not changed (see [`criteria/README.md`](criteria/README.md)). The table gives every criterion in English. Five plans record the SHA-256 prefixes of the code and positions that they refer to; `python criteria/check_fingerprints.py` compares them with the files here. The plans have no independent time stamp.

## Folders

| Folder | Contents |
|---|---|
| `reproduce/` | the scripts named above |
| `criteria/` | criteria, outcomes, original plans |
| `results/` | chess gaps of the paper; scores of 13 networks by four Maia judges, position by position |
| `two_games/` | Connect Four and Othello: exact solver, training, search, analysis; `networks/` (128 agents), `positions/` |
| `exp3/` | Experiment 3: training and grading of 72 agents, analysis written before the scores were read |
| `chess/` | reading the networks, search, positions; `main/` holds the searches of 13 networks |
| `stockfish/` | grading with Stockfish 19; `out/` holds its stored values |
| `checks/` | larger search trees, value tolerance against separate search, games from won chess positions against Stockfish (`out/`) |
| `test4/` | matched concentration in Experiment 3; chess search without preference and with the tolerance |
| `test5/` | the chess remedies on 2,000 new positions; other search settings |
| `test6/` | own search of the chess networks on the new positions; a second solver without pruning (`plain.cpp`) |
| `test7/` | chess judges with 1,000 and 10,000 visits |
| `followup1/`, `followup2/`, `followup3/` | post hoc checks: 700 visits, start value of unvisited moves, policy temperature, positions whose moves all have the same result, a check for immediate wins, the most accurate judge |
| `figures/` | Figs. 2 and 3 of the paper |

[`DETAILS.md`](DETAILS.md) describes every script and file format, and how to run everything from the start.

## Notes

- License: MIT, see [`LICENSE`](LICENSE). It covers the files in this repository.
- The chess networks are not included. `python chess/get_files.py` downloads them and the endgame tables from their official sources; their own licenses apply. Stockfish 19 is the official release `sf_19`.
- Some files are Python pickles. Load pickles only from sources that you trust.
- The driver scripts (`runner.py`, `t4.py` to `t12.py` and others) are kept as they were run. They take the folders of their intermediate files as arguments and show the exact order of the runs.
- The commands and seeds that drew the first chess position sets (`crit`, `gen`, `gold`, `dev3`, `dev4`) were not kept; the sets themselves are here. The later sets were drawn by `chess/mkord.py`, `chess/mkord2.py` and `test5/new_positions/mkord3.py`.
