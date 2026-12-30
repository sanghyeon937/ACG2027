# Who Judges the Player?

Code, trained networks, positions and results for the paper

> Sanghyeon An: **Who Judges the Player? Even a Perfect Judge Can Reverse the Ranking of Game Agents.** Manuscript for Advances in Computer Games (ACG) 2027.

The paper refers to [release v2.1](https://github.com/sanghyeon937/ACG2027/releases/tag/v2.1).

When the right move is unknown, game agents are often graded by how often they play the move that a strong search prefers. The paper shows that the judge needs no errors to be unfair: where several moves are right, it has a taste, and agents that share the taste get better grades. It tests this in four-piece chess endgames with exact answers, in full-board chess against a round robin of 12,000 games, and in Connect Four and 6×6 Othello, where agents are judged by their own search. What helps is one judge for all agents that searches each played move separately and compares the mean loss in value. On the full board this put 94 to 97% of the pairs of agents in the right order with Maia, Leela or Stockfish as judges, but only 85% with two older programs that have no network. When the graded networks search before they move, too, Maia judges no longer suffice: by mean loss they put 62% of the pairs in the right order (80% with a longer search of every move), Leela and Stockfish 95 and 94%.

<img src="figures/fig1_position.png" width="640" alt="A Connect Four position with two winning moves, a and b. The judge gives both nearly the same value but visits a most, so b is marked wrong.">

Only *a* and *b* win. The judge gives both nearly the same value, but its network prefers *a*, so *b* is marked wrong.

## Print the numbers of the paper

```
git clone --depth 1 https://github.com/sanghyeon937/ACG2027
cd ACG2027
pip install -r requirements.txt
python code/perfect_judges.py
```

| In the paper | Command | With `--run` |
|---|---|---|
| Sect. 5, Table 1: judges made perfect, mean loss; fastest wins as another yardstick (Sect. 8) | `python code/perfect_judges.py` | |
| Sect. 5: the other endgame numbers | `python code/chess_results.py` | |
| Sect. 6: full-board chess and its twelve criteria | `python code/chess_full_board.py report` | see below |
| Sect. 6, Table 2 without its last two columns, points between families, judges with the search of Leela Chess Zero itself; likeness; visits per move | `python code/chess_full_board_checks.py table` (`likeness`, `effort`, `smaller`) | |
| Sect. 6: older programs as a fourth family | `python code/chess_old_programs.py report` | see below |
| Sect. 6: networks that search, too, in the endgames and on the full board | `python code/chess_searching_networks.py report` | see below |
| Sect. 6, Table 2, last two columns; what judges deduct where only Leela is right | `python code/chess_searching_checks.py` | |
| Sect. 7, Fig. 3a: the entropy coefficient | `python code/entropy.py` | 2 min |
| Sect. 7, Fig. 3b: own search between two training methods | `python code/own_search.py` | 30 min |
| Sect. 7: direct games | `python code/direct_games.py` | 1 min |
| Sect. 7: one judge for all, Experiment 3 | `python code/remedies.py` | 25 min |
| Figs. 1 to 3, and how many agents play *b* (Sect. 1) | `python code/figures.py` | |

The commands read stored scores, searches and games and take about a minute or two each. With `--run`, a command grades all agents again from their networks and writes the scores in `results/` anew (times on two cores). `--run` and Fig. 1 need gcc; on Windows, use WSL. Python 3.12 or later, no GPU. `requirements.txt` holds the versions with which the numbers were checked. The scripts of Sect. 7 and `chess_results.py` need only its first three packages, those of Sect. 6 and `perfect_judges.py` also python-chess.

## Folders

| Folder | Contents |
|---|---|
| `code/` | the scripts above and the programs that made the data |
| `data/` | 218 trained networks, the positions with the exact result of every move, the chess searches, Stockfish's values, all games of the round robin ([formats](data/README.md)) |
| `results/` | the scores of the agents |
| `figures/` | the figures of the paper |
| `criteria/` | the 72 criteria written down before the results, their outcomes, and the original plans in Korean with English translations ([overview](criteria/README.md)) |

## Make the data again

| Data | Program |
|---|---|
| Connect Four and Othello: rules, exact results, training, search | `code/two_games.c` |
| Training and positions, with all settings and seeds | `code/train.py` |
| Chess networks and endgame tables: download | `code/chess_download.py` |
| Endgame positions | `code/chess_positions.py` |
| Moves and searches of the chess networks | `code/chess_search.py` |
| Stockfish in the endgames: best moves, values, games | `code/chess_stockfish.py`, `code/chess_replay.py` |
| Full board: round robin, positions, grades, matches (about four hours on one core) | `code/chess_full_board.py`, with the commands at the end of [plan 9](criteria/plans_english/plan9_full_board_again.md); searches of `code/chess_full_board_checks.py` |
| Full board: older programs as agents and judges (about two hours on one core) | `code/chess_old_programs.py`, with the commands at the end of [plan 10](criteria/plans_english/plan10_old_programs.md) |
| Full board: round robin of networks that search, their moves and grades (about 20 hours on one core) | `code/chess_searching_networks.py`, with the commands at the end of [plan 11](criteria/plans_english/plan11_searching_networks.md) |
| Do the networks get the inputs that Leela Chess Zero gives them? | `code/chess_inputs_check.py` (needs [Leela Chess Zero](https://lczero.org)) |

Each program explains its use at the top of its file. Training amplifies the smallest differences in rounding, so another processor or compiler gives slightly different networks for the same seed; use the stored networks to check the paper.

## Full record

The experiments with Connect Four, Othello and the endgames were run with earlier programs. Those here are shorter and easier to read, and were checked to give the same searches, scores and games. The original programs, the first chess experiment and further checks that the paper does not report are in [an earlier state of this repository](https://github.com/sanghyeon937/ACG2027/tree/02f825c9d5f5fc663f8aca044c8b6d2eea6de996), which the full history (a clone without `--depth 1`) contains.

## Cite

[`CITATION.cff`](CITATION.cff) holds the reference; *Cite this repository* on GitHub shows it as BibTeX.

## License

[MIT](LICENSE) for everything in this repository. The chess networks ([Maia](https://github.com/CSSLab/maia-chess), [Leela Chess Zero](https://github.com/LeelaChessZero/lc0)), the endgame tables ([python-chess](https://github.com/niklasf/python-chess)) and [Stockfish 19](https://stockfishchess.org) are not included; their own licenses apply.
