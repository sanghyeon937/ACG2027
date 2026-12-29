# Who Judges the Player?

Code, trained networks, positions and results for the paper

> Sanghyeon An: **Who Judges the Player? Grading Moves by Search Agreement Can Reverse the Ranking of Game Agents.** Manuscript for Advances in Computer Games (ACG) 2027.

The paper refers to [release v1.0](https://github.com/sanghyeon937/ACG2027/releases/tag/v1.0).

When the right move is unknown, game agents are sometimes graded by whether a search picks the same move. The paper tests this rule in Connect Four, 6×6 Othello and four-piece chess endgames, where exact answers exist. The rule can reverse a ranking, because a search tends to confirm the moves of its own network and prefers some right moves to others. What works is one judge for all agents that searches each played move separately and compares the mean loss in value.

<img src="figures/fig1_position.png" width="640" alt="A Connect Four position with two winning moves, a and b. The judge gives both nearly the same value but visits a most, so b is marked wrong.">

Only *a* and *b* win. The judge gives both nearly the same value, but its network prefers *a*, so *b* is marked wrong.

## Print the numbers of the paper

```
git clone --depth 1 https://github.com/sanghyeon937/ACG2027
cd ACG2027
pip install numpy scipy matplotlib
python code/own_search.py
```

| In the paper | Command | With `--run` |
|---|---|---|
| Sect. 5.1, Fig. 2a: own search as the judge | `python code/own_search.py` | 30 min |
| Sect. 5.1, Fig. 2b: the entropy coefficient | `python code/entropy.py` | 2 min |
| Sects. 5.1 and 5.3: direct games | `python code/direct_games.py` | 1 min |
| Sect. 5.3, Table 3: judges and rules in Experiment 3 | `python code/remedies.py` | 25 min |
| Sects. 5.2 and 5.3, Tables 2 and 4, Fig. 3: chess | `python code/chess_results.py` | |
| Figs. 1 to 3, and how many agents play *b* (Sect. 1) | `python code/figures.py` | |

The same commands print the numbers of Sects. 4 and 6. They read stored scores and searches and take about a minute or less. With `--run`, a command grades all agents again from their networks and writes the scores in `results/` anew (times on two cores). `--run` and Fig. 1 need gcc; on Windows, use WSL. Python 3.11 or later, no GPU. `requirements.txt` holds the versions with which the numbers were checked.

## Folders

| Folder | Contents |
|---|---|
| `code/` | the scripts above and the programs that made the data |
| `data/` | 218 trained networks, the positions with the exact result of every move, the chess searches, Stockfish's values and games ([formats](data/README.md)) |
| `results/` | the scores of the agents |
| `figures/` | the figures of the paper |
| `criteria/` | the 50 criteria written down before the results, their outcomes, and the original plans in Korean with English translations ([overview](criteria/README.md)) |

## Make the data again

| Data | Program |
|---|---|
| Connect Four and Othello: rules, exact results, training, search | `code/two_games.c` |
| Training and positions, with all settings and seeds | `code/train.py` |
| Chess networks and endgame tables: download | `code/chess_download.py` |
| Chess positions | `code/chess_positions.py` |
| Moves and searches of the chess networks | `code/chess_search.py` |
| Stockfish: best moves, values, games | `code/chess_stockfish.py` |

Each program explains its use at the top of its file. The chess programs need the last three packages of `requirements.txt`. Training amplifies the smallest differences in rounding, so another processor or compiler gives slightly different networks for the same seed; use the stored networks to check the paper.

## Full record

The experiments were run with earlier programs. Those here are shorter and easier to read, and were checked to give the same searches, scores and games. The original programs, the first chess experiment and further checks that the paper no longer reports are in [an earlier state of this repository](https://github.com/sanghyeon937/ACG2027/tree/02f825c9d5f5fc663f8aca044c8b6d2eea6de996), which the full history (a clone without `--depth 1`) contains.

## Cite

[`CITATION.cff`](CITATION.cff) holds the reference; *Cite this repository* on GitHub shows it as BibTeX.

## License

[MIT](LICENSE) for everything in this repository. The chess networks ([Maia](https://github.com/CSSLab/maia-chess), [Leela Chess Zero](https://github.com/LeelaChessZero/lc0)), the endgame tables ([python-chess](https://github.com/niklasf/python-chess)) and [Stockfish 19](https://stockfishchess.org) are not included; their own licenses apply.
