# Data formats

> Note: Section, Figure, and Table numbers below refer to the unpublished English draft. For the KITPA 2027 Korean paper, see the root [`README.md`](../README.md).

`code/two_games.py` and `code/chess_data.py` read these files.

## networks/

218 agents for Connect Four and Othello, named `game_method_(training or entropy coefficient)_number.net`; `ppo` is PPO, `az` AlphaZero-style.

| Folder | Agents | Units |
|---|---|---|
| `exp1/` | Experiment 1: 8 per game and method | 128 |
| `exp2/` | Experiment 2, larger networks and more training: 6 per game and method | 256 |
| `exp3/` | Experiment 3, `long` and `short` training: 9 per game, method and training | 128 |
| `entropy/` | PPO with entropy coefficients from 0.005 to 0.2: 9 per game and coefficient | 128 |

A file holds the weights of a fully connected network with two hidden layers as 32-bit floats, in the order of the struct `Network` in `code/two_games.c`.

## positions/

`*_random.set`: 12,000 positions per game from random play, used in every experiment. `*_exp1_games.set`, `*_exp2_games.set`: positions from the agents' games against themselves, 500 per agent (a few repeated ones are left out); the moves are sampled from the agent's policy, after up to 20 random ones (16 in Othello). Positions whose moves all have the same result are left out.

72 bytes per position: stones of the side to move and of the opponent (two 64-bit integers), number of stones, of right moves and of legal moves, best result (four 32-bit integers), and the exact result of every move (forty 8-bit integers: 1 win, 0 draw, −1 loss, −9 or less: not legal).

## chess/

Endgames with four pieces, kings included. The letter in a file name is the set of positions:

| Set | Positions |
|---|---|
| A | 2,000 for the main tests |
| B | 2,000 new ones, drawn after the tests on set A |
| C | 2,000 more for the tests with Stockfish |
| D | 1,500 earlier ones in which at most a third of the moves are right |

| File | Contents | Made by `code/chess_…` |
|---|---|---|
| `positions_*.csv` | pieces, FEN, exact result of every move (`move=result`: 1 win, 0 draw, −1 loss) | `positions.py A` |
| `moves_*.csv` | moves of the 13 networks, without search | `search.py moves A` |
| `top_probability_A.csv` | mean probability of these moves | the same command |
| `moves_C_value.csv` | their moves with the best value one move ahead | `search.py moves C --by-value` |
| `visits100_*.npz` | visits of every move; sets A and B: all 13 networks, D: the nine Maia networks | `search.py visits A` |
| `visits500_A.npz`, `visits1000_A.npz` | longer searches of the four Maia judges | `search.py visits A --visits 500` |
| `visits10000_A.npz` | the same in the drawn positions, 0 elsewhere | `… --visits 10000 --drawn` |
| `visits100_A_equal.npz` | nine Maia judges with equal probabilities for all moves | `… --equal` |
| `visits500_A_equal.npz`, `values500_A_equal.npz` | the same for the four, with the mean values | `… --visits 500 --equal` |
| `visits100_A_temperature1.359.npz` | policy temperature of Leela Chess Zero, drawn positions | `… --temperature 1.359 --drawn` |
| `moves_A_empty.csv`, `visits100_A_empty.npz` | Maia 1100 and 1900 with empty inputs for earlier positions | `… --empty` |
| `separate25_*.npz` | value of every move after a separate search, four Maia judges; set A: also the four Leela networks | `search.py separate A --visits 25` |
| `separate25_B_played.npz` | set B, the four Leela judges: only the moves that the 13 networks play, NaN elsewhere | `… separate B --visits 25 --played` |
| `stockfish_*.csv` | Stockfish 19: best move at depth 20, value of every move (centipawns; `#`: moves to mate) | `stockfish.py values A` |
| `games.csv` | games from 120 won positions of set C against Stockfish; the networks play their most probable move (`policy`) or the one with the best value (`value`) | `stockfish.py games` |
| `games_won.csv` | the `policy` games played again: how many moves of the network started from a won position and kept it won, the first move that did not, and whether the last position was still won (1) | `replay.py` |

The four Maia judges are 1100, 1300, 1500 and 1900; `--judges` chooses them. An `.npz` file has one array per judge, with the positions and moves in the order of `positions_*.csv`. A game ends with `win` or `loss` of the network, `draw` (stalemate or too few pieces), `repeat` (a position three times), `fifty` (50-move rule) or `unfinished` (after 75 moves of the network).

`chess_positions.py` draws sets A, B and C. Set D comes from the first chess plan; its program is in the full record.

The files `moves_B`, `visits100_B`, `separate25_*` and `*_equal` were computed with the programs here and give the same scores as the original runs, from which all other files come. The separate searches of the four Leela judges have no original run; they were added on 29 December 2026 and computed twice, on an x86 and an ARM processor, with the same results. `separate25_B_played.npz` and `games_won.csv` were added on the same day, after all other results and without a criterion; the replay gave the result and length of every stored game. One exception: with equal probabilities, random differences of 0.1% break ties, so every run is another sample. After 500 visits, with the tolerance, the original run gave a gap of +1.5 [+0.8, +2.2] (criterion M3); the one stored here gives +1.0 [+0.3, +1.7].

## full_board/

Full-board chess (Sect. 6 of the paper), made by `code/chess_full_board.py` with the commands at the end of [plan 9](../criteria/plans_english/plan9_full_board_again.md). Agents: the 13 networks without search, and Stockfish 19 with 100, 1,000 and 10,000 nodes per move (`stockfish-100` and so on). Games are written as moves from the starting position of chess (`e2e4 e7e5 …`).

| File | Contents |
|---|---|
| `tournament.json` | round robin of the networks: 50 openings (moves) and 7,800 games as `[white, black, opening, result for White (1, 0, -1), plies]`; `adjudicated`: games that had not ended after 200 plies |
| `tournament_stockfish.json` | the 4,200 games with Stockfish, from the same openings |
| `tournament*_moves.txt.gz` | the moves of these games, one line per game |
| `positions.json` | 1,950 positions: the network whose game they come from, the ply, the moves of the game up to there |
| `moves.json` | the move of every agent in every position |
| `grade_JUDGE.npz` | `visits`: visits of every legal move in one search with 100 visits; `values`: value (from -1 to 1) of the moves that an agent plays, after separate searches with 25 visits, NaN elsewhere. Moves in the order of `legal_moves` in python-chess, positions one after the other |
| `visits400_JUDGE.npz` | visits of every move with 400 visits |
| `values1_…`, `values5_…`, `values100_JUDGE.npz` | the values after 1, 5 and 100 visits per move (`chess_full_board_checks.py search`) |
| `lc0_JUDGE.json` | the same networks as judges with the search of Leela Chess Zero 0.32.1 itself (default settings, one position at a time): for every position the best move after 100 nodes and the value (from -1 to 1) of every move that an agent plays, after separate searches with 25 nodes (`chess_full_board_checks.py lc0`) |
| `stockfish.json` | for every position Stockfish's best move and its win probability after every move that an agent plays, 200,000 nodes each |
| `match_*.json` | points of the judge in 100 games against a network without search: first the 50 openings as White, then as Black |
| `agents.csv` | strength and grades of the 16 agents, the values of Fig. 2 (mean loss with a minus sign) |
| `table2.csv` | Table 2 of the paper without its last two columns: for each kind of judges, rule and group of agents the pairs in the right order, as a number and in %, with the 95% interval; the last eight rows are the judges with the search of Leela Chess Zero (`chess_full_board_checks.py table`) |

`full_board_first_run/` holds the first run of this experiment, by [plan 8](../criteria/plans_english/plan8_full_board.md). The paper does not use it, because the networks got wrong inputs: nothing told them whether castling was possible, castling was read from the output of another move, and the current position stood in for the earlier ones. So the networks hardly ever castled. The formats are the same, except that openings and positions are given as FEN and the moves of the games start after the opening. `programs/` holds the two programs with which it was made, `report.txt` what they printed at the end. `full_board_pilot/` holds the pilot that plan 8 mentions, with the same fault and in the same formats: 3,120 games, 650 positions, Stockfish 18 as the judge with 100,000 nodes for the best move and 50,000 for each value. `chess_full_board.py report --folder NAME` still reads both.

## old_programs/

Five older chess programs without a network join the round robin of `full_board/` and its positions, by [plan 10](../criteria/plans_english/plan10_old_programs.md); made by `code/chess_old_programs.py`.

| File | Contents |
|---|---|
| `games_NAME.json`, `games_NAME_moves.txt.gz` | games of an older program against the 16 agents and the older programs that come after it in the list, from the 50 openings of `full_board/tournament.json`, in the same format |
| `moves.json` | the moves of the five programs in the 1,950 positions |
| `values_JUDGE.npz` | network judges: value (from -1 to 1) of the moves that only the older programs play, after separate searches with 25 visits; `positions`: the numbers of the positions that have such moves, `values`: one number per legal move in these, NaN for all other moves |
| `stockfish.json` | the same by Stockfish 19: `{move: expected score from 0 to 1}` for every position, 200,000 nodes each |
| `judge_fruit.json`, `judge_crafty.json` | these programs as judges: for every position the best move and the expected score of it and of every move that an agent plays |
| `first_reading/` | the program of plan 10 as it ran first, with Crafty's values read from the wrong side where White moves, and its report ([why](../criteria/README.md)) |

## searching_networks/

Networks that search before they move, as agents (Sect. 6 of the paper), by [plan 11](../criteria/plans_english/plan11_searching_networks.md); made by `code/chess_searching_networks.py`. Twelve networks (all but 752187) play the most visited move of their search with 100 visits. For the endgames, the searches in `chess/visits100_A.npz` and `visits100_B.npz` are enough.

| File | Contents |
|---|---|
| `tournament.json`, `tournament_moves.txt.gz` | their round robin: the first 20 openings of `full_board/tournament.json` and 2,640 games, in the same format |
| `moves.json` | the moves of the twelve in the 1,950 positions of `full_board/` |
| `values25_JUDGE.npz` | network judges: value (from -1 to 1) of the moves that no agent of `full_board/` plays, after separate searches with 25 visits; `positions` and `values` as in `old_programs/` |
| `stockfish.json` | the same by Stockfish 19: `{move: expected score from 0 to 1}` for every position, 200,000 nodes each |
| `values400_JUDGE.npz` | the four Maia judges: value of every move that the twelve networks play, after separate searches with 400 visits; `positions` and `values` as above |
| `endgamesA400_JUDGE.npz`, `endgamesB400_JUDGE.npz` | the same for the endgames: value of the moves that the 13 networks play after a search with 100 visits, NaN elsewhere; positions and moves in the order of `chess/positions_A.csv` and `positions_B.csv` |
| `as_planned/` | the program as plan 11 names it, before a correction of its report ([why](../criteria/README.md)) |
## ../results/

| File | Contents |
|---|---|
| `own_search.csv` | Experiments 1 and 2: accuracy and scores of every agent in %, on positions from the agents' own games (`games`; in Connect Four with the win check unless the column says otherwise) and on random ones (`random`) |
| `entropy.csv` | accuracy, mean top probability and own-search score of the 90 PPO agents in % |
| `direct_games.csv` | games between every pair of agents: won, drawn and lost by the first |
| `remedies.npz` | Experiment 3: for every rule the scores of 36 agents (rows) from 36 judges (columns), own search on the diagonal |
| `chess.csv` | endgames, set A: gap and correctly ordered pairs by judge and rule |
