# Data formats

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

## ../results/

| File | Contents |
|---|---|
| `own_search.csv` | Experiments 1 and 2: accuracy and scores of every agent in %, on positions from the agents' own games (`games`; in Connect Four with the win check unless the column says otherwise) and on random ones (`random`) |
| `entropy.csv` | accuracy, mean top probability and own-search score of the 90 PPO agents in % |
| `direct_games.csv` | games between every pair of agents: won, drawn and lost by the first |
| `remedies.npz` | Experiment 3: for every rule the scores of 36 agents (rows) from 36 judges (columns), own search on the diagonal |
| `chess.csv` | the values of Fig. 3 |
