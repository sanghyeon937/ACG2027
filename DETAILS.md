# Scripts, file formats and running everything

## File formats

**Networks of the two games** (`two_games/networks/*.net`, 128 files). `c4` is Connect Four, `ot` is Othello. A `w` marks Experiment 2 (two hidden layers of 256 units); without it, Experiment 1 (128 units). `p` is PPO, `z` the AlphaZero-style method, the last number is the agent. In `exp3/`, `H` is long and `L` short training (128 units). Each file is a sequence of float32 arrays: `a[input][H]`, `ab[H]`, `b[H][H]`, `bb[H]`, `c[moves+1][H]`, `cb[moves+1]`. The input has one value per cell for the side to move, then one per cell for the opponent (84 values in Connect Four, 72 in Othello). The output holds the move scores before the softmax and, last, the value of the position before tanh. The fast programs for 128 units read `b` transposed (`.tnet`); `reproduce/table1.py` shows the conversion.

**Positions of the two games** (`two_games/positions/*.set`). `_T`: 12,000 random positions, used in all experiments. `_E`: 3,000 late positions for the correction. `_O`: positions from the agents' own games (`c4`, `ot`: Experiment 1; `c4w`, `otw`: Experiment 2). One position takes 72 bytes: stones of the side to move and of the opponent (uint64 each), number of stones, number of right moves, number of legal moves, best result (int32 each), and the exact result of every move (40 int8: 1 win, 0 draw, -1 loss, -9 or less if not legal). `rset()` in `two_games/acg.py` reads them.

**Chess positions** (`chess/*.pkl`, `test5/new_positions/ord3.pkl`). A list of (piece signature, FEN, dictionary of the exact result of every move). `ord`: the original 2,000 test positions (seed 2027); `ord2`: another 2,000, used with Stockfish (seed 2028); `ord3`: the new 2,000 (seed 2029); `crit`, `gen`, `gold`: the first chess experiment; `dev3`, `dev4`: positions used to try out methods, kept so that new positions could avoid them.

**Chess searches** (`chess/main/<network>_<positions>_<kind>.pkl`). For every position the legal moves `mv`, the network's probabilities `P`, its value `v`, and `marks`: for each number of visits the visit counts and mean values of all moves. `own`: search with the network's own probabilities, 100 visits; `force`: every move searched on its own with 25 visits; `0.45`, `0.90`: probabilities rescaled to that mean top probability.

**Visit counts of the long searches** (`test7/visits_<judge>_<all|drawn>.npz`): position numbers, moves in order, visits and mean values.

**Scores of Experiment 3** (`followup3/exp3_scores.npz`): see the head of `reproduce/table2.py`.

**Scores in chess** (`results/chess_four_maia_scores.npz`): 13 networks (Maia 1100 to 1900, then the four Leela networks) × 2,000 positions, mean over the judges Maia 1100, 1300, 1500 and 1900; `first` is `ord`, `new` is `ord3`.

## Two games (`two_games/`, `exp3/`)

- `gxk.c`: exact solver, PPO and AlphaZero-style training, grading by search (128 units, Experiment 1). `gxw.c`: a faster version for 256 units (Experiment 2). `gxf.c`: adds a separate search for every move (`force`). `gxr.c`: other search constants.
- Compile: `gcc -O3 -march=native -ffast-math -DGAME=1 -DHID=128 -o c4_k gxk.c -lm` (`GAME=1` Connect Four, `2` Othello).
- `runner.py`: all steps of Experiments 1 and 2 in order, about 4 hours on 4 cores together with the chess runs. It leaves out positions of an earlier experiment, whose folder it expects.
- `acg.py`: functions for own search, other agents as judges, correction and intervals. No script here calls them for Experiments 1 and 2: `reproduce/table1.py` counts own search and the other agents as judges again (same-move rule), and `criteria/criteria.csv` gives the other results.
- `exp3/t4.py`: training and grading of the 72 agents, about 60 minutes on 4 cores. `gxt.c`: `gxf.c` with equal probabilities for all moves (`gxt256.c` for 256 units). `t4_an.py`: the analysis, written before the scores of the new agents were read. `czflat.py`: chess search without preference. `result.pkl`: scores of every agent.
- `test4/`: judges with rescaled probabilities (`gxc.c`, `t6.py`); chess search without preference, with the tolerance (`cz6.py`).
- `followup1/t5.py`, `t5f.py`: 700 visits with the network's own and with equal probabilities. `scores.pkl`: agent by judge. The agents are in the order AlphaZero-style long, short, PPO long, short (the other files start with PPO); ties are not shared.
- `test5/settings_and_measures/`: `gxs.c` with other search settings through the environment variables `FPU`, `CPUCT` and `WINCHK`. `WINCHK` checks the positions below the graded one only; `followup3/win_check.py` and `reproduce/table1.py` check the graded position too. `own12.py` (Experiments 1 and 2), `t7.py` (Experiment 3): runs. `settings_exp3.csv` holds the results of `t7.py` except those with `CPUCT=3`; the results of `own12.py` are not stored. `cfpu.py`: chess with another start value.
- `followup2/`: policy temperature 1.36 and 2 (`gxp.c`, variable `PTEMP`), positions whose moves all have the same result (`t9.py`), the same in chess (`cz9.py`).
- `followup3/`: `win_check.py` and `win_everynode.csv` (Connect Four with a check for moves that win at once), `best_judge.py` (one other agent, the most accurate agent, all other agents).
- `followup4/entropy.py`: 90 PPO agents, trained like the short-trained ones of Experiment 3 but with entropy coefficients from 0.005 to 0.2 (nine runs each, both games), and graded by their own search. `networks/<game>_p_e<coefficient>_<run>.net` has the format of `two_games/networks/`; `entropy.csv` gives the seed, accuracy, mean top probability and own-search score of every agent. `python followup4/entropy.py grade` grades the networks again, `run` trains them again first. `entropy_more.py` compares these agents with the short-trained AlphaZero-style agents of Experiment 3, prints their own-search scores with matched concentration (`matched.csv`, one row per agent, scores at 45, 60, 75 and 90%) and the direct games between the agents with the smallest and the largest coefficient (`games.csv`, one row per pair: games won, drawn and lost by the agent with the smallest); `matched` and `games` make the two tables again.
- `checks/deep.c`: `gxf.c` with a larger tree, for 1,000 and 10,000 visits. `checks/all.c`: draws positions without leaving any out. `checks/ablate.py`: tolerance and separate search apart; it is kept as it was run and uses names that are not defined here (`load_stage`, `f3`, `pr`, `Rn`), so it does not run on its own.
- `test6/plain.cpp`: a solver without pruning. It agreed with the first solver on all 3,873 moves of 600 test positions: the first 300 of `c4_T.set` with at least 22 discs and the first 300 of `ot_T.set` with at least 24.

## Chess (`chess/`, `stockfish/`)

- Python packages: `numpy`, `scipy`, `pandas`, `chess` (python-chess), `torch` (CPU is enough).
- `get_files.py`: downloads the Maia networks (CSSLab), the Leela networks (LeelaChessZero release) and the endgame tables (python-chess repository).
- `cz.py`: reads the networks and searches. `czrun.py`: searches for the same-move rule. `czforce.py`: a separate search for every move. `cana.py`, `cfinal.py`: analysis of the first chess experiment, from stored searches: `python chess/cfinal.py 2000` (the number of resamples).
- `pos.py`: draws positions. `mkord.py`, `mkord2.py`: the original and the second 2,000.
- `stockfish/sfrun.py`: best move and the value of every move; `drv.py` splits the work into four. Put the official Stockfish 19 binary at `stockfish/stockfish` to run it again. `sfan.py`: compares Stockfish with the endgame tables, from stored values: `python stockfish/sfan.py ord gen crit`.
- `stockfish/netdrv.py`, then `ordan.py`: all 13 networks grade the 2,000 positions. `valplay.py`, `chain.py`: networks that play the move with the best value one move ahead; `val2_*.pkl` holds their moves.
- `checks/play.py`, `play2.py`: 120 won positions played out against Stockfish; `play2.py` avoids repetitions.
- `checks/empty_history.py`: two judges whose inputs for the seven earlier positions are left empty instead of repeating the current one. `checks/out/empty_*.pkl` holds their searches, which were run with onnxruntime instead of PyTorch.
- `test5/new_positions/`: the remedies on 2,000 new positions: `mkord3.py` draws them, `t8.py` and `one.py` run the judges, `an8.py` applies the criteria, `result8.pkl` is the result.
- `test6/`: own search on the new positions: `t10.py`, `an10.py`, `result10.pkl`, `own_new_positions.npz`. `split10.py` counted the gradings again for drawn and won positions and wrote `results/chess_drawn_won.csv`, except the rows of the same-move rule with 500 to 10,000 visits and those for the mean loss of Stockfish; `test7/judge.py` and `followup3/sf_mean_loss.py` give their values.
- `test7/`: judges with 1,000 visits in all 2,000 positions (`long.py`, `t12.py`) and with 10,000 in the 600 drawn ones (`fast.py`). The second run uses `czfast.py`, the same search with only the walk through the tree and the backup in C (`czfast.c`; compile: `gcc -O2 -ffp-contract=off -shared -fPIC -o libczfast.so czfast.c -lm`). Its visit counts were identical to those of `cz.py` in all 600 positions with 100 and 1,000 visits and in the 16 positions compared with 10,000 (`check.py`). `an12.py`: the analysis, written before the run. `judge.py`: the same numbers counted again from the stored visits.
- `followup1/one_fpu.py`, `cz_fpu.py`: another start value for moves without a visit. `v500.py`: 100 and 500 visits. `chk.py`: order of the runs.
- `followup4/temperature.py`, `temperature_visits.npz`: four Maia judges in the 600 drawn positions with policy temperatures 1.359, 2 and 2.2, 100 visits; the stored searches were run with onnxruntime instead of PyTorch. The chess part of `followup2/t9.py` (`cz9.py`) covers 1.359 and 2 in all 2,000 positions; its output is not stored here.
- `followup3/sf_mean_loss.py`: mean loss in win probability from the stored Stockfish values.
