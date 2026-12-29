*English translation of [`../plans/plan6_chess_own_search.md`](../plans/plan6_chess_own_search.md), made on 29 December 2026. The Korean file is the original.*

# Added plan 6: testing own search in chess on new positions (written before the run, 2026-12-27)

- Written: 2026-12-27 17:51 (Korean time)
- File fingerprints (first 16 digits of SHA-256): analysis code an10.py 2bae329fb4f864be, run code t10.py d65e7766c7aefec5, search code cz.py c6c150a790267cfd, positions ord3.pkl e9bf7b9e3c770cab

## Why
The paper said that "in chess, own search kept the order and only exaggerated the difference". Later the first 2,000 positions were split into drawn positions (a draw with best play) and won positions, and two biases in opposite directions turned out to be mixed. In the drawn positions the true difference is +3.8 and the score −3.3, in the won positions +0.5 and +13.7. This was found after seeing the results. Moreover, in the very first 400 positions the difference in the drawn positions was not reversed (true +5.5, score +4.8). So it is tested on new positions.

## Conditions
- Positions: the 2,000 new positions made in added plan 5 (seed 2029). For these positions the grading of the other networks by four Maia networks and the true accuracies have already been seen. The scores of own search have not been seen for any network.
- Agents: 13 networks (9 Maia, 4 Leela). They play the most probable move.
- Grading: the network's own search with 100 visits (c = 1.5, value 0 for unvisited moves); right if the most visited move is the same. If several moves have the same number of visits, they share the credit. The searches of Maia 1100, 1300, 1500 and 1900 were already run as judges in added plan 5 and are used; the other 9 are run new.
- The difference is the mean of the 4 Leela networks minus the mean of the 9 Maia networks. The bias is the difference in scores minus the true difference. The interval is the 95% interval from drawing the positions again 2,000 times.

## Criteria
1. In drawn positions, own search sees Leela's lead as smaller than the true difference (interval of the bias below 0).
2. In positions with 9 or more right moves, the direction of the bias depends on the kind of position: toward Leela in won positions (interval above 0), toward Maia in drawn positions (interval below 0).

Both are expected to pass. The same code run on positions already seen passes both in the first 2,000 and neither in the 400 (121 drawn positions, only 28 of them with 9 or more right moves). Whatever the result, it goes into the paper. If 1 does not pass, the present text "kept the order" stays; if 2 does not pass, the words "biases in opposite directions are mixed" are not used. So far there are 46 criteria; with these two, 48.

## To be reported without a criterion
Whether the order is reversed in drawn positions, the number of correct pairs, and the values for positions with fewer than 9 right moves.
