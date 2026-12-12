# Frozen DDQN comparison

Completed games: 644; unique within opening family and ordered matchup: 644.
Each opening is color-swapped. Rates and Elo use unique games within each family.
The regularized Elo pool is shared by both model families; ratings are relative.
Benchmark return curves equally weight each nonempty family, benchmark and seat.

| Policy | Greedy immediate-win accuracy | Unique-block accuracy |
| --- | ---: | ---: |
| original_1000000 | 75% | 75% |
| original_333652 | 100% | 0% |
| original_500000 | 100% | 75% |
| original_750000 | 100% | 50% |
| enhanced_0 | 0% | 25% |
| enhanced_10000 | 100% | 0% |
| enhanced_100000 | 75% | 100% |
| enhanced_1000000 | 100% | 100% |
| enhanced_200000 | 100% | 100% |
| enhanced_333652 | 100% | 100% |
| enhanced_50000 | 75% | 75% |
| enhanced_500000 | 100% | 100% |
| enhanced_750000 | 100% | 75% |

## Original vs Enhanced at the shared 1,000,000-transition milestone

| Opening family | Games | Original W/D/L | Original mean return |
| --- | ---: | ---: | ---: |
| empty | 2 | 0/0/2 | -1.000 |
| concentrated | 6 | 2/0/4 | -0.333 |
| uniform | 6 | 1/0/5 | -0.667 |
