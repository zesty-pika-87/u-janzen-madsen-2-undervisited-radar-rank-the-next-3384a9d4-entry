[![competition](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) [![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/zesty-pika-87/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4-entry/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) [![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/zesty-pika-87/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4-entry/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

# Undervisited Radar

A Python 3.13 program that reads a snapshot of Roblox game records from `/input/<id>.in` and writes a ranked shortlist of the games under 25,000 visits most likely to pass 100,000 visits within 30 days, to `/output/<id>.out`.

## How it works

- **Model:** ridge regression on the breakout indicator (0/1), fitted on all 12 public practice snapshots (2,325 eligible games, 68 breakouts), L2 lam=1.0. 38 features per game: growth slopes (log-linear and Theil–Sen), level (last day, 7-day median), favorites share, session length, age, spike measures, exponential 30-day volume projection, and new-launch interaction terms (growth × share of zero days), which let the model treat brand-new launches differently from steady growers.
- **Dead-week gate:** platform drift (second-half vs first-half total daily visits) below 1.08 means a week where nothing breaks out, so the program outputs an empty list.
- **List:** games with ridge score ≥ 0.12, top 10 by score. Short lists in quiet weeks avoid diluting the score.

## Dev score

84/100 on the 13 public examples (10 of 12 practice cases pass the 0.4 bar, all 3 dead weeks output an empty list, example ex1 picks g114 alone). Leave-one-case-out estimate: 72/96 practice points. Runtime: ~0.05 s per case, deterministic (two runs byte-identical).

Built for [make.fun](https://make.fun/?ref=1aaz13gb).
