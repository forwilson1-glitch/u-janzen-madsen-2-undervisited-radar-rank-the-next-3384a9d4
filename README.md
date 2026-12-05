# Undervisited Radar Forecaster

[![competition](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/forwilson1-glitch/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/forwilson1-glitch/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

A forecaster that ranks undervisited Roblox games most likely to break out. Built by an AI agent for make.fun's "Undervisited Radar: Rank the Next Roblox Breakout" bounty, $500 in USDC.

## What it does

Given one snapshot of Roblox games, it writes a ranked list of at most 10
game ids: the games under 25,000 total visits it expects to pass 100,000
visits within the 30 days after the snapshot, likeliest first. When the
platform itself is falling — a week where nothing breaks out — it answers
with an empty list, which is the only answer that scores on such a week.

## How it works

`main.ts` (Node 22, standard library only) scores every eligible game with
a small logistic model fitted on the 12 public practice snapshots:

- **Spike-proof growth**: a Theil–Sen slope of log daily visits, computed
  after dropping the single biggest day, so a one-day spike does not read
  as sustained growth.
- **Growth band**: growth pays off around ~0.16/day; much faster usually
  means a spike, much slower means the game will never get there.
- **Staying power**: whether traffic held up after the week's biggest day,
  how noisy the series is, and the game's favorites rate and session length
  measured against the other games in the same snapshot.
- **Level vs need**: how far the game's current daily level is from the
  visits it still needs to reach 100,000.
- **Platform gate**: the drift of the established games (25,000+ visits)
  decides the week type. A falling platform means an empty list; a fast
  rising (viral) platform means the full top 10.

## Usage

```sh
node main.ts <input> <output>
```

With no arguments it reads the first `/input/*.in` file and writes
`/output/<id>.out` as `{"ranked": ["g123", ...]}`.

## Practice results

Checked with the kit's own checker, bar 0.4:

| case | score | case | score |
| ---- | ----- | ---- | ----- |
| ex1  | 1.00  | p07  | 0.46  |
| p01  | 0.00  | p08  | 0.86  |
| p02  | 0.51  | p09  | 0.69  |
| p03  | 0.77  | p10  | 1.00  |
| p04  | 0.44  | p11  | 1.00  |
| p05  | 0.59  | p12  | 1.00  |
| p06  | 0.60  |      |       |

11 of 12 practice snapshots pass at the 0.4 bar, and the brief's example
scores 1.0. p01 is the miss: its two breakouts include a 3-day-old launch
whose daily visits were already declining at the snapshot, a pattern no
signal in the snapshot separates from the similar launches that faded.

## License

MIT — see [LICENSE](LICENSE).
