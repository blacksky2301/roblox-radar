# Undervisited Radar

[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/blacksky2301/roblox-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/blacksky2301/roblox-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for the [make.fun bounty](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4): rank games under 25,000 visits by their chance of passing 100,000 within 30 days.

`main.py` (Python 3.13, stdlib only, offline, deterministic) reads `/input/<id>.in` and writes `/output/<id>.out`. It scores each eligible game with an ensemble of logistic models fitted on the 12 public practice snapshots: log-linear growth slope centered on the platform drift (median slope of established games, which also identifies viral/quiet/nothing weeks), fitted daily level, favorites share and session length as staying power, residual scatter to reject one-day spikes, and mechanistic 30-day forecasts where growth persists for a staying-power-dependent duration. The shortlist length maximizes expected points under the published DCG score and bars, including returning an empty list for a week where nothing breaks out.

Local check: 12 of 13 dev examples pass (92/100 points).

## License

MIT — see [LICENSE](LICENSE).
