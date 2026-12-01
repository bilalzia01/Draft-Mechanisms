# From Ranks to Records: simulation reproduction

Data and code for the numerical results in *From Ranks to Records: Optimal
Tanking-Proof Draft Mechanisms*, by Muhammad Bilal Zia, Rupert Freeman and
Anthony Palomba. This package covers the full paper's introduction, Section 7,
and the MLB/NHL comparisons in Appendix E.

## Run

Use Python 3.11 or newer. The versions below were used for verification.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.3.3 scipy==1.16.2 matplotlib==3.10.6
python calibrate.py --output build/calibration.json
python simulate.py --calibration build/calibration.json --output build/recomputed
python plot.py --results build/recomputed --output build/figures
```

The full calculation uses 300,000 simulated seasons and 10,000 independent
strength profiles for the full-information bounds. The season-length experiment
uses 20 nested season lengths. These calculations can take substantial time.
Completed stages and bound chunks are saved so the same command can resume an
interrupted run. Use a new output directory after changing code, data, or run
settings. Generated files are excluded from the repository.

For a small check of the complete workflow:

```sh
python simulate.py --quick --max-k 3 --calibration build/calibration.json --output build/quick
python plot.py --results build/quick --output build/quick-figures
```

This uses 2,000 seasons and 32 bound profiles; it is not a reproduction of the
paper's numerical estimates. `--only nba`, `--only mlb`, `--only nhl`,
`--only intro`, and `--only length` run individual parts. `--draws` and
`--bound-draws` set sample sizes explicitly.

An optional C implementation accelerates the same MMU calculation. With an
existing C compiler, run this before starting Python:

```sh
mkdir -p build
cc -O3 -shared -fPIC pava_batch.c -o build/pava_batch.so
```

Without it, the code uses the equivalent NumPy implementation. No compiler is
needed for correctness. Plotting produces PDF, PNG, SVG, and numerical CSV files,
plus a combined PDF. Add `--bands` to display approximate pointwise simulation
intervals.

## Experiments

| Output figure | Setting |
|---|---|
| `mmu-nba-rules-population` | Introduction: single pick, 30 NBA-calibrated teams, 82-game schedule approximation |
| `nba-single-pick-kappa` | Single pick, 30 teams, 3 games per pair (87 per team) |
| `nba-full-draft-kappa` | Full 30-pick draft with Barzilai values, same balanced NBA model |
| `single-pick-accuracy-by-k` | Single pick, 30 teams, 1 to 20 games per pair, fixed kappa |
| `mlb-single-pick`, `mlb-full-draft` | 30 MLB-calibrated teams, 6 games per pair (174 per team) |
| `nhl-single-pick`, `nhl-full-draft` | 32 NHL-calibrated teams, 3 games per pair (93 per team) |

The introduction uses a different schedule from Section 7. Its values are not
expected to match the balanced NBA graphs. MMU's record-based optimality theorem
applies to the balanced model; it is not claimed for the 82-game approximation.

Single-pick accuracy is the probability of selecting the genuinely weakest team:
only pick 1 has value, and only the weakest team has evaluation weight. Full-draft
accuracy is the expected sum of each team's draft value times its strength-rank
weight. Pick values are normalized so pick 1 equals one. Evaluation weights are
proportional to `exp(-(r-1)/5)` and sum to one. They change how allocations are
evaluated, not how MMU allocates picks. The two settings have different objectives.

## Calibration and simulation

`calibrate.py` fits independent Gaussian team log strengths and a common home
advantage by a Laplace approximation to the marginal likelihood of the
Bradley-Terry game model. Team strengths vary across seasons. A game enters the
fit only when both teams have fewer than the stated number of earlier games.

| League | Seasons | Earlier-game cutoff | Selected games | Fitted spread | Home log odds |
|---|---|---:|---:|---:|---:|
| NBA | 2004-05 through 2024-25 | 25 | 7,674 | 0.703177285 | 0.393298669 |
| MLB | 2015-2025, excluding 2020 | 50 | 7,375 | 0.253917728 | 0.114101396 |
| NHL | 2014-15 through 2024-25, excluding 2019-20 and 2020-21 | 25 | 3,412 | 0.283410784 | 0.182460105 |

Early-season selection limits exposure to late-season incentives; it does not
establish that the observations are free of tanking. NHL outcomes count wins,
including overtime/shootout wins, rather than standings points.

`simulate.py` draws fresh team strengths for each season, then neutral-game
Bradley-Terry outcomes. The fitted home effect is used only in calibration.
Strengths are used to evaluate accuracy and are not supplied to MMU or the league
lotteries. The original random seeds and sampling order are retained. The
season-length experiment shares strength draws and nests seasons, reproducing
the balanced three-game NBA sample at k = 3.

The fixed season-length value is `kappa = 197304/4242386`, about 0.04651, using
historical estimates in Price et al. (2010), Table 4. That paper's prose reports
a different first-pick value, 4,432,599. The corresponding ratio and 0.05 are
also calculated as sensitivities. None is asserted to be a current estimate
of teams' preferences. MLB and NHL use 0.05 only as a common comparison point.

## Mechanisms, bounds, and lotteries

`mechanisms.py` computes extended MMU by isotonic pooling of total utilities
in increasing win order. Tied records receive equal expected draft values.
It reduces to the single-pick water-filling rule when later pick values are zero.

`bounds.py` calculates exact minimum feasible gaps for each observed ordering
and tie pattern. Applying MMU to these artificial levels gives the ordinal
upper bound. Certified unit gaps can be reused at larger season lengths of the
same parity; other gaps are recomputed. The full-information calculations use
the single-pick H/L donor inequalities and the full-draft assignment-budget
inequalities, respectively. Each strength-profile bound is integrated over
independent strength draws, then capped by estimated unconstrained accuracy.
These lines are upper bounds, not mechanisms claimed to attain them.

`lotteries.py` calculates expected allocations for fixed rank approximations:

- NBA 2019-2026: four weighted draws among the bottom 14, followed by inverse
  win rank.
- NBA 2027: a 16-team rank proxy with group sizes 3, 7, 4, and 2 and respective
  weights 2, 3, 2, and 1; the bottom three cannot fall below pick 12.
- MLB: six weighted draws without replacement among the bottom 18.
- NHL: two draws among the bottom 16, with a ten-position improvement limit
  and positions fixed by the first draw.

Tied teams receive the average expected value of their occupied ranks. Each team
retains one pick. These models omit actual playoff qualification, postseason
ordering, traded ownership, protections, eligibility histories, and additional
or forfeited picks. The 2027 NBA model is the version used in the paper.

Tanking-proofness cutoffs maximize the gain from losing over feasible one-game
reversals. The calculation saves a complete integer season attaining each
reported maximum. Cutoffs are independent of the strength distribution and
evaluation weights. Rounded paper values are:

| Lottery | Single pick | Full draft |
|---|---:|---:|
| NBA 2019-2026 | 0.1185 | 0.4064 |
| NBA 2027 | 0.0679 | 0.3780 |
| MLB | 0.1463 | 0.3704 |
| NHL | 0.2302 | 0.5077 |

These refer to the simplified model, not the complete real-world draft systems.
The calculations use floating-point probabilities, not exact rational certificates.

## Data and sources

`data/games.csv` retains the NBA source rows from
[Neil Paine's NBA Elo archive](https://github.com/Neil-Paine-1/NBA-elo/tree/37db89481b02cbdf5f7d0bc1e41271ebb11bd283).
The fit uses game outcomes, not Elo ratings, and excludes the two NBA Cup finals.
The upstream MIT license notice is preserved in `data/source.txt`.

`data/mlb-games.csv` contains normalized regular-season outcomes from the
[MLB Stats API](https://statsapi.mlb.com/api/v1/schedule?sportId=1&season=2025&gameTypes=R).
`data/nhl-games.csv` contains normalized outcomes from the
[SportsDataverse NHL archive](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/nhl_schedules).
Both retain game identifiers, dates, teams, outcomes and neutral-site indicators.
The full historical windows are included so the early-game selection is
recomputed. The source file records extraction rules, URLs and checksums.

`data/pick-values.csv` contains the normalized published values:
[Barzilai, Table 2](https://82games.com/barzilai1.htm) for NBA,
[Edwards (2019)](https://blogs.fangraphs.com/an-update-on-how-to-value-draft-picks/)
for MLB, and [Schuckers (2016)](https://www.statsportsconsulting.com/wp-content/uploads/DraftPickValueChart2016_Schuckers.pdf)
for NHL. They are historical valuation inputs, not newly estimated trade prices.

Lottery sources: [NBA 2019-2026](https://www.nba.com/news/nba-draft-lottery-explainer),
[NBA 2027 announcement](https://www.nba.com/news/nba-board-governors-approve-new-draft-lottery-system),
[MLB](https://www.mlb.com/news/2023-mlb-draft-order), and
[NHL procedure](https://media.d3.nhle.com/image/private/t_document/prd/qwt4iuswmtjv21svxxcs.pdf).
Historical utility calibration: [Price et al. (2010)](https://doi.org/10.1177/1527002510363103).

Results are Monte Carlo estimates conditional on the fitted distributions and
fixed valuations. Intervals describe simulation error, not calibration or
valuation uncertainty. Full-information intervals use a two-component normal
approximation. Small sampled ordering discrepancies are retained; values are
not clipped to force theoretical ordering. Curves connect computed points
without smoothing. Numerical results can vary slightly across library versions
and platforms.

No affiliation or endorsement is implied. Source notices do not license this
project's original code; an original-code license has not been assigned.
