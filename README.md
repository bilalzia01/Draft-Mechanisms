# From Ranks to Records

Code and data for the eight simulation figures in *From Ranks to Records:
Optimal Tanking-Proof Draft Mechanisms*, by Muhammad Bilal Zia, Rupert Freeman,
and Anthony Palomba.

## Run

Requires Python 3.11 or newer. All input data is included.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.3.3 scipy==1.16.2 matplotlib==3.10.6
python calibrate.py --output build/calibration.json
python simulate.py --calibration build/calibration.json --output build/recomputed
python plot.py --results build/recomputed --output build/figures
```

Figures are saved as PDF, PNG, SVG, and CSV in `build/figures`.
The full run uses 300,000 seasons and 10,000 strength profiles for the bounds.
It can take substantial time. Saved stages let interrupted runs resume.
Use a fresh output directory after changing code, data, or run settings.

For a quick check after calibration (2,000 seasons, 32 bound profiles):

```sh
python simulate.py --quick --max-k 3 --calibration build/calibration.json --output build/quick
python plot.py --results build/quick --output build/quick-figures
```

Use `--only nba`, `mlb`, `nhl`, `intro`, or `length` to select an experiment.
Optional acceleration with an existing C compiler, before simulation:

```sh
mkdir -p build
cc -O3 -shared -fPIC pava_batch.c -o build/pava_batch.so
```

## Experiments

| Figures | Setting |
|---|---|
| NBA introduction | 30 teams; 82-game schedule approximation; single pick |
| NBA single pick and full draft | 30 teams; 3 games per pair (87 per team) |
| Accuracy versus games per pair | 30 teams; 1-20 games per pair; fixed kappa = 197304/4242386 |
| MLB single pick and full draft | 30 teams; 6 games per pair (174 per team) |
| NHL single pick and full draft | 32 teams; 3 games per pair (93 per team) |

Single-pick accuracy measures selection of the weakest team. Full-draft accuracy
uses normalized pick values and strength-rank weights proportional to
`exp(-(r-1)/5)`. Lottery comparisons use the paper's simplified rank models.
Bounds and accuracies are Monte Carlo estimates; optional `plot.py --bands`
shows simulation uncertainty conditional on the fitted inputs.

## Data

`data/` contains NBA, MLB, and NHL game outcomes and normalized pick values.
[Source notes](data/source.txt) give origins, selection rules, checksums, and the
NBA source license. Generated results are saved locally and excluded from Git.
An original-code license has not been assigned.
