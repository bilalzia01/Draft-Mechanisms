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

Plots and CSV tables are saved in `build/figures`. Plots use PDF, PNG, and SVG.
The full run uses 300,000 seasons and 10,000 strength profiles for the bounds.
Rerun the same command to resume an interrupted run.
Use a new output directory after changing code, data, or run settings.

For a quick check after calibration (2,000 seasons, 32 bound profiles):

```sh
python simulate.py --quick --max-k 3 --calibration build/calibration.json --output build/quick
python plot.py --results build/quick --output build/quick-figures
```

Select an experiment with `--only nba`, `--only mlb`, `--only nhl`,
`--only intro`, or `--only length`. For faster MMU calculations, compile the
optional C module before running `simulate.py`:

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

Single-pick accuracy is the probability of selecting the weakest team.
Full-draft accuracy is a weighted sum of expected pick values. Pick 1 has value 1.
The weights sum to 1 and are proportional to `exp(-(r-1)/5)`, where `r` is
strength rank, starting with the weakest team. Lottery comparisons use the
paper's simplified rank models.

Add `--bands` to the plotting command to show confidence intervals. These measure
simulation error only. Calibration and pick values are held fixed.

## Files

| File | Purpose |
|---|---|
| [README.md](README.md) | Setup and run instructions. |
| [calibrate.py](calibrate.py) | Fits team-strength distributions and home advantage for each league. |
| [simulate.py](simulate.py) | Runs the experiments and saves numerical results. |
| [plot.py](plot.py) | Creates the eight figures and CSV tables from saved results. |
| [mechanisms.py](mechanisms.py) | Calculates MMU allocations and handles tied records. |
| [bounds.py](bounds.py) | Calculates ordinal and full-information upper bounds. |
| [lotteries.py](lotteries.py) | Calculates league lottery allocations and tanking-proofness cutoffs. |
| [pava_batch.c](pava_batch.c) | Optional C version of the MMU calculation. |
| [data/games.csv](data/games.csv) | NBA game outcomes for calibration. |
| [data/mlb-games.csv](data/mlb-games.csv) | MLB game outcomes for calibration. |
| [data/nhl-games.csv](data/nhl-games.csv) | NHL game outcomes for calibration. |
| [data/pick-values.csv](data/pick-values.csv) | Normalized draft-pick values for each league. |
| [data/source.txt](data/source.txt) | Data sources, selection rules, checksums, and the NBA data license. |
| [.gitignore](.gitignore) | Excludes local outputs, environments, caches, and configuration from Git. |
| [.gitattributes](.gitattributes) | Sets text line endings and preserves the NBA CSV bytes. |

The commands under Run use `calibrate.py`, `simulate.py`, and `plot.py`.
The other Python modules are imported automatically. If compiled, the C module
loads automatically. The CSV files are read directly from `data/`.
