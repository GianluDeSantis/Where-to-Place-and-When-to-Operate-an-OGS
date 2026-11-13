# Where to Place and When to Operate an Optical Ground Station: a Machine Learning Based Approach

Code accompanying the paper *Where to Place and When to Operate an Optical Ground Station:
a Machine Learning Based Approach*, G. De Santis et al. (preprint in preparation).

The repository contains two independent pipelines, both working on Fried-parameter
($r_0$) and ground-weather measurements from ISM DIMM stations:

1. **Site selection** – predicts the *distribution* of $r_0$ turbulence regimes at a site
   from ground-level weather, and tests its transfer to sites never seen in training
   (Abu Dhabi → Vigo, Vigo-OGS, Innsbruck).
2. **Night-level forecasting (orchestrator)** – at the Abu Dhabi station, conditioned on
   the first two hours of the night:
   - a quantile LSTM forecasts the rest-of-night $r_0$ trajectory (p10/p50/p90) with a
     calibrated 80 % uncertainty band, compared against persistence and climatology;
   - a Random Forest predicts whether the rest of the night will DEGRADE, stay STABLE or
     IMPROVE relative to the first two hours;
   - agreement between the two models is used as a confidence signal.

$r_0$ is binned into five classes with edges 3, 6, 12 and 24 cm in both pipelines.

## Repository layout

```
dataset_creator_site_selection.py   raw ISM data -> cleaned monthly CSVs (all sites) + QC/analysis figures
site_selection.py                   site-selection experiments (single-site and cross-site, 4 seeds)
dataset_creator_orchestrator.py     raw ISM data (Abu Dhabi) -> forecasting dataset cache
orchestrator.py                     forecasting experiments (LSTM + RF, 4-fold walk-forward)
run.py                              apply either pipeline to your own ISM data
outputs_site_selection/             metrics, figure cache and the pretrained cross-site models
outputs_orchestrator/               headline results of the paper run
requirements.txt
```

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

On macOS, XGBoost needs the OpenMP runtime (`brew install libomp`).

On macOS, XGBoost needs the OpenMP runtime: `brew install libomp`.

## Data

The raw station data are **not distributed** with this repository; they are available
from the authors on reasonable request. The scripts expect them in:

```
ISM/
├── Abu/        ISM_*.dat   (raw 32-column ISM files, UTC timestamps)
├── Vigo/       ISM_*.dat
├── Vigo_ogs/   *.csv       (monthly CSVs: datetime, night_r0, d_ext_temp, press, d_humid, wat_col_hei)
└── Ibk/        *.csv
```

## Run on your own ISM data

`run.py` takes a folder of ISM files from any station, pre-processes it and runs one of
the two tasks:

```bash
# r0-class distribution with the pretrained Abu Dhabi model (no training)
python run.py site --data path/to/MySite --tz Europe/Rome

# train + evaluate the night-level forecaster (LSTM + RF) on your station
python run.py forecast --data path/to/MySite --tz Europe/Rome
```

Options: `--format {dat,csv}` (default `dat`), `--out <folder>`; for `site` also
`--night-mask {auto,r0,lux,none}`.

- **Input.** `dat`: raw 32-column `ISM_*.dat` files (UTC timestamps). `csv`: `*.csv` files
  with a header containing `datetime` (ISO-8601 with UTC offset), `d_ext_temp`, `press`,
  `d_humid`, `wat_col_hei`, plus `night_r0` (optional for `site`, required for `forecast`)
  and optionally `lux`. `--tz` is the station's IANA timezone.
- **`site`** applies the four cross-site models (one per seed) trained on Abu Dhabi and
  averages them. The model was trained on night-time data, so by default only rows with
  a valid r0 (or, if r0 is absent, `lux < 10`) are used. It writes
  `predicted_distribution.{csv,png}`, per-timestamp class probabilities and
  `summary.json`. If r0 is available, the observed distribution and the overlap, TVD and
  Wasserstein-1 scores are reported as well.
- **`forecast`** builds the forecasting dataset and retrains the LSTM and Random Forest
  with the four-fold walk-forward protocol. The models are site-specific, so no pretrained
  weights are used. It needs r0, temperature and humidity, and at least 60 usable nights.

## Reproducing the paper

### Site selection

```bash
python dataset_creator_site_selection.py   # writes clean/<site>/clean_<site>_YYYY_MM.csv
python site_selection.py                   # writes outputs_site_selection/
```

### Forecasting

```bash
python dataset_creator_orchestrator.py     # writes cache_dataset/
python orchestrator.py                     # writes outputs_orchestrator/
```

`orchestrator.py` trains 4 LSTM seeds × 4 folds; a GPU is helpful but not required.

## Outputs

**`outputs_site_selection/`**
- `site_selection_metrics.csv` – per-experiment mean ± std over seeds (distribution overlap,
  TVD, Wasserstein-1, macro/weighted F1, accuracy, prior baseline).
- `site_selection_cache.json` – seed-averaged true/predicted distributions (all values
  behind the figures).
- `models/seed_<s>/cross_abu{.json,_xgb.json.gz}` – the pretrained cross-site models (trained
  on Abu Dhabi, one per seed): native XGBoost booster plus a manifest (feature order,
  classes, calibration temperature, imputer medians). Only these are distributed; the
  single-site models are site-specific and are rebuilt by `site_selection.py`.

**`outputs_orchestrator/`**
- `orch_summary.json` – headline results of the paper run (forecast skill per arm,
  band coverage, directional scores, agreement gate, night counts per fold).
- Running `orchestrator.py` additionally writes the per-lead / per-fold CSVs
  (`orch_forecast_vs_lead.csv`, `orch_directional.csv`, `orch_agreement.csv`, …; see the
  header of `orchestrator.py`), the figures, and `models/fold_<k>/` (LSTM weights per
  seed, normalisation, band factors, climatology table, Random Forest). These are not
  distributed.

### Using a pretrained site-selection model

```python
import pandas as pd
from site_selection import predict_with_bundle

df = pd.read_csv("my_site.csv")   # needs d_ext_temp, press, d_humid, wat_col_hei, sin_time, cos_time
proba = predict_with_bundle("outputs_site_selection/models/seed_42/cross_abu", df)
predicted_distribution = proba.mean(axis=0)   # share of time in each r0 class
```

## Citation

If you use this code, please cite the accompanying paper (reference will be added once the
preprint is available).

## License

Released under the MIT License – see [LICENSE](LICENSE).
