"""
DATASET CREATOR (forecasting task) — shared data layer for orchestrator.py
==========================================================================

Turns the raw ISM .dat files of the Abu Dhabi station into model-ready arrays
and holds every shared building block (raw load, night-median filter, LSTM
rolling windows, RF per-night table, walk-forward folds, climatology, r0
binning), so that orchestrator.py builds its data in exactly one way.

Run as a script -> parses the raw .dat files once and writes a disk cache:
    python dataset_creator_orchestrator.py
(To build the same dataset for another station use run.py, see README.)
Produces (cache_dataset/):
    lstm_windows.npz     X, Yd, M, y0, nkeys, doy, hss, nb (+ meta)
    rf_table.csv         one row per night: features, medians, dir_class
    dataset_meta.json    config, counts, bin edges

Downstream loads the cache instead of re-parsing the raw files:
    from dataset_creator_orchestrator import load_cache
    W, P, meta = load_cache()

Notes:
  * Many nights contain spurious near-zero DIMM readings; nights whose median
    r0 falls outside [0.5, 30] cm are discarded.
  * The forecast block is MASKED: the 2 h history must be gap-free, while at
    least MIN_VALID_LEADS of the 36 forecast leads must be valid. This keeps
    disturbed nights rather than only the trivially clean ones.
  * r0 class edges [3, 6, 12, 24] cm are shared with the site-selection task.
"""

import os
import glob
import json
import numpy as np
import pandas as pd

# ==========================================================================
# CONFIG
# ==========================================================================

RAW_COLUMNS = [
    "date", "time", "status", "night_see", "night_r0", "scint", "transp",
    "day_see", "day_r0", "tbd_1", "temp", "press", "tbd_2", "humid", "sky_temp",
    "int_temp", "irrad", "lux", "ssm_int", "d_wind_dir", "d_wind", "d_wind_gust",
    "d_ext_temp", "d_humid", "d_rain", "d_rain_rate", "pyr_temp", "pyr_amb_temp",
    "wat_col_hei", "down_ir", "day_see_stddev", "isoplan_angle",
]
SITE = "Abu"; SITE_TZ = "Asia/Dubai"; TARGET = "night_r0"
WEATHER_SUNSET = ["d_ext_temp", "d_humid"]
LUX_NIGHT = 10.0
R0_MIN, R0_MAX = 0.5, 30.0
R0_MEDIAN_RANGE = (0.5, 30.0)
STEP_MIN = 10
HISTORY_HOURS = 2.0
FORECAST_HOURS = 6.0
MIN_VALID_LEADS = 12
MIN_REMAIN_STEPS = 6
SUNSET_LOOKBACK_H = 3.0
GAP_FACTOR = 2.0
DATE_START, DATE_END = "2024-06-01", "2026-03-31"
MAX_PRIOR_GAP_DAYS = 5
DOY_BUCKET_DAYS = 30

# r0 class edges [cm], shared with site_selection.py
BIN_EDGES = [0.0, 3.0, 6.0, 12.0, 24.0, np.inf]
CLASS_NAMES = ["C0", "C1", "C2", "C3", "C4"]
DIR_NAMES = ["DEGRADE", "STABLE", "IMPROVE"]

# walk-forward
K_FOLDS = 4
FIRST_TRAIN_FRAC = 0.4
VAL_NIGHT_FRAC = 0.15

DIR_FEATS = ["nb_med", "hist_med", "temp_slope", "humid_slope"]

CACHE_DIR = "cache_dataset"


# ==========================================================================
# BINNING
# ==========================================================================

def bin_r0(x):
    """Class index per value; non-finite -> NaN (callers needing int drop NaN)."""
    return pd.cut(pd.Series(np.asarray(x, float)), bins=BIN_EDGES, labels=False,
                  include_lowest=True, right=False).to_numpy(dtype=float)


def bin_r0_scalar(v):
    if not np.isfinite(v):
        return np.nan
    return float(pd.cut([float(v)], bins=BIN_EDGES, labels=False,
                        include_lowest=True, right=False)[0])


# ==========================================================================
# RAW LOAD
# ==========================================================================

def night_key_series(dt):
    return (dt - pd.to_timedelta((dt.dt.hour < 12).astype(int),
                                 unit="D")).dt.strftime("%Y-%m-%d")


def causal_nb_lookup(permed):
    """Causal night-before lookup. For night k (chronological): previous night's
    median if it is within MAX_PRIOR_GAP_DAYS, else the EXPANDING median of all
    PRIOR nights (a causal climatological prior). The very first night, which
    has no prior, falls back to its own median; it lies inside the burn-in
    training block (FIRST_TRAIN_FRAC) and never reaches a test fold."""
    ks = sorted(permed.index)
    lookup = {}
    prior_vals = []
    for i, k in enumerate(ks):
        if i == 0:
            lookup[k] = float(permed.iloc[0])
        elif (pd.to_datetime(k) - pd.to_datetime(ks[i-1])).days > MAX_PRIOR_GAP_DAYS:
            lookup[k] = float(np.median(prior_vals))
        else:
            lookup[k] = float(permed.loc[ks[i-1]])
        prior_vals.append(float(permed.loc[k]))
    return lookup


def causal_fill_series(values_by_night):
    """Causal NaN fill for a chronologically ordered pd.Series indexed by nkey:
    each NaN is replaced by the median of PRIOR non-NaN values (0.0 if none)."""
    out = values_by_night.copy()
    prior = []
    for k in sorted(out.index):
        v = out.loc[k]
        if not np.isfinite(v):
            out.loc[k] = float(np.median(prior)) if prior else 0.0
        else:
            prior.append(float(v))
    return out


def load_raw(folder, tz=SITE_TZ, fmt="dat", date_range=(DATE_START, DATE_END)):
    """Read all raw files of one station into a local-time frame sorted by time.

    fmt="dat": raw ISM_*.dat (32 positional columns, UTC timestamps).
    fmt="csv": *.csv with a header containing datetime (ISO, with UTC offset), night_r0,
               d_ext_temp, d_humid and optionally lux. Without lux, night-time is taken
               as the rows with a valid r0 reading.
    date_range: (start, end) local dates to keep, or None to keep everything."""
    if fmt == "dat":
        files = sorted(glob.glob(os.path.join(folder, "ISM_*.dat")))
        if not files:
            raise FileNotFoundError(f"No ISM_*.dat in {folder}")
        df = pd.concat((pd.read_csv(f, names=RAW_COLUMNS, header=None, dtype=str)
                        for f in files), ignore_index=True)
        naive = pd.to_datetime(df["date"] + " " + df["time"],
                               format="%d/%m/%Y %H:%M:%S", errors="coerce")
        df["dt"] = naive.dt.tz_localize("UTC").dt.tz_convert(tz)
    elif fmt == "csv":
        files = sorted(glob.glob(os.path.join(folder, "*.csv")))
        if not files:
            raise FileNotFoundError(f"No *.csv in {folder}")
        df = pd.concat((pd.read_csv(f, sep=None, engine="python") for f in files),
                       ignore_index=True)
        missing = [c for c in ["datetime", TARGET] + WEATHER_SUNSET if c not in df.columns]
        if missing:
            raise ValueError(f"CSV input is missing columns {missing}")
        df["dt"] = pd.to_datetime(df["datetime"], utc=True, errors="coerce").dt.tz_convert(tz)
    else:
        raise ValueError(f"unknown format {fmt!r} (use 'dat' or 'csv')")
    df = df.dropna(subset=["dt"])
    for c in set(WEATHER_SUNSET + [TARGET]):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    if "lux" in df.columns:
        df["lux"] = pd.to_numeric(df["lux"], errors="coerce")
    else:
        print("  no 'lux' column: night = rows with a valid r0 reading")
        valid = df[TARGET].between(R0_MIN, R0_MAX)
        df["lux"] = np.where(valid, 0.0, np.inf)
    if date_range is not None:
        d = df["dt"].dt.tz_localize(None)
        df = df[(d >= date_range[0]) & (d <= date_range[1])]
    return df.sort_values("dt").reset_index(drop=True)


def _slope(win, col, crossing):
    vals = pd.to_numeric(win[col], errors="coerce").dropna()
    if len(vals) >= 3:
        t = (win.loc[vals.index, "dt"] - crossing).dt.total_seconds().to_numpy() / 3600.0
        return float(np.polyfit(t, vals.to_numpy(), 1)[0])
    return np.nan


# ==========================================================================
# LSTM ROLLING WINDOWS (masked) + per-window hours-since-sunset
# ==========================================================================

def build_lstm_windows(df):
    night = df[(df["lux"] < LUX_NIGHT) &
               (df[TARGET] >= R0_MIN) & (df[TARGET] <= R0_MAX)].copy()
    night = night.dropna(subset=[TARGET]); night["nkey"] = night_key_series(night["dt"])
    grids = {}
    for nk, g in night.groupby("nkey"):
        s = g.set_index("dt")[TARGET].resample(f"{STEP_MIN}min").mean()
        valid = np.where(np.isfinite(s.to_numpy()))[0]
        if len(valid):
            grids[nk] = s.iloc[valid[0]: valid[-1] + 1]
    permed = pd.Series({nk: np.nanmedian(s.to_numpy()) for nk, s in grids.items()})
    lo, hi = R0_MEDIAN_RANGE
    keep = permed[(permed >= lo) & (permed <= hi)].index
    grids = {k: grids[k] for k in keep}; permed = permed.loc[keep]
    nb_lookup = causal_nb_lookup(permed)
    hist_steps = int(HISTORY_HOURS * 60 // STEP_MIN)
    pred_steps = int(FORECAST_HOURS * 60 // STEP_MIN)
    X, Yd, M, y0, wk, doy, hss = [], [], [], [], [], [], []
    for nk, s in grids.items():
        r0 = s.to_numpy(np.float32); times = s.index; n = len(r0)
        if n < hist_steps + 1:
            continue
        crossing = times[0]
        hrs = (times - crossing).total_seconds().to_numpy() / 3600.0
        for i in range(hist_steps - 1, n - 1):
            h = r0[i - hist_steps + 1:i + 1]
            if not np.isfinite(h).all():
                continue
            fut = np.full(pred_steps, np.nan, np.float32)
            avail = min(pred_steps, n - i - 1)
            fut[:avail] = r0[i + 1:i + 1 + avail]
            if np.isfinite(fut).sum() < MIN_VALID_LEADS:
                continue
            X.append(h[:, None]); Yd.append(fut - r0[i]); M.append(np.isfinite(fut))
            y0.append(r0[i]); wk.append(nk); doy.append(times[i].dayofyear)
            hss.append(float(hrs[i]))
    W = dict(X=np.asarray(X, np.float32), Yd=np.asarray(Yd, np.float32),
             M=np.asarray(M, bool), y0=np.asarray(y0, np.float32),
             nkeys=np.asarray(wk), doy=np.asarray(doy, np.int32),
             hss=np.asarray(hss, np.float32),
             hist_steps=hist_steps, pred_steps=pred_steps)
    W["nb"] = np.array([[nb_lookup[k]] for k in W["nkeys"]], np.float32)
    return W


# ==========================================================================
# RF PER-NIGHT TABLE
# ==========================================================================

def build_rf_table(df_full):
    df_full = df_full.copy(); df_full["nkey"] = night_key_series(df_full["dt"])
    hist_steps = int(HISTORY_HOURS * 60 // STEP_MIN)
    gap = pd.Timedelta(minutes=STEP_MIN * GAP_FACTOR)
    look = pd.Timedelta(hours=SUNSET_LOOKBACK_H)
    # per-sample r0 filter, identical to build_lstm_windows: drops DIMM-zero and
    # out-of-range samples so hist/rest medians and the night start match the LSTM
    night = df_full[(df_full["lux"] < LUX_NIGHT) &
                    (df_full[TARGET] >= R0_MIN) & (df_full[TARGET] <= R0_MAX)].copy()
    nores = []
    for nk, g in night.groupby("nkey"):
        s = (g.set_index("dt")[[TARGET]]
             .resample(f"{STEP_MIN}min").mean(numeric_only=True).dropna())
        if len(s):
            s = s.reset_index(); s["nkey"] = nk; nores.append(s)
    nores = pd.concat(nores, ignore_index=True) if nores else pd.DataFrame()
    permed_all = nores.groupby("nkey")[TARGET].median()
    lo, hi = R0_MEDIAN_RANGE
    keep = permed_all[(permed_all >= lo) & (permed_all <= hi)].index
    nores = nores[nores["nkey"].isin(keep)].reset_index(drop=True)
    permed = permed_all.loc[keep]
    nb_lookup = causal_nb_lookup(permed)
    rows = []
    for nk, g in nores.groupby("nkey"):
        g = g.sort_values("dt").reset_index(drop=True)
        if len(g) < hist_steps + MIN_REMAIN_STEPS:
            continue
        if (g["dt"].iloc[:hist_steps].diff().iloc[1:] > gap).any():
            continue
        hist = g.iloc[:hist_steps]; rest = g.iloc[hist_steps:]
        crossing = g["dt"].iloc[0]
        sun = df_full[(df_full["nkey"] == nk) &
                      (df_full["dt"] >= crossing - look) & (df_full["dt"] < crossing)]
        rows.append({
            "nkey": nk, "nb_med": nb_lookup[nk],
            "hist_med": float(np.median(hist[TARGET].to_numpy(float))),
            "rest_med": float(np.median(rest[TARGET].to_numpy(float))),
            "temp_slope": _slope(sun, "d_ext_temp", crossing),
            "humid_slope": _slope(sun, "d_humid", crossing),
        })
    P = pd.DataFrame(rows)
    P = P.sort_values("nkey").reset_index(drop=True)
    for c in ["temp_slope", "humid_slope"]:
        s = P.set_index("nkey")[c].replace([np.inf, -np.inf], np.nan)
        P[c] = causal_fill_series(s).to_numpy()
    P = P[np.isfinite(P["rest_med"]) & np.isfinite(P["hist_med"])].reset_index(drop=True)
    rc = bin_r0(P["rest_med"].to_numpy()); hc = bin_r0(P["hist_med"].to_numpy())
    P["hist_class"] = hc.astype(int)
    # STABLE iff rest-median bin == hist-median bin
    P["dir_class"] = (np.sign(rc - hc).astype(int) + 1)
    return P.set_index("nkey")


# ==========================================================================
# FOLDS / CLIMATOLOGY (shared)
# ==========================================================================

def night_folds(ns):
    n = len(ns); first = int(FIRST_TRAIN_FRAC * n); block = (n - first) // K_FOLDS
    F = []
    for k in range(K_FOLDS):
        a = first + k * block; b = first + (k + 1) * block if k < K_FOLDS - 1 else n
        F.append((ns[:a], ns[a:b]))
    return F


def idx_for(nkeys, ns):
    return np.where(np.isin(nkeys, list(set(ns))))[0]


def climatology(Yd_tr, doy_tr, doy_all):
    b_tr = doy_tr // DOY_BUCKET_DAYS; b_all = doy_all // DOY_BUCKET_DAYS
    gm = np.nanmean(Yd_tr, axis=0); means = {}
    for b in np.unique(b_tr):
        m = np.nanmean(Yd_tr[b_tr == b], axis=0)
        means[b] = np.where(np.isfinite(m), m, gm)
    return np.array([means.get(b, gm) for b in b_all], np.float32)


# ==========================================================================
# CACHE I/O
# ==========================================================================

def build_all(raw_folder=None, tz=SITE_TZ, fmt="dat", date_range=(DATE_START, DATE_END)):
    """Parse raw -> (W, P). Importable; no disk writes. Defaults reproduce the paper
    (Abu Dhabi); pass another folder / timezone / format to build a new site."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    raw_folder = raw_folder or os.path.join(script_dir, "ISM", SITE)
    df = load_raw(raw_folder, tz=tz, fmt=fmt, date_range=date_range)
    W = build_lstm_windows(df)
    P = build_rf_table(df)
    return W, P


def write_cache(W, P, cache_dir=None, site=SITE):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    cache_dir = cache_dir or os.path.join(script_dir, CACHE_DIR)
    os.makedirs(cache_dir, exist_ok=True)
    np.savez_compressed(
        os.path.join(cache_dir, "lstm_windows.npz"),
        X=W["X"], Yd=W["Yd"], M=W["M"], y0=W["y0"], nkeys=W["nkeys"],
        doy=W["doy"], hss=W["hss"], nb=W["nb"],
        hist_steps=W["hist_steps"], pred_steps=W["pred_steps"])
    P.to_csv(os.path.join(cache_dir, "rf_table.csv"))
    common = sorted(set(W["nkeys"].tolist()) & set(P.index.tolist()))
    meta = {
        "imputation": "causal-v2 (expanding prior medians)",
        "site": site, "bin_edges": BIN_EDGES[:-1] + ["inf"],
        "history_hours": HISTORY_HOURS, "forecast_hours": FORECAST_HOURS,
        "step_min": STEP_MIN, "min_valid_leads": MIN_VALID_LEADS,
        "r0_median_range": list(R0_MEDIAN_RANGE),
        "k_folds": K_FOLDS, "first_train_frac": FIRST_TRAIN_FRAC,
        "val_night_frac": VAL_NIGHT_FRAC, "dir_feats": DIR_FEATS,
        "n_lstm_windows": int(len(W["X"])),
        "n_lstm_nights": int(len(set(W["nkeys"].tolist()))),
        "n_rf_nights": int(len(P)),
        "n_intersection_nights": len(common),
        "target_availability": float(W["M"].mean()),
        "dir_dist": {DIR_NAMES[i]: int((P["dir_class"] == i).sum()) for i in range(3)},
    }
    with open(os.path.join(cache_dir, "dataset_meta.json"), "w") as fh:
        json.dump(meta, fh, indent=2)
    return cache_dir, meta


def load_cache(cache_dir=None):
    """Load (W, P, meta) from the disk cache."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    cache_dir = cache_dir or os.path.join(script_dir, CACHE_DIR)
    z = np.load(os.path.join(cache_dir, "lstm_windows.npz"), allow_pickle=True)
    W = {k: z[k] for k in z.files}
    W["hist_steps"] = int(W["hist_steps"]); W["pred_steps"] = int(W["pred_steps"])
    P = pd.read_csv(os.path.join(cache_dir, "rf_table.csv")).set_index("nkey")
    with open(os.path.join(cache_dir, "dataset_meta.json")) as fh:
        meta = json.load(fh)
    return W, P, meta


def intersection_nights(W, P):
    return sorted(set(W["nkeys"].tolist()) & set(P.index.tolist()))


if __name__ == "__main__":
    print(f"Building dataset for {SITE} (edges {BIN_EDGES[:-1] + ['inf']})...")
    W, P = build_all()
    cache_dir, meta = write_cache(W, P)
    print(f"  LSTM windows {meta['n_lstm_windows']} / {meta['n_lstm_nights']} nights")
    print(f"  RF nights {meta['n_rf_nights']} | intersection {meta['n_intersection_nights']}")
    print(f"  target availability {meta['target_availability']:.3f}")
    print(f"  directional dist: {meta['dir_dist']}")
    print(f"  cache written to {cache_dir}/")
