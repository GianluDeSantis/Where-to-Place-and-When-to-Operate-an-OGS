"""
DATASET CREATOR (Classification task) — site-agnostic, multi-format
===================================================================

Pipeline, per site:
  1. Read raw inputs. TWO formats are supported transparently:
       * "dat" : raw ISM_*.dat (32 cols, dd/mm/YYYY, UTC)   -> Abu, Vigo, Vigo_ogs
       * "csv" : one cleaned CSV per month with header
                 [datetime, night_r0, d_ext_temp, press, d_humid, wat_col_hei]
                 timestamps ISO-8601 with a UTC offset (+00:00)   -> Ibk
  2. Parse timestamps, do ONE clean UTC -> local-timezone conversion.
  3. Coerce the modelling columns to numeric (r0 + 4 weather). No zero-filling.
  4. Keep COMPLETE CASES only: drop any row with a NaN in r0 or any weather feature.
  5. Apply an r0 plausibility window [R0_MIN, R0_MAX] cm to reject instrument garbage.
  6. Build local-time features (month, sin/cos day-of-year, sin/cos time-of-night).
  7. Write ONE cleaned CSV per real local year-month into OUTPUT_DIR/<site>/.
  8. QC: shared-axis r0 histogram grid (one panel per month) with class edges drawn,
         plus a per-month / per-class count table (printed and saved as CSV).
  9. Figures: correlation matrix + feature-importance, per site. Both use the feature
     set r0 vs {temp, press, humidity, water column}; temporal features are excluded.
     A RandomForest is fit with a NIGHT-GROUPED train/test split (leakage-free) and its
     held-out R^2 is ALWAYS cached. Which importance the bars show is set by
     IMPORTANCE_SOURCE: "train" (default) = in-sample permutation importance (model
     reliance; stable, non-negative, visualization-oriented); "heldout" = permutation on
     the held-out nights (a generalization test, only meaningful where held-out R^2 > 0);
     "mdi" = impurity importance. The NUMERIC results behind both figures are cached as
     CSVs in OUTPUT_DIR/analysis_cache/ (corr_<site>.csv, featimp_<site>.csv) so the
     plots can be re-rendered without re-running this pipeline.

Run:  python dataset_creator_site_selection.py
Reads ISM/<Site>/ (raw .dat or monthly .csv), writes clean/<site>/clean_<site>_YYYY_MM.csv.

NOTE: This builder targets the site-selection (classification) task only. The forecasting
task uses dataset_creator_orchestrator.py (no complete-case row dropping, contiguous-time
handling).
"""

import os
import glob
import math

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # non-interactive: save figures to disk, never open windows
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GroupShuffleSplit

# ==========================================================================
# 1. CONFIGURATION
# ==========================================================================

RAW_COLUMNS = [
    "date", "time", "status", "night_see", "night_r0", "scint", "transp",
    "day_see", "day_r0", "tbd_1", "temp", "press", "tbd_2", "humid", "sky_temp",
    "int_temp", "irrad", "lux", "ssm_int", "d_wind_dir", "d_wind", "d_wind_gust",
    "d_ext_temp", "d_humid", "d_rain", "d_rain_rate", "pyr_temp", "pyr_amb_temp",
    "wat_col_hei", "down_ir", "day_see_stddev", "isoplan_angle",
]

# Target + the four weather features used by the model.
TARGET = "night_r0"
WEATHER_FEATURES = ["d_ext_temp", "press", "d_humid", "wat_col_hei"]
MODEL_COLUMNS = [TARGET] + WEATHER_FEATURES          # complete-case enforced on these
KEEP_COLUMNS = ["datetime"] + MODEL_COLUMNS

# Temporal features added after the local-time conversion. year and raw day are
# dropped; month + smooth day-of-year + smooth time-of-night are kept.
TIME_FEATURES = ["month", "sin_doy", "cos_doy", "sin_time", "cos_time"]
# --- feature set for the correlation matrix + permutation importance ---
# Paper scope: r0 and the four meteorological drivers. Temporal features are
# intentionally excluded from these two analyses.
ANALYSIS_FEATURES = ["d_ext_temp", "press", "d_humid", "wat_col_hei"]  # temp, press, hum, wch

# r0 plausibility window [cm] — rejects instrument garbage only.
R0_MIN, R0_MAX = 0.5, 30.0

# Monthly CSV / QC panels below this row count are skipped (sliver months).
MIN_MONTH_ROWS = 200

# 5-class r0 edges [cm] (open-ended top) — identical to site_selection.py and
# dataset_creator_orchestrator.py.
CANON_EDGES = [0.0, 3.0, 6.0, 12.0, 24.0, np.inf]
# Finite interior class boundaries (= CANON_EDGES[1:-1]); drawn on the QC histograms and
# used for the per-month / per-class count table.
CLASS_BOUNDARIES = CANON_EDGES[1:-1]

LABELS = {
    "night_r0": r"$r_0$", "d_ext_temp": "Temperature", "press": "Pressure",
    "d_humid": "Humidity", "wat_col_hei": "Precipitable water column",
    "month": "Month", "sin_doy": "sin(day-of-year)", "cos_doy": "cos(day-of-year)",
    "sin_time": "sin(time-of-night)", "cos_time": "cos(time-of-night)",
}

RANDOM_SEED = 42
IMPORTANCE_MAX_ROWS = 25000

# Permutation importance is a drop in held-out R^2; small negative values just mean the
# feature is no better than noise. For display the values are made non-negative:
#   "clip" (recommended) -> negatives set to 0 (keeps the real ranking, never inflates a
#                           noise feature); "abs" -> report |value|.
# The raw signed value is cached alongside either way (importance_mean_signed).
IMPORTANCE_NONNEG = "clip"

# --- which data the importance BARS are measured on (does NOT affect heldout_r2) ---
#   "train"   (default) -> permutation importance on the TRAINING rows: how strongly the
#                          fitted model leans on each feature. Stable and non-negative. A
#                          VISUALISATION choice — it does NOT claim the feature generalises;
#                          the cached held-out R^2 does.
#   "heldout"           -> permutation on the held-out nights. Generalization signal, but
#                          only meaningful where the held-out R^2 > 0; elsewhere the
#                          negative importances are clipped to empty bars.
#   "mdi"               -> RandomForest impurity importance. Guaranteed >= 0, sums to 1.
IMPORTANCE_SOURCE = "train"

# x-axis label per importance source.
IMPORTANCE_XLABEL = {
    "train":   "Permutation importance (in-sample)",
    "heldout": "Permutation importance (drop in $R^2$ on held-out nights)",
    "mdi":     "Impurity importance (MDI)",
}

# Subfolder of the output folder where the numeric analysis results (correlation
# matrices, permutation importances) are cached.
ANALYSIS_CACHE_DIRNAME = "analysis_cache"


# ==========================================================================
# 2. PER-FILE READERS  (one per input format) -> uniform cleaned frame
# ==========================================================================

def _finalize_rows(df, require_target=True):
    """Shared tail. Expects df to carry a tz-aware local 'datetime' + the model columns.
    require_target=True  (training): complete cases on r0 + weather, r0 plausibility window.
    require_target=False (inference on a new site): complete cases on weather only; r0 is
    optional (implausible values set to NaN) and 'lux' is kept if present (night mask)."""
    if TARGET not in df.columns:
        df[TARGET] = np.nan
    extra = ["lux"] if (not require_target and "lux" in df.columns) else []
    for col in MODEL_COLUMNS + extra:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df[KEEP_COLUMNS + extra]
    n_before = len(df)
    if require_target:
        df = df.dropna(subset=MODEL_COLUMNS)
        n_complete = len(df)
        df = df[(df[TARGET] >= R0_MIN) & (df[TARGET] <= R0_MAX)].copy()
    else:
        df = df.dropna(subset=WEATHER_FEATURES).copy()
        n_complete = len(df)
        df.loc[(df[TARGET] < R0_MIN) | (df[TARGET] > R0_MAX), TARGET] = np.nan
    return df, n_before, n_complete, len(df)


def _read_dat_file(file_path, timezone_str, require_target=True):
    """Raw ISM .dat: positional columns, dd/mm/YYYY date+time, logged in UTC."""
    df = pd.read_csv(file_path, names=RAW_COLUMNS, header=None, dtype=str)
    naive = pd.to_datetime(df["date"] + " " + df["time"],
                           format="%d/%m/%Y %H:%M:%S", errors="coerce")
    df["datetime"] = naive.dt.tz_localize("UTC").dt.tz_convert(timezone_str)
    df = df.dropna(subset=["datetime"])
    return _finalize_rows(df, require_target)


def _read_csv_file(file_path, timezone_str, require_target=True):
    """Cleaned per-month CSV: header with datetime + model columns, ISO timestamps that
    already carry a UTC offset. Delimiter is auto-sniffed (comma or tab)."""
    df = pd.read_csv(file_path, sep=None, engine="python")
    required = ["datetime"] + WEATHER_FEATURES + ([TARGET] if require_target else [])
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{os.path.basename(file_path)} missing columns {missing}")
    # utc=True parses the +00:00 offset to UTC; then convert to the site's local zone.
    df["datetime"] = pd.to_datetime(df["datetime"], utc=True, errors="coerce").dt.tz_convert(timezone_str)
    df = df.dropna(subset=["datetime"])
    return _finalize_rows(df, require_target)


_READERS = {"dat": (_read_dat_file, "ISM_*.dat"), "csv": (_read_csv_file, "*.csv")}


# ==========================================================================
# 3. PER-SITE PROCESSING  (format-agnostic downstream)
# ==========================================================================

def process_site(folder_path, site_name, timezone_str, fmt, output_root, require_target=True):
    """Read, clean, and aggregate all input files for one site (format `fmt`).
    Returns a tidy DataFrame (or None) with local-time features; writes one cleaned CSV
    per real local year-month into output_root/<site>/ (skipped if output_root is None).
    require_target=False is used for inference on a new site (see run.py)."""
    print(f"\n{'=' * 60}\nPROCESSING SITE: {site_name} ({timezone_str}, fmt={fmt})\n"
          f"Folder: {folder_path}\n{'=' * 60}")

    reader, pattern = _READERS[fmt]
    files = sorted(glob.glob(os.path.join(folder_path, pattern)))
    if not files:
        print(f"  No '{pattern}' files found in {folder_path}")
        return None

    frames = []
    for file_path in files:
        filename = os.path.basename(file_path)
        try:
            df, n_before, n_complete, n_valid = reader(file_path, timezone_str, require_target)
            if df.empty:
                print(f"  Skipped {filename} (no valid rows)")
                continue
            frames.append(df)
            print(f"  {filename:<26} | raw->{n_before:>6}  complete->{n_complete:>6}  "
                  f"r0-valid->{n_valid:>6}")
        except Exception as e:  # noqa: BLE001 - keep going across files
            print(f"  ERROR processing {filename}: {e}")

    if not frames:
        return None

    df_all = pd.concat(frames, ignore_index=True).sort_values("datetime").reset_index(drop=True)

    # --- local-time features (derived once, from the local timestamp) ---
    dt = df_all["datetime"]
    df_all["month"] = dt.dt.month
    doy_frac = (dt.dt.dayofyear - 1) / 365.25
    df_all["sin_doy"] = np.sin(2 * np.pi * doy_frac)
    df_all["cos_doy"] = np.cos(2 * np.pi * doy_frac)
    day_frac = (dt.dt.hour + dt.dt.minute / 60.0) / 24.0
    df_all["sin_time"] = np.sin(2 * np.pi * day_frac)
    df_all["cos_time"] = np.cos(2 * np.pi * day_frac)
    df_all["_year"] = dt.dt.year

    if output_root is None:
        return df_all

    # --- write ONE CSV per real local year-month ---
    feature_cols = [c for c in df_all.columns if not c.startswith("_")]
    site_out = os.path.join(output_root, site_name.lower())
    os.makedirs(site_out, exist_ok=True)
    for (yr, mo), g in df_all.groupby(["_year", "month"]):
        if len(g) < MIN_MONTH_ROWS:
            print(f"    skip  clean_{site_name.lower()}_{yr:04d}_{mo:02d}.csv "
                  f"(only {len(g)} rows < {MIN_MONTH_ROWS}; retained in aggregate)")
            continue
        fname = f"clean_{site_name.lower()}_{yr:04d}_{mo:02d}.csv"
        g[feature_cols].to_csv(os.path.join(site_out, fname), index=False)
        print(f"    wrote {fname:<30} | rows: {len(g)}")

    print(f"  Final {site_name} shape: {df_all.shape}")
    return df_all


# ==========================================================================
# 4. QC: shared-axis monthly histograms + count table
# ==========================================================================

def qc_histograms(df_all, site_name, output_root):
    groups = [(k, g) for k, g in df_all.groupby(["_year", "month"]) if len(g) >= MIN_MONTH_ROWS]
    n = len(groups); cols = 4; rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3.2 * rows), squeeze=False)
    fig.suptitle(rf"Night $r_0$ by month — {site_name} (shared axis, class edges)", fontsize=15)
    axes = axes.flatten()
    bins = np.linspace(R0_MIN, R0_MAX, 40)
    for ax, ((yr, mo), g) in zip(axes, groups):
        ax.hist(g[TARGET].values, bins=bins, color="skyblue", edgecolor="black")
        for edge in CLASS_BOUNDARIES:
            ax.axvline(edge, color="firebrick", lw=1, ls="--", alpha=0.7)
        ax.set_title(f"{yr}-{mo:02d}  (n={len(g)})")
        ax.set_xlim(R0_MIN, R0_MAX); ax.set_xlabel(r"$r_0$ [cm]"); ax.grid(True, alpha=0.3)
    for ax in axes[n:]:
        fig.delaxes(ax)
    plt.tight_layout(rect=[0, 0.02, 1, 0.96])
    out = os.path.join(output_root, f"qc_hist_{site_name.lower()}.png")
    plt.savefig(out, dpi=200, bbox_inches="tight"); plt.close()
    print(f"  saved {out}")


def class_count_table(df_all, site_name, output_root):
    edges = [R0_MIN] + list(CLASS_BOUNDARIES) + [R0_MAX]
    labels = [f"C{i}" for i in range(len(edges) - 1)]
    cls = pd.cut(df_all[TARGET], bins=edges, labels=labels, include_lowest=True, right=False)
    ym = df_all["_year"].astype(str) + "-" + df_all["month"].map(lambda m: f"{m:02d}")
    table = pd.crosstab(ym, cls)
    for lab in labels:
        if lab not in table.columns:
            table[lab] = 0
    table = table[labels]; table.loc["TOTAL"] = table.sum()
    print(f"\n  Per-month / per-class counts — {site_name}:")
    print(table.to_string())
    out = os.path.join(output_root, f"class_counts_{site_name.lower()}.csv")
    table.to_csv(out); print(f"  saved {out}")
    return table


# ==========================================================================
# 5. FIGURES: correlation matrix + permutation importance (per site)
# ==========================================================================

def _analysis_cache_dir(output_root):
    path = os.path.join(output_root, ANALYSIS_CACHE_DIRNAME)
    os.makedirs(path, exist_ok=True)
    return path


def correlation_matrix(df_all, site_name, output_root):
    cols = [TARGET] + ANALYSIS_FEATURES
    # compute on RAW column names; cache that, then relabel only for the plot
    corr_raw = df_all[cols].corr()
    cache = os.path.join(_analysis_cache_dir(output_root), f"corr_{site_name.lower()}.csv")
    corr_raw.to_csv(cache)
    print(f"  cached {cache}")

    corr = corr_raw.rename(columns=LABELS, index=LABELS)
    plt.figure(figsize=(9, 7))
    sns.heatmap(corr, annot=True, cmap="Blues", vmin=-1, vmax=1, fmt=".2f", linewidths=1)
    plt.title(f"Correlation Matrix — {site_name} ($r_0$ vs. weather)")
    plt.tight_layout()
    out = os.path.join(output_root, f"corr_{site_name.lower()}.png")
    plt.savefig(out, dpi=300, bbox_inches="tight"); plt.close()
    print(f"  saved {out}")


def feature_importance(df_all, site_name, output_root):
    df_fit = df_all
    if len(df_fit) > IMPORTANCE_MAX_ROWS:
        df_fit = df_fit.sample(IMPORTANCE_MAX_ROWS, random_state=RANDOM_SEED)
    X = df_fit[ANALYSIS_FEATURES]; y = df_fit[TARGET]
    # Night-grouped hold-out: all samples from one observing night fall on the same side
    # of the split, matching the leakage-free protocol used for the classification models.
    groups = _night_key(df_fit["datetime"]).values
    tr_idx, te_idx = next(GroupShuffleSplit(n_splits=1, test_size=0.20,
                                            random_state=RANDOM_SEED).split(X, y, groups))
    X_tr, X_te = X.iloc[tr_idx], X.iloc[te_idx]
    y_tr, y_te = y.iloc[tr_idx], y.iloc[te_idx]
    rf = RandomForestRegressor(n_estimators=150, max_depth=12, min_samples_leaf=20,
                               random_state=RANDOM_SEED, n_jobs=1)
    print(f"  computing feature importance for {site_name} ({len(df_fit)} rows, "
          f"night-grouped split, source={IMPORTANCE_SOURCE})... ", end="", flush=True)
    rf.fit(X_tr, y_tr)

    # Night-grouped held-out R^2 is ALWAYS computed and cached: it is the honest
    # generalization number, independent of how the importance BARS are generated below.
    heldout_r2 = float(rf.score(X_te, y_te))

    # --- importance values for the figure, selected by IMPORTANCE_SOURCE ---
    if IMPORTANCE_SOURCE == "mdi":
        imp_signed = pd.Series(rf.feature_importances_, index=ANALYSIS_FEATURES)
        imp_std = pd.Series(np.std([t.feature_importances_ for t in rf.estimators_], axis=0),
                            index=ANALYSIS_FEATURES)
    else:
        # permutation importance on the chosen split:
        #   "train"   -> in-sample reliance of the fitted model (stable, non-negative)
        #   "heldout" -> generalization test (can go negative -> clipped to 0)
        if IMPORTANCE_SOURCE == "train":
            X_imp, y_imp = X_tr, y_tr
        elif IMPORTANCE_SOURCE == "heldout":
            X_imp, y_imp = X_te, y_te
        else:
            raise ValueError(f"unknown IMPORTANCE_SOURCE={IMPORTANCE_SOURCE!r} "
                             f"(use 'train', 'heldout', or 'mdi')")
        result = permutation_importance(rf, X_imp, y_imp, n_repeats=5,
                                        random_state=RANDOM_SEED, n_jobs=1)
        imp_signed = pd.Series(result.importances_mean, index=ANALYSIS_FEATURES)
        imp_std = pd.Series(result.importances_std, index=ANALYSIS_FEATURES)

    # raw (signed) value, then the non-negative value used for display
    imp_disp = imp_signed.abs() if IMPORTANCE_NONNEG == "abs" else imp_signed.clip(lower=0.0)
    imp = imp_disp.sort_values()                        # plotting order, by displayed value
    err = imp_std.reindex(imp.index)

    cache_df = pd.DataFrame({
        "feature": imp.index,
        "importance_mean": imp.values,                              # non-negative; what the figures plot
        "importance_mean_signed": imp_signed.reindex(imp.index).values,  # raw signed value, for provenance
        "importance_std": err.values,
        "importance_nonneg": IMPORTANCE_NONNEG,                     # how importance_mean was made non-negative
        "importance_source": IMPORTANCE_SOURCE,                     # train | heldout | mdi
        "heldout_r2": heldout_r2,          # honest night-grouped generalization (always this metric)
        "n_rows_fit": len(df_fit),
    })
    cache = os.path.join(_analysis_cache_dir(output_root), f"featimp_{site_name.lower()}.csv")
    cache_df.to_csv(cache, index=False)
    print(f"cached {cache}")

    plt.figure(figsize=(10, 6)); ypos = np.arange(len(imp))
    plt.barh(ypos, imp.values, xerr=err.values, align="center",
             color="#4a7bc7", ecolor="gray", capsize=3)
    plt.yticks(ypos, [LABELS[f] for f in imp.index])
    plt.xlabel(IMPORTANCE_XLABEL.get(IMPORTANCE_SOURCE, "Feature importance"))
    plt.title(f"Feature Importance — {site_name}")
    plt.grid(axis="x", ls="--", alpha=0.5)
    for spine in plt.gca().spines.values():
        spine.set_visible(True); spine.set_linewidth(1.2)
    plt.tight_layout()
    out = os.path.join(output_root, f"featimp_{site_name.lower()}.png")
    plt.savefig(out, dpi=300, bbox_inches="tight"); plt.close()
    print(f"  saved {out}  (held-out R^2 = {heldout_r2:.3f})")


# ==========================================================================
# 6. OBSERVING-NIGHT HELPER
# ==========================================================================

def _night_key(dt_local):
    """Observing-night label (pre-noon timestamps belong to the previous night)."""
    return (dt_local - pd.to_timedelta((dt_local.dt.hour < 12).astype(int), unit="D")
            ).dt.strftime("%Y-%m-%d")


# ==========================================================================
# 7. EXECUTION
# ==========================================================================

def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    base_dir = os.path.join(script_dir, "ISM")
    output_root = os.path.join(script_dir, "clean")
    os.makedirs(output_root, exist_ok=True)

    # (folder on disk, site code, IANA timezone, input format)
    #   - Vigo_ogs: the relocated OGS station ~1.5 km from Vigo.
    #   - Ibk: Innsbruck, delivered as cleaned per-month CSVs (UTC ISO timestamps);
    #     timezone Europe/Vienna (confirmed).
    sites = [
        ("Abu",      "ABU",      "Asia/Dubai",    "dat"),
        ("Vigo",     "VIGO",     "Europe/Madrid", "dat"),
        ("Vigo_ogs", "VIGO_OGS", "Europe/Madrid", "csv"),
        ("Ibk",      "IBK",      "Europe/Vienna", "csv"),
    ]

    datasets = {}
    for folder, code, tz, fmt in sites:
        full_path = os.path.join(base_dir, folder)
        if not os.path.exists(full_path):
            print(f"Warning: folder not found: {full_path}")
            continue
        df_site = process_site(full_path, code, tz, fmt, output_root)
        if df_site is not None:
            datasets[code] = df_site

    # per-site QC + figures (isolated so one failure can't block the rest)
    for code, df_site in datasets.items():
        for step in (qc_histograms, class_count_table, correlation_matrix, feature_importance):
            try:
                step(df_site, code, output_root)
            except Exception as e:  # noqa: BLE001
                print(f"  WARNING: {step.__name__} failed for {code}: {e}")

    return datasets


if __name__ == "__main__":
    datasets = main()
