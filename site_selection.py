"""
SITE SELECTION — r0 regime distribution from ground weather (multi-seed)
========================================================================

Predicts the r0 turbulence-regime DISTRIBUTION of a site from ground weather and
evaluates its transfer to UNSEEN sites. Nothing is tuned on a held-out site:

  * Features    : four weather variables + temporal encodings.
  * Model       : class-balanced XGBoost, fixed hyperparameters (selected by CV on Abu).
  * Split       : site-aware whole-night GroupShuffleSplit 80/20 (leakage-free).
  * Predicted   : SOFT (mean of class probabilities), then temperature-calibrated.
  * Calibration : CROSS-site uses ONE temperature fit on a held-out ABU fold (NLL),
                  per seed, applied to the unseen targets (targets never used for
                  anything). SINGLE-site is self-contained: each site's temperature is
                  fit on an inner calibration fold carved from its OWN training
                  partition, so its 20% test fold is never used to train or calibrate.

Experiments (one flat list, one folder):
  single_{abu,vigo,vigo_ogs,ibk} + cross_{vigo,vigo_ogs,ibk}
  (vigo_ogs tagged ROBUSTNESS.)

MULTI-SEED + SEED-AVERAGED FIGURES:
  Every experiment is run over SEEDS (grouped splits AND every temperature re-drawn
  each seed). Reported numbers are mean ± std. The True-vs-Predicted distribution
  figures are SEED-AVERAGED — predicted bars are the mean predicted distribution
  across seeds with ±std error bars — so each figure is the SAME object as the
  headline table.

Two distributional metrics: TVD -> overlap% = 100*(1-TVD); Wasserstein-1 (cm, order-aware).
Outputs (outputs_site_selection/): distribution_*.png (seed-averaged), cross_overlap.png,
site_selection_metrics.csv (mean/std), site_selection_config.json, site_selection_cache.json
(all numbers needed to re-render the figures), and models/seed_<s>/ (trained models).

Run:  python site_selection.py
Reads clean/<site>/clean_<site>_*.csv  (from dataset_creator_site_selection.py).
"""

import os
import glob
import gzip
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import accuracy_score, f1_score
from sklearn.utils.class_weight import compute_class_weight
from xgboost import XGBClassifier, Booster

# ==========================================================================
# CONFIG
# ==========================================================================

SEED = 42
SEEDS = [42, 1, 7, 123]                                 # grouped splits + temperatures per seed
INNER_CAL_SEED_OFFSET = 10_000                          # single-site inner calibration split seed = seed + offset
BIN_EDGES = [0.0, 3.0, 6.0, 12.0, 24.0, np.inf]
TARGET = "r0_bin"
R0_COL = "night_r0"
CLASS_NAMES = ["C0", "C1", "C2", "C3", "C4"]
N_CLASSES = 5
CLASS_REP_R0_CM = [1.5, 4.5, 9.0, 18.0, 30]   # class representative r0 (cm); Wasserstein support

WEATHER = ["d_ext_temp", "press", "d_humid", "wat_col_hei"]
FEATURES_SINGLE = WEATHER + ["month", "sin_doy", "cos_doy", "sin_time", "cos_time"]
FEATURES_CROSS = WEATHER + ["sin_time", "cos_time"]

SITE_TZ = {"abu": "Asia/Dubai", "vigo": "Europe/Madrid",
           "vigo_ogs": "Europe/Madrid", "ibk": "Europe/Vienna"}
NIGHT_CUTOFF_HOUR = 12
ROBUSTNESS_SITES = {"vigo_ogs"}

XGB_PARAMS = dict(
    n_estimators=747, max_depth=6, learning_rate=0.24338602748245422,
    subsample=0.7088528997538541, colsample_bytree=0.6873761748867334,
    min_child_weight=7, gamma=0.2499059687222197,
    reg_alpha=0.015002023826515765, reg_lambda=6.945512814557502,
)

OUT_ROOT = "outputs_site_selection"
CROSS_TRAIN = "abu"
SINGLE_SITES = ["abu", "vigo", "vigo_ogs", "ibk"]
CROSS_TESTS = ["vigo", "vigo_ogs", "ibk"]

T_GRID = np.round(np.arange(0.50, 5.01, 0.05), 2)

MODELS_SUBDIR = "models"        # trained weights -> outputs_site_selection/models/seed_<s>/


# ==========================================================================
# DATA
# ==========================================================================

def load_site(clean_root, site):
    files = sorted(glob.glob(os.path.join(clean_root, site, f"clean_{site}_*.csv")))
    if not files:
        return None
    df = pd.concat((pd.read_csv(f) for f in files), ignore_index=True)
    dt = pd.to_datetime(df["datetime"], errors="coerce", utc=True).dt.tz_convert(SITE_TZ[site])
    df["_local"] = dt; df["_site"] = site
    df = df.sort_values("_local").reset_index(drop=True)
    df[TARGET] = pd.cut(df[R0_COL].astype(float), bins=BIN_EDGES, labels=False,
                        include_lowest=True, right=False)
    df = df.dropna(subset=FEATURES_SINGLE + [TARGET]).copy()
    df[TARGET] = df[TARGET].astype(int)
    return df


def night_key(local_dt, cutoff_hour=NIGHT_CUTOFF_HOUR):
    shifted = local_dt - pd.to_timedelta((local_dt.dt.hour < cutoff_hour).astype(int), unit="D")
    return shifted.dt.strftime("%Y-%m-%d")


def group_ids(df):
    return (df["_site"].astype(str) + "|" + night_key(df["_local"])).values


def grouped_split(df, seed):
    g = group_ids(df)
    tr, te = next(GroupShuffleSplit(1, test_size=0.20, random_state=seed).split(df, df[TARGET], g))
    return tr, te


# ==========================================================================
# MODEL + TEMPERATURE
# ==========================================================================

class _Model:
    def __init__(self, pipe, classes):
        self.pipe = pipe; self.classes = np.asarray(classes)

    def predict(self, X):
        return self.classes[np.asarray(self.pipe.predict(X)).astype(int)]

    def predict_proba(self, X):
        p = np.asarray(self.pipe.predict_proba(X))
        full = np.zeros((p.shape[0], N_CLASSES), dtype=float)
        full[:, self.classes] = p
        return full


def balanced_weights(y):
    present = np.unique(y)
    w = compute_class_weight("balanced", classes=present, y=y)
    wmap = {int(c): float(wi) for c, wi in zip(present, w)}
    return np.array([wmap[int(c)] for c in y], dtype=float)


def fit_model(X, y):
    classes = np.array(sorted(np.unique(np.asarray(y).astype(int))))
    remap = {int(c): i for i, c in enumerate(classes)}
    y_dense = np.array([remap[int(v)] for v in y], dtype=int)
    pipe = make_pipeline(
        SimpleImputer(strategy="median"),
        XGBClassifier(objective="multi:softprob", tree_method="hist",
                      eval_metric="mlogloss", n_jobs=-1, random_state=SEED, **XGB_PARAMS))
    pipe.fit(X, y_dense, xgbclassifier__sample_weight=balanced_weights(y_dense))
    return _Model(pipe, classes)


def temp_scale(proba, T):
    w = np.power(np.clip(proba, 1e-12, None), 1.0 / T)
    w = np.where(proba > 0, w, 0.0)
    return w / np.clip(w.sum(axis=1, keepdims=True), 1e-12, None)


def fit_T_from_proba(proba, ytrue):
    """Select the temperature on the grid by minimising NLL of the given (model,
    calibration-set) probabilities. The calibration set must be disjoint from the data
    the model was trained on and from the test set."""
    ytrue = np.asarray(ytrue); rows = np.arange(len(ytrue))

    def nll(T):
        pT = temp_scale(proba, T)
        return float(-np.mean(np.log(np.clip(pT[rows, ytrue], 1e-12, 1.0))))

    best_T, best = 1.0, np.inf
    for T in T_GRID:
        v = nll(T)
        if v < best:
            best, best_T = v, float(T)
    return best_T


def fit_temperature(df_abu, seed):
    """CROSS-site temperature: grouped 80/20 split of Abu; a cross-feature model is
    trained on the 80% and T is fit on the held-out 20% (the calibration fold)."""
    tr, cal = grouped_split(df_abu, seed)
    model = fit_model(df_abu[FEATURES_CROSS].iloc[tr], df_abu[TARGET].iloc[tr])
    proba = model.predict_proba(df_abu[FEATURES_CROSS].iloc[cal])
    return fit_T_from_proba(proba, df_abu[TARGET].iloc[cal].values)


# ==========================================================================
# MODEL EXPORT / IMPORT  (share trained weights without sharing the data)
# ==========================================================================
#
# Each trained model is written as two files next to each other:
#   <stem>_xgb.json.gz  XGBoost booster in native JSON, gzip-compressed (portable across
#                       XGBoost versions; compressed to stay below GitHub's file-size limit)
#   <stem>.json         manifest: feature order, class ids, temperature T, bin edges,
#                       imputer medians, XGB params, seed, provenance
# Together they fully define the model (median imputation -> booster -> class scatter ->
# temperature scaling). Only fitted parameters are stored, no training rows.

def save_model_bundle(model, T, features, stem, extra=None):
    os.makedirs(os.path.dirname(stem), exist_ok=True)
    raw = model.pipe.named_steps["xgbclassifier"].get_booster().save_raw(raw_format="json")
    with gzip.open(stem + "_xgb.json.gz", "wb", compresslevel=9) as fh:
        fh.write(bytes(raw))
    imp = model.pipe.named_steps["simpleimputer"]
    manifest = {
        "features": list(features),
        "classes_present": [int(c) for c in model.classes],
        "n_classes": N_CLASSES, "class_names": CLASS_NAMES,
        "bin_edges_cm": [e if np.isfinite(e) else "inf" for e in BIN_EDGES],
        "temperature": float(T),
        "imputer_strategy": "median",
        "imputer_medians": [float(v) for v in imp.statistics_],
        "xgb_params": XGB_PARAMS, "random_state": SEED,
        "inference": ("X = X[features]; fill NaN with imputer_medians; proba = booster "
                      "prediction; scatter into n_classes via classes_present; then "
                      "temp_scale(proba, temperature)"),
    }
    if extra:
        manifest.update(extra)
    with open(stem + ".json", "w") as fh:
        json.dump(manifest, fh, indent=2, default=_json_default)


class _BundleModel:
    """Model rebuilt from a saved bundle; same predict_proba contract as _Model."""
    def __init__(self, booster, manifest):
        self.booster = booster
        self.features = manifest["features"]
        self.classes = np.asarray(manifest["classes_present"], int)
        self.medians = np.asarray(manifest["imputer_medians"], float)

    def predict_proba(self, X):
        X = np.asarray(X[self.features] if hasattr(X, "columns") else X, dtype=float)
        X = np.where(np.isfinite(X), X, self.medians[None, :])
        p = np.asarray(self.booster.inplace_predict(X)).reshape(len(X), len(self.classes))
        full = np.zeros((p.shape[0], N_CLASSES), dtype=float)
        full[:, self.classes] = p
        return full


def load_model_bundle(stem):
    """Load a saved bundle -> (model, T, manifest). Needs no training data."""
    with open(stem + ".json") as fh:
        manifest = json.load(fh)
    booster = Booster()
    if os.path.exists(stem + "_xgb.json.gz"):
        with gzip.open(stem + "_xgb.json.gz", "rb") as fh:
            booster.load_model(bytearray(fh.read()))
    else:
        booster.load_model(stem + "_xgb.json")
    return _BundleModel(booster, manifest), manifest["temperature"], manifest


def predict_with_bundle(stem, df):
    """Calibrated class probabilities [N, n_classes] for a new dataframe `df` that has
    the manifest's feature columns (same units/definitions as the training sites)."""
    model, T, manifest = load_model_bundle(stem)
    return temp_scale(model.predict_proba(df[manifest["features"]]), T)


# ==========================================================================
# METRICS
# ==========================================================================

def class_distribution(y):
    c = np.bincount(np.asarray(y), minlength=N_CLASSES).astype(float)
    return 100.0 * c / c.sum()


def wasserstein_cm(tp_pct, pp_pct):
    p = np.asarray(tp_pct) / 100.0; q = np.asarray(pp_pct) / 100.0
    gaps = np.diff(CLASS_REP_R0_CM)
    cdf_p = np.cumsum(p)[:-1]; cdf_q = np.cumsum(q)[:-1]
    return float(np.sum(np.abs(cdf_p - cdf_q) * gaps))


def metrics_from_dist(tp, pp, y_true, y_pred):
    tvd = float(0.5 * np.abs(pp - tp).sum() / 100.0)
    return {"tvd": tvd, "overlap_pct": 100.0 * (1.0 - tvd),
            "wasserstein_cm": wasserstein_cm(tp, pp),
            "macro_f1": f1_score(y_true, y_pred, average="macro"),
            "weighted_f1": f1_score(y_true, y_pred, average="weighted"),
            "accuracy": accuracy_score(y_true, y_pred)}


def evaluate(model, X, y, T):
    proba = model.predict_proba(X); yhat = model.predict(X)
    tp = class_distribution(y)
    pp = 100.0 * temp_scale(proba, T).mean(axis=0)
    return metrics_from_dist(tp, pp, y, yhat), tp, pp


def prior_metrics(y_train, y_test):
    p_tr = class_distribution(y_train); p_te = class_distribution(y_test)
    tvd = float(0.5 * np.abs(p_tr - p_te).sum() / 100.0)
    return {"prior_tvd": tvd, "prior_overlap_pct": 100.0 * (1.0 - tvd),
            "prior_wasserstein_cm": wasserstein_cm(p_te, p_tr)}


# ==========================================================================
# ONE SEED PASS
# ==========================================================================

def run_once(base_dfs, seed, T_cross, models_dir=None):
    """Return {experiment: dict(metrics + tp + pp + ytrue/ypred dists)} for one seed.

    Single-site: self-contained, leakage-free. Outer grouped 80/20 -> (train_val, test);
    train_val is split again (grouped) into inner-train (model) and inner-cal (temperature).
    Model + per-site T are frozen, then evaluated on the untouched 20% test.

    Cross-site: model trained on ALL of Abu; the single Abu temperature `T_cross` applied
    to each fully held-out target site.
    """
    out = {}
    for name in SINGLE_SITES:
        df = base_dfs.get(name)
        if df is None:
            continue
        tr_outer, te = grouped_split(df, seed)                 # outer 80/20 (train_val / test)
        df_tv = df.iloc[tr_outer]
        inner_tr, inner_cal = grouped_split(df_tv, seed + INNER_CAL_SEED_OFFSET)  # inner 80/20 of train_val
        model = fit_model(df_tv[FEATURES_SINGLE].iloc[inner_tr], df_tv[TARGET].iloc[inner_tr])
        proba_cal = model.predict_proba(df_tv[FEATURES_SINGLE].iloc[inner_cal])
        T_site = fit_T_from_proba(proba_cal, df_tv[TARGET].iloc[inner_cal].values)
        if models_dir:
            save_model_bundle(model, T_site, FEATURES_SINGLE,
                              os.path.join(models_dir, f"seed_{seed}", f"single_{name}"),
                              extra={"experiment": f"single_{name}", "trained_on": name,
                                     "seed": seed, "kind": "single"})
        yte = df[TARGET].iloc[te].values
        m, tp, pp = evaluate(model, df[FEATURES_SINGLE].iloc[te], yte, T_site)
        out[f"single_{name}"] = dict(kind="single", role=_role(name), tp=tp, pp=pp, calib_T=T_site,
                                     **m, **prior_metrics(df_tv[TARGET].values, yte))
    df_train = base_dfs.get(CROSS_TRAIN)
    if df_train is not None:
        cross_model = fit_model(df_train[FEATURES_CROSS], df_train[TARGET])
        if models_dir:
            save_model_bundle(cross_model, T_cross, FEATURES_CROSS,
                              os.path.join(models_dir, f"seed_{seed}", f"cross_{CROSS_TRAIN}"),
                              extra={"experiment": "cross", "trained_on": CROSS_TRAIN,
                                     "seed": seed, "kind": "cross",
                                     "note": "transfer model: apply to any new site"})
        ytr = df_train[TARGET].values
        for name in CROSS_TESTS:
            df_test = base_dfs.get(name)
            if df_test is None:
                continue
            yte = df_test[TARGET].values
            m, tp, pp = evaluate(cross_model, df_test[FEATURES_CROSS], yte, T_cross)
            out[f"cross_{name}"] = dict(kind="cross", role=_role(name), tp=tp, pp=pp, calib_T=T_cross,
                                        **m, **prior_metrics(ytr, yte))
    return out


def _role(name):
    return "robustness" if any(s in name for s in ROBUSTNESS_SITES) else "headline"


# ==========================================================================
# AGGREGATION (numbers + seed-averaged distributions)
# ==========================================================================

def aggregate(per_seed, seeds):
    exps = list(per_seed[seeds[0]].keys())
    metric_keys = ["overlap_pct", "tvd", "wasserstein_cm", "macro_f1", "weighted_f1",
                   "accuracy", "prior_overlap_pct", "prior_tvd", "prior_wasserstein_cm"]
    rows, dists = [], {}
    for e in exps:
        present = [s for s in seeds if e in per_seed[s]]
        row = {"experiment": e, "kind": per_seed[present[0]][e]["kind"],
               "role": per_seed[present[0]][e]["role"], "n_seeds": len(present)}
        for k in metric_keys:
            v = np.array([per_seed[s][e][k] for s in present])
            row[f"{k}_mean"] = float(v.mean()); row[f"{k}_std"] = float(v.std())
        # fitted temperature, averaged across seeds (reporting convenience)
        Tv = np.array([per_seed[s][e]["calib_T"] for s in present])
        row["calib_T_mean"] = float(Tv.mean()); row["calib_T_std"] = float(Tv.std())
        # seed-averaged distributions (true is seed-invariant for cross; varies slightly
        # for single via the split, so average both)
        tp = np.mean([per_seed[s][e]["tp"] for s in present], axis=0)
        pp_stack = np.stack([per_seed[s][e]["pp"] for s in present], axis=0)
        rows.append(row)
        dists[e] = dict(tp=tp, pp_mean=pp_stack.mean(axis=0), pp_std=pp_stack.std(axis=0),
                        role=row["role"], kind=row["kind"],
                        overlap_mean=row["overlap_pct_mean"], overlap_std=row["overlap_pct_std"])
    return rows, dists


# ==========================================================================
# CACHE  (persist everything the figures need — replot without re-running models)
# ==========================================================================

CACHE_NAME = "site_selection_cache.json"


def _json_default(o):
    """Fallback so stray numpy scalars/arrays serialize cleanly."""
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not JSON-serializable: {type(o)}")


def write_cache(rows, dists, out_dir):
    """Save the full run (metrics table + seed-averaged per-experiment distributions) to one
    JSON, enough to reproduce distribution_*.png and cross_overlap.png without loading data
    or fitting models. `rows` already holds plain floats/strings;
    `dists` arrays are converted to lists here."""
    cache = {
        "meta": {
            "bin_edges_cm": [e if np.isfinite(e) else "inf" for e in BIN_EDGES],
            "class_names": CLASS_NAMES,
            "class_rep_r0_cm": CLASS_REP_R0_CM,
            "n_classes": N_CLASSES,
            "seeds": SEEDS,
            "n_seeds": len(SEEDS),
            "out_root": OUT_ROOT,
        },
        "rows": rows,
        "dists": {
            e: {
                "tp": np.asarray(d["tp"]).tolist(),
                "pp_mean": np.asarray(d["pp_mean"]).tolist(),
                "pp_std": np.asarray(d["pp_std"]).tolist(),
                "overlap_mean": float(d["overlap_mean"]),
                "overlap_std": float(d["overlap_std"]),
                "role": d["role"],
                "kind": d["kind"],
            }
            for e, d in dists.items()
        },
    }
    path = os.path.join(out_dir, CACHE_NAME)
    with open(path, "w") as fh:
        json.dump(cache, fh, indent=2, default=_json_default)
    return path


# ==========================================================================
# FIGURES (seed-averaged)
# ==========================================================================

def fig_distribution(d, path, title):
    x = np.arange(N_CLASSES); w = 0.4
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - w/2, d["tp"], w, label="True", color="#3b6fb0")
    ax.bar(x + w/2, d["pp_mean"], w, yerr=d["pp_std"], label="Predicted (seed-avg)",
           color="#5aa469", ecolor="#333", capsize=3)
    ax.set_xticks(x); ax.set_xticklabels(CLASS_NAMES)
    ax.set_ylabel("Share of time (%)")
    ax.set_title(f"{title}\noverlap = {d['overlap_mean']:.1f} ± {d['overlap_std']:.1f}%")
    ax.legend(); ax.grid(axis="y", ls="--", alpha=0.4)
    plt.tight_layout(); plt.savefig(path, dpi=200, bbox_inches="tight"); plt.close()


def fig_cross_overlap(rows, path):
    cross = [r for r in rows if r["kind"] == "cross"]
    x = np.arange(len(cross))
    fig, ax = plt.subplots(figsize=(max(7, 1.4 * len(cross)), 5))
    ax.bar(x, [r["overlap_pct_mean"] for r in cross],
           yerr=[r["overlap_pct_std"] for r in cross], color="#3b6fb0", ecolor="black", capsize=4)
    ax.scatter(x, [r["prior_overlap_pct_mean"] for r in cross], color="#c0504d", zorder=3,
               label="prior overlap%")
    ax.set_xticks(x); ax.set_xticklabels([r["experiment"] for r in cross], rotation=30, ha="right")
    ax.set_ylabel("Distribution overlap %"); ax.set_ylim(0, 100)
    ax.set_title(f"Cross transfer overlap — mean ± std over {len(SEEDS)} seeds")
    ax.legend(); ax.grid(axis="y", ls="--", alpha=0.4)
    plt.tight_layout(); plt.savefig(path, dpi=200, bbox_inches="tight"); plt.close()


# ==========================================================================
# MAIN
# ==========================================================================

def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    clean_root = os.path.join(script_dir, "clean")
    out_dir = os.path.join(script_dir, OUT_ROOT); os.makedirs(out_dir, exist_ok=True)

    base = {}
    for s in SINGLE_SITES:
        df = load_site(clean_root, s)
        if df is not None:
            base[s] = df; print(f"  loaded {s}: {len(df)} rows")
    if "abu" not in base:
        raise SystemExit("Abu data required.")

    models_dir = os.path.join(out_dir, MODELS_SUBDIR)
    per_seed = {}
    for seed in SEEDS:
        T_cross = fit_temperature(base["abu"], seed)       # cross-site temperature (Abu only)
        per_seed[seed] = run_once(base, seed, T_cross, models_dir=models_dir)
        print(f"  seed {seed:>4}: T_cross={T_cross:.2f}  "
              + "  ".join(f"{e.replace('cross_','x:')}={per_seed[seed][e]['overlap_pct']:.1f}%"
                          for e in per_seed[seed] if per_seed[seed][e]["kind"] == "cross"))

    rows, dists = aggregate(per_seed, SEEDS)

    # persist FIRST (models are the expensive part) so figures can be re-rendered any time
    cache_path = write_cache(rows, dists, out_dir)
    print(f"  cached run -> {cache_path}")

    # seed-averaged figures
    for e, d in dists.items():
        nice = e.replace("single_", "").replace("cross_", "cross abu->")
        fig_distribution(d, os.path.join(out_dir, f"distribution_{e}.png"),
                         f"r0 distribution — {nice}")
    fig_cross_overlap(rows, os.path.join(out_dir, "cross_overlap.png"))
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "site_selection_metrics.csv"), index=False)

    blob = {"bin_edges_cm": [e if np.isfinite(e) else "inf" for e in BIN_EDGES],
            "pipeline": ("base features + soft + temperature; cross-site T from Abu hold-out, "
                         "single-site T from each site's own inner calibration fold; figures seed-averaged"),
            "seeds": SEEDS, "features_single": FEATURES_SINGLE, "features_cross": FEATURES_CROSS,
            "metrics": ["TVD/overlap%", "Wasserstein-1 (cm)", "macro/weighted F1"],
            "single_sites": SINGLE_SITES, "cross_tests": [f"abu->{t}" for t in CROSS_TESTS],
            "robustness_sites": sorted(ROBUSTNESS_SITES)}
    with open(os.path.join(out_dir, "site_selection_config.json"), "w") as fh:
        json.dump(blob, fh, indent=2)

    # ---- headline ----
    print("\n" + "=" * 96)
    print(f"HEADLINE — cross transfer over {len(SEEDS)} seeds {SEEDS}  (overlap=100·(1−TVD); mean ± std)")
    print("=" * 96)
    print(f"  {'experiment':<20}{'overlap%':>16}{'TVD':>17}{'W1 cm':>16}{'prior ov%':>11}  role")
    for r in rows:
        if r["kind"] != "cross":
            continue
        print(f"  {r['experiment']:<20}"
              f"{r['overlap_pct_mean']:>10.1f}±{r['overlap_pct_std']:<4.1f}"
              f"{r['tvd_mean']:>11.4f}±{r['tvd_std']:<5.4f}"
              f"{r['wasserstein_cm_mean']:>9.3f}±{r['wasserstein_cm_std']:<5.3f}"
              f"{r['prior_overlap_pct_mean']:>11.1f}  {r['role']}")
    print("\n  headline = cross_vigo & cross_ibk; cross_vigo_ogs is a robustness note.")
    print(f"  saved -> {OUT_ROOT}/  (seed-averaged distribution_*.png, cross_overlap.png,")
    print("           site_selection_metrics.csv, site_selection_config.json,")
    print(f"           {CACHE_NAME})")
    print(f"  models -> {OUT_ROOT}/{MODELS_SUBDIR}/seed_<s>/{{cross_abu,single_<site>}}"
          "{.json,_xgb.json.gz}")


if __name__ == "__main__":
    main()
