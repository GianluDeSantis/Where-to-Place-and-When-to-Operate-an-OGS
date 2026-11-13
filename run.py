"""
RUN ON YOUR OWN ISM DATA
========================

One entry point for applying the two pipelines to a new station.

  site      Pre-process the station data and apply the PRETRAINED cross-site model
            (trained on Abu Dhabi, 4 seeds, shipped in outputs_site_selection/models/).
            No training. Output: the predicted r0-class distribution of the site, and
            the class probabilities per timestamp. If the data contain r0, the observed
            distribution and the overlap / TVD / Wasserstein-1 scores are reported too.

  forecast  Pre-process the station data and TRAIN + EVALUATE the night-level
            forecaster (quantile LSTM + directional Random Forest) on it, with the same
            four-fold walk-forward protocol as in the paper. Requires r0, temperature
            and humidity, and enough nights (>= 60 usable nights).

Examples:
  python run.py site     --data ISM/MySite --tz Europe/Rome
  python run.py site     --data my_csvs/   --tz America/Santiago --format csv
  python run.py forecast --data ISM/MySite --tz Europe/Rome --out results_mysite

Input formats (--format):
  dat  raw ISM_*.dat files (32 positional columns, dd/mm/YYYY HH:MM:SS, UTC).
  csv  *.csv files with a header containing
         datetime (ISO-8601 with UTC offset), d_ext_temp, press, d_humid, wat_col_hei
       plus night_r0 (optional for `site`, required for `forecast`) and optionally lux.
--tz is the IANA timezone of the station (used for time-of-night features and for
assigning measurements to nights).
"""

import os
import json
import argparse

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(HERE, "outputs_site_selection", "models")


# ==========================================================================
# SITE: pretrained cross-site distribution model
# ==========================================================================

def run_site(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import dataset_creator_site_selection as dcs
    import site_selection as ss

    out_dir = args.out or os.path.join(HERE, f"results_site_{_name(args.data)}")
    os.makedirs(out_dir, exist_ok=True)

    df = dcs.process_site(args.data, _name(args.data).upper(), args.tz, args.format,
                          output_root=None, require_target=False)
    if df is None or df.empty:
        raise SystemExit("No usable rows (all four weather variables are required).")

    has_r0 = df[dcs.TARGET].notna().any()
    mask_kind = args.night_mask
    if mask_kind == "auto":
        mask_kind = "r0" if has_r0 else ("lux" if "lux" in df.columns else "none")
    if mask_kind == "r0":
        df = df[df[dcs.TARGET].notna()]
    elif mask_kind == "lux":
        df = df[pd.to_numeric(df["lux"], errors="coerce") < args.lux_night]
    else:
        print("  WARNING: no night mask applied; the model was trained on night-time "
              "(DIMM observing) data only.")
    if df.empty:
        raise SystemExit(f"No rows left after the '{mask_kind}' night mask.")
    print(f"  night mask: {mask_kind} -> {len(df)} rows")

    seeds = sorted(int(d.split("_")[1]) for d in os.listdir(MODELS_DIR)
                   if d.startswith("seed_"))
    if not seeds:
        raise SystemExit(f"No pretrained models found in {MODELS_DIR}")
    probas = np.stack([ss.predict_with_bundle(
        os.path.join(MODELS_DIR, f"seed_{s}", f"cross_{ss.CROSS_TRAIN}"), df) for s in seeds])
    proba = probas.mean(axis=0)                           # seed ensemble, per timestamp
    pp_seed = 100.0 * probas.mean(axis=1)                 # [n_seeds, n_classes]
    pp_mean, pp_std = pp_seed.mean(axis=0), pp_seed.std(axis=0)

    edges = ss.BIN_EDGES
    ranges = [f"[{edges[i]:g}, {edges[i+1]:g})" if np.isfinite(edges[i+1])
              else f">= {edges[i]:g}" for i in range(ss.N_CLASSES)]
    dist = pd.DataFrame({"class": ss.CLASS_NAMES, "r0_range_cm": ranges,
                         "predicted_pct": pp_mean, "predicted_pct_std_over_seeds": pp_std})

    summary = {"data": os.path.abspath(args.data), "timezone": args.tz,
               "night_mask": mask_kind, "n_rows": int(len(df)),
               "n_nights": int(ss.night_key(df["datetime"]).nunique()),
               "seeds": seeds, "trained_on": ss.CROSS_TRAIN}
    if has_r0:
        r0 = df[dcs.TARGET].dropna().astype(float)
        y = pd.cut(r0, bins=edges, labels=False, include_lowest=True, right=False).astype(int)
        tp = ss.class_distribution(y.values)
        dist["observed_pct"] = tp
        valid = df[dcs.TARGET].notna().values             # score on the rows that have r0
        scores = [ss.metrics_from_dist(tp, 100.0 * probas[i][valid].mean(axis=0), y.values,
                                       probas[i][valid].argmax(1))
                  for i in range(len(seeds))]
        for k in ["overlap_pct", "tvd", "wasserstein_cm"]:
            v = np.array([sc[k] for sc in scores])
            summary[f"{k}_mean"] = float(v.mean()); summary[f"{k}_std"] = float(v.std())

    dist.to_csv(os.path.join(out_dir, "predicted_distribution.csv"), index=False)
    ts = pd.DataFrame(proba, columns=[f"p_{c}" for c in ss.CLASS_NAMES])
    ts.insert(0, "datetime", df["datetime"].values)
    if has_r0:
        ts["night_r0"] = df[dcs.TARGET].values
    ts.to_csv(os.path.join(out_dir, "predicted_probabilities.csv"), index=False)
    with open(os.path.join(out_dir, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)

    x = np.arange(ss.N_CLASSES); w = 0.4
    fig, ax = plt.subplots(figsize=(8, 5))
    if has_r0:
        ax.bar(x - w/2, dist["observed_pct"], w, label="Observed", color="#3b6fb0")
    ax.bar(x + (w/2 if has_r0 else 0), pp_mean, w, yerr=pp_std, capsize=3, ecolor="#333",
           label="Predicted (Abu Dhabi model)", color="#5aa469")
    ax.set_xticks(x); ax.set_xticklabels([f"{c}\n{r}" for c, r in zip(ss.CLASS_NAMES, ranges)])
    ax.set_ylabel("Share of time (%)"); ax.set_xlabel("$r_0$ class (cm)")
    title = f"{_name(args.data)}: predicted $r_0$ distribution"
    if has_r0:
        title += f"\noverlap = {summary['overlap_pct_mean']:.1f} ± {summary['overlap_pct_std']:.1f}%"
    ax.set_title(title); ax.legend(); ax.grid(axis="y", ls="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "predicted_distribution.png"), dpi=200, bbox_inches="tight")
    plt.close()

    print("\n" + dist.to_string(index=False, float_format=lambda v: f"{v:.1f}"))
    if has_r0:
        print(f"\n  overlap {summary['overlap_pct_mean']:.1f} ± {summary['overlap_pct_std']:.1f}% | "
              f"W1 {summary['wasserstein_cm_mean']:.2f} cm")
    print(f"  saved to {out_dir}/")


# ==========================================================================
# FORECAST: train + evaluate the night-level forecaster on a new site
# ==========================================================================

def run_forecast(args):
    import dataset_creator_orchestrator as dco

    out_dir = args.out or os.path.join(HERE, f"results_forecast_{_name(args.data)}")
    cache_dir = os.path.join(out_dir, "cache_dataset")
    print(f"Building forecasting dataset from {args.data} ({args.tz}, fmt={args.format})...")
    W, P = dco.build_all(args.data, tz=args.tz, fmt=args.format, date_range=None)
    _, meta = dco.write_cache(W, P, cache_dir, site=_name(args.data))
    print(f"  LSTM windows {meta['n_lstm_windows']} / {meta['n_lstm_nights']} nights | "
          f"RF nights {meta['n_rf_nights']} | intersection {meta['n_intersection_nights']}")

    import orchestrator                                    # imports TensorFlow
    orchestrator.main(cache_dir=cache_dir, out_dir=out_dir)


# ==========================================================================

def _name(path):
    return os.path.basename(os.path.normpath(path)).lower()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1].strip(),
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="task", required=True)
    for name, hlp in [("site", "r0 distribution with the pretrained Abu Dhabi model"),
                      ("forecast", "train + evaluate the night-level forecaster")]:
        p = sub.add_parser(name, help=hlp)
        p.add_argument("--data", required=True, help="folder with the station files")
        p.add_argument("--tz", required=True, help="IANA timezone, e.g. Europe/Madrid")
        p.add_argument("--format", choices=["dat", "csv"], default="dat")
        p.add_argument("--out", default=None, help="output folder")
        if name == "site":
            p.add_argument("--night-mask", choices=["auto", "r0", "lux", "none"],
                           default="auto",
                           help="rows to use: valid r0 (auto if present), lux < "
                                "--lux-night, or all rows")
            p.add_argument("--lux-night", type=float, default=10.0)
    args = ap.parse_args()
    if not os.path.isdir(args.data):
        raise SystemExit(f"Data folder not found: {args.data}")
    {"site": run_site, "forecast": run_forecast}[args.task](args)


if __name__ == "__main__":
    main()
