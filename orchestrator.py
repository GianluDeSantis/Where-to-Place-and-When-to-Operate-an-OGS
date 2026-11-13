"""
ORCHESTRATOR — night-level r0 forecasting (quantitative + directional)
======================================================================

Loads the disk cache built by dataset_creator_orchestrator.py and runs the
two-tool night-level forecast under a four-fold walk-forward evaluation.

Evaluation populations: each tool is evaluated on its own eligible nights.
Walk-forward folds are cut on the chronologically sorted UNION of LSTM and RF
nights, so both tools share the same calendar boundaries in every fold (no test
night of either tool precedes a training night of the other). The LSTM uses every
LSTM night in a block, the RF every RF night. Validation nights are the last 15%
of the LSTM training nights. The trajectory-implied direction and the agreement
gate need both tools, so they are scored on the night-level cards (nights with an
LSTM window AND an RF row); the RF and always-STABLE are additionally scored on
all RF test nights.

  TOOL 1 - QUANTITATIVE (quantile LSTM):
    rest-of-night r0 trajectory with a calibrated uncertainty band. The LSTM
    emits (p10, p50, p90) via a monotone quantile head trained with a masked
    pinball loss; the p50 is the point trajectory. The p10-p90 band is
    coverage-calibrated on validation nights with a per-lead width factor
    alpha >= 1 (calibration may only widen). Inputs: r0 history, causal
    night-before median, day-of-year climatology summary, hours since sunset.
    Reported as cm-MAE, relative error, Spearman rho, interval coverage and
    width per lead, against persistence and climatology baselines.
  TOOL 2 - DIRECTIONAL (RandomForest): DEGRADE / STABLE / IMPROVE of the
    rest-of-night median r0 class relative to the first-2 h median class.
    Macro-F1, accuracy and per-class recall vs an always-STABLE baseline.
  AGREEMENT - when the LSTM-implied direction and the RF call agree,
    directional reliability is higher; significance is assessed with a
    label-permutation test. The two models are not fused.

Climatology and validation independence: the day-of-year climatology used as
LSTM INPUT is fit on the model-fitting nights only (training block minus
validation nights) and used for train/val/test feature construction alike. The
standalone climatology BASELINE uses the full training block. Test nights are
excluded from every fitted quantity.

Prereq:   python dataset_creator_orchestrator.py   (writes cache_dataset/)
Run:      python orchestrator.py
Outputs (outputs_orchestrator/):
  orch_forecast_vs_lead.csv   per-lead cm-MAE, relerr, rho for all arms
  orch_perfold_vs_lead.csv    per-fold x arm x lead cm-MAE and relerr
  orch_band_vs_lead.csv       band coverage / p10-tail / width per lead
  orch_stratified.csv         per arm x class x lead cm-MAE (+ n)
  orch_directional.csv        RF / LSTM-implied / always-STABLE scores, per population
                              (cards = nights with both tools; all_rf = all RF test nights)
  orch_rf_all.csv             RF prediction for every RF test night
  orch_rf_confusion_all.csv   RF confusion matrix on all RF test nights
  orch_folds.csv              per-fold night counts and test-block dates
  orch_cards.csv              per-night product (trajectory + band + RF + agree)
  orch_agreement.csv          agreement-gate accuracies + permutation p
  orch_example_night.csv      one test night's band + observations
  orch_summary.json           headline metrics and counts
  models/fold_<k>/            trained LSTM weights (per seed), normalisation,
                              band factors + climatology table, RF, manifest
  figures: orch_forecast.png, orch_relerr.png, orch_coverage.png,
           orch_directional.png, orch_agreement.png, orch_cards.png
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, classification_report, accuracy_score
import joblib

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, optimizers

# shared data layer
import dataset_creator_orchestrator as dc
from dataset_creator_orchestrator import (bin_r0, bin_r0_scalar, night_folds, idx_for,
                                          climatology, DIR_FEATS, DIR_NAMES, CLASS_NAMES,
                                          STEP_MIN, VAL_NIGHT_FRAC)

# model hyperparameters (the data configuration lives in dataset_creator_orchestrator.py)
SELECT_LEAD_MIN = 180
SEEDS = [42, 1, 7, 123]
EPOCHS = 200; PATIENCE = 20
LSTM_CFG = dict(enc_units=96, dec_units=32, dropout=0.2, recurrent_dropout=0.1,
                learning_rate=0.003, batch_size=128)
RF_TREES = 400
MIN_PAIRS = 10
N_PERM = 1000
MIN_NIGHTS = 60                          # minimum usable nights for the walk-forward
QUANTILES = np.array([0.1, 0.5, 0.9], dtype=np.float32)
NOMINAL = 0.8
ALPHA_GRID = np.linspace(1.0, 3.0, 21)   # alpha >= 1: may only widen


# ==========================================================================
# LSTM
# ==========================================================================

def masked_pinball_loss(y_true, y_pred):
    """y_true: [B,T,2]=(delta, mask). y_pred: [B,T,3] quantile deltas."""
    tgt = y_true[:, :, 0:1]; mask = y_true[:, :, 1:2]
    q = tf.constant(QUANTILES.reshape(1, 1, 3))
    err = tgt - y_pred
    pin = tf.maximum(q * err, (q - 1.0) * err) * mask
    return tf.reduce_sum(pin) / (tf.reduce_sum(mask) * 3.0 + 1e-8)


def lstm_assemble(W, idx, clim_all):
    X = W["X"][idx]; hist = X.shape[1]
    nb_b = np.repeat(W["nb"][idx][:, None, :], hist, axis=1)
    csub = clim_all[idx]
    clim_sum = np.stack([np.nanmean(csub, 1), csub[:, -1]], axis=1)
    clim_b = np.repeat(clim_sum[:, None, :], hist, axis=1)
    hss_b = np.repeat(W["hss"][idx][:, None, None], hist, axis=1)
    return np.concatenate([X, nb_b, clim_b, hss_b], axis=2).astype(np.float32)


def pack(W, idx):
    return np.concatenate([np.nan_to_num(W["Yd"][idx], nan=0.0)[:, :, None],
                           W["M"][idx].astype(np.float32)[:, :, None]], axis=2)


def lstm_build(hist, nf, pred, seed):
    tf.keras.utils.set_random_seed(seed); cfg = LSTM_CFG
    inp = layers.Input((hist, nf))
    x = layers.Bidirectional(layers.LSTM(cfg["enc_units"], dropout=cfg["dropout"],
                             recurrent_dropout=cfg["recurrent_dropout"]))(inp)
    x = layers.RepeatVector(pred)(x)
    x = layers.LSTM(cfg["dec_units"], return_sequences=True, dropout=cfg["dropout"],
                    recurrent_dropout=cfg["recurrent_dropout"])(x)
    raw = layers.TimeDistributed(layers.Dense(3))(x)     # (c, a, b)

    def to_quantiles(r):
        c = r[:, :, 0:1]
        lo = c - tf.nn.softplus(r[:, :, 1:2])
        hi = c + tf.nn.softplus(r[:, :, 2:3])
        return tf.concat([lo, c, hi], axis=2)            # monotone p10<=p50<=p90
    m = models.Model(inp, layers.Lambda(to_quantiles)(raw))
    m.compile(optimizer=optimizers.Adam(cfg["learning_rate"]),
              loss=masked_pinball_loss)
    return m


def climatology_table(Yd_tr, doy_tr):
    """Exportable form of dc.climatology(): per DOY-bucket mean delta trajectory
    (+ global mean fallback). Aggregated statistics only, no per-night data."""
    b_tr = doy_tr // dc.DOY_BUCKET_DAYS
    gm = np.nanmean(Yd_tr, axis=0); buckets, curves = [], []
    for b in np.unique(b_tr):
        m = np.nanmean(Yd_tr[b_tr == b], axis=0)
        buckets.append(int(b)); curves.append(np.where(np.isfinite(m), m, gm))
    return np.asarray(buckets, np.int32), np.asarray(curves, np.float32), gm.astype(np.float32)


def run_lstm(W, tr_idx, val_idx, te_idx, clim_feat, save_dir=None):
    """Train/val/test feature construction all use the SAME climatology `clim_feat`
    (fit on the model-fitting nights only; see main()), so the model's input
    distribution is consistent across splits and the validation nights never enter
    their own climatology features."""
    Xtr = lstm_assemble(W, tr_idx, clim_feat)
    Xval = lstm_assemble(W, val_idx, clim_feat)
    Xte = lstm_assemble(W, te_idx, clim_feat)
    mu = Xtr.reshape(-1, Xtr.shape[-1]).mean(0); sd = Xtr.reshape(-1, Xtr.shape[-1]).std(0) + 1e-8
    Xtr, Xval, Xte = (Xtr-mu)/sd, (Xval-mu)/sd, (Xte-mu)/sd
    Ytr, Yval = pack(W, tr_idx), pack(W, val_idx)
    ps = W["pred_steps"]; y0val, y0te = W["y0"][val_idx], W["y0"][te_idx]
    pv, pt = [], []
    for s in SEEDS:
        m = lstm_build(Xtr.shape[1], Xtr.shape[2], ps, s)
        es = callbacks.EarlyStopping(monitor="val_loss", patience=PATIENCE, restore_best_weights=True)
        rlr = callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=7, min_lr=1e-5)
        m.fit(Xtr, Ytr, validation_data=(Xval, Yval), epochs=EPOCHS,
              batch_size=LSTM_CFG["batch_size"], callbacks=[es, rlr], verbose=0)
        if save_dir:                       # best (early-stopped) weights of this seed
            m.save_weights(os.path.join(save_dir, f"lstm_seed{s}.weights.h5"))
        pv.append(y0val[:, None, None] + m.predict(Xval, verbose=0))
        pt.append(y0te[:, None, None] + m.predict(Xte, verbose=0))
    if save_dir:                           # input standardisation used by these weights
        np.savez(os.path.join(save_dir, "lstm_norm.npz"), mu=mu, sd=sd,
                 hist_steps=Xtr.shape[1], n_features=Xtr.shape[2], pred_steps=ps)
    return np.mean(pv, 0), np.mean(pt, 0)     # [N, pred, 3] absolute quantiles


def fit_alphas(true_val, lo_val, mid_val, hi_val):
    """Per-lead width factor (>=1) so validation coverage of the band centered
    on the DEPLOYED point forecast hits NOMINAL."""
    P = true_val.shape[1]; alphas = np.ones(P)
    for j in range(P):
        ok = np.isfinite(true_val[:, j])
        if ok.sum() < MIN_PAIRS:
            continue
        tj = true_val[ok, j]; m = mid_val[ok, j]
        dlo = m - lo_val[ok, j]; dhi = hi_val[ok, j] - m
        best, bg = 1.0, np.inf
        for a in ALPHA_GRID:
            cov = np.mean((tj >= m - a * dlo) & (tj <= m + a * dhi))
            g = abs(cov - NOMINAL)
            if g < bg:
                best, bg = a, g
        alphas[j] = best
    return alphas


def coverage_lead(true_abs, lo, hi):
    P = true_abs.shape[1]
    cov = np.full(P, np.nan); below = np.full(P, np.nan); width = np.full(P, np.nan)
    for j in range(P):
        ok = np.isfinite(true_abs[:, j])
        if ok.sum() >= MIN_PAIRS:
            tj = true_abs[ok, j]
            cov[j] = np.mean((tj >= lo[ok, j]) & (tj <= hi[ok, j]))
            below[j] = np.mean(tj < lo[ok, j])
            width[j] = np.mean(hi[ok, j] - lo[ok, j])
    return cov, below, width


def mae_lead(t, p):
    return np.nanmean(np.abs(t - p), axis=0)


def relerr_lead(t, p):
    out = np.full(t.shape[1], np.nan)
    for j in range(t.shape[1]):
        ok = np.isfinite(t[:, j]) & np.isfinite(p[:, j])
        if ok.sum() >= MIN_PAIRS:
            out[j] = np.median(np.abs(t[ok, j] - p[ok, j]) / np.maximum(t[ok, j], 0.5))
    return out


def rho_lead(t, p):
    out = np.full(t.shape[1], np.nan)
    for j in range(t.shape[1]):
        ok = np.isfinite(t[:, j]) & np.isfinite(p[:, j])
        if ok.sum() >= MIN_PAIRS and np.std(t[ok, j]) > 1e-9 and np.std(p[ok, j]) > 1e-9:
            out[j], _ = spearmanr(t[ok, j], p[ok, j])
    return out


# ==========================================================================
# MAIN
# ==========================================================================

def main(cache_dir=None, out_dir=None):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    out_dir = out_dir or os.path.join(script_dir, "outputs_orchestrator")
    os.makedirs(out_dir, exist_ok=True)

    # load the cache (built by dataset_creator_orchestrator.py or run.py)
    try:
        W, P, meta = dc.load_cache(cache_dir)
    except FileNotFoundError:
        print("Cache not found. Run:  python dataset_creator_orchestrator.py   first.")
        return
    common = dc.intersection_nights(W, P)
    lstm_nights = sorted(set(W["nkeys"].tolist())); lstm_set = set(lstm_nights)
    rf_nights = sorted(P.index.tolist())
    union = sorted(set(lstm_nights) | set(rf_nights))
    if min(len(lstm_nights), len(rf_nights)) < MIN_NIGHTS:
        raise SystemExit(f"Only {len(lstm_nights)} LSTM / {len(rf_nights)} RF usable nights; "
                         f"the 4-fold walk-forward evaluation needs at least {MIN_NIGHTS}.")
    pred_steps = W["pred_steps"]
    leads = (np.arange(pred_steps) + 1) * STEP_MIN
    sl = leads <= SELECT_LEAD_MIN
    print(f"Loaded cache: LSTM {len(W['X'])} windows / {meta['n_lstm_nights']} nights "
          f"| RF {meta['n_rf_nights']} | intersection {len(common)} | union {len(union)}")
    print(f"  r0 edges {meta['bin_edges']} | dir dist {meta['dir_dist']}")

    folds = night_folds(union)          # common calendar cuts for both tools
    ARMS = ["persistence", "climatology", "LSTM"]
    f_mae = {a: [] for a in ARMS}; f_rho = {a: [] for a in ARMS}
    f_rel = {a: [] for a in ARMS}; f_n = []
    band_agg = {"cov": [], "below": [], "width": [], "alpha": []}
    example = None
    strat = {a: [[[] for _ in range(pred_steps)] for _ in range(len(CLASS_NAMES))] for a in ARMS}
    cards = []; rf_rows = []; fold_counts = []

    for k, (tr_nights, te_nights) in enumerate(folds):
        print(f"\n=== FOLD {k} ===")
        tr_lstm = [n for n in tr_nights if n in lstm_set]
        te_lstm = [n for n in te_nights if n in lstm_set]
        n_val = max(5, int(VAL_NIGHT_FRAC * len(tr_lstm)))
        tr_in_n, val_n = tr_lstm[:-n_val], tr_lstm[-n_val:]
        tr_idx = idx_for(W["nkeys"], tr_in_n)
        val_idx = idx_for(W["nkeys"], val_n)
        trfull_idx = idx_for(W["nkeys"], tr_lstm)
        te_idx = idx_for(W["nkeys"], te_lstm)
        print(f"  LSTM windows: train {len(tr_idx)} val {len(val_idx)} test {len(te_idx)}")

        # Climatology for the LSTM INPUT features is fit on the model-fitting nights
        # ONLY (inner train = training block minus validation), and the same clim is
        # applied to train/val/test feature construction. This keeps the validation
        # signal (early stopping + band calibration) independent of the validation
        # targets and avoids any train/test feature mismatch. The standalone
        # climatology BASELINE instead uses the FULL training block (train+val, test
        # excluded), which is the fairest reference baseline. Test nights never enter
        # either climatology.
        clim_feat = climatology(W["Yd"][tr_idx], W["doy"][tr_idx], W["doy"])
        clim_base = climatology(W["Yd"][trfull_idx], W["doy"][trfull_idx], W["doy"])
        fold_dir = os.path.join(out_dir, "models", f"fold_{k}")
        os.makedirs(fold_dir, exist_ok=True)
        q_val, q_te = run_lstm(W, tr_idx, val_idx, te_idx, clim_feat, save_dir=fold_dir)
        lstm_val, lstm_te = q_val[:, :, 1], q_te[:, :, 1]        # p50 = trajectory
        y0val = W["y0"][val_idx]; y0te = W["y0"][te_idx]
        true_val = y0val[:, None] + W["Yd"][val_idx]
        true_te = y0te[:, None] + W["Yd"][te_idx]
        clim_te = y0te[:, None] + clim_base[te_idx]
        clim_val = y0val[:, None] + clim_base[val_idx]
        persist_te = np.repeat(y0te[:, None], pred_steps, axis=1)

        # calibrated band around the DEPLOYED p50: fit the per-lead width factor
        # alpha (>= 1, may only widen) on validation, then apply it to test
        alphas = fit_alphas(true_val, q_val[:, :, 0], lstm_val, q_val[:, :, 2])
        lo_te = lstm_te - alphas[None, :] * (lstm_te - q_te[:, :, 0])
        hi_te = lstm_te + alphas[None, :] * (q_te[:, :, 2] - lstm_te)

        # export everything inference needs besides the weights: band factors and the
        # LSTM-input climatology table (the same one used to build clim_feat above)
        cb, cc, cgm = climatology_table(W["Yd"][tr_idx], W["doy"][tr_idx])
        np.savez(os.path.join(fold_dir, "lstm_aux.npz"), alphas=alphas,
                 clim_buckets=cb, clim_curves=cc, clim_global=cgm,
                 doy_bucket_days=dc.DOY_BUCKET_DAYS, quantiles=QUANTILES,
                 leads_min=leads)
        with open(os.path.join(fold_dir, "manifest.json"), "w") as fh:
            json.dump({
                "fold": k, "n_train_nights": len(tr_in_n), "n_val_nights": len(val_n),
                "n_test_nights_lstm": len(te_lstm),
                "last_train_night": str(tr_nights[-1]),
                "seeds": SEEDS, "lstm_cfg": LSTM_CFG,
                "lstm_input_channels": ["r0_history_cm", "nb (causal neighbour median)",
                                        "clim_mean", "clim_last", "hours_since_sunset"],
                "lstm_output": "delta quantiles (p10,p50,p90) per lead; add anchor r0 (y0)",
                "ensemble": "mean of seed outputs; band = p50 -/+ alpha*(p50-p10, p90-p50)",
                "rebuild": "m = lstm_build(hist_steps, n_features, pred_steps, seed); "
                           "m.load_weights('lstm_seed<seed>.weights.h5')",
                "rf_features": list(DIR_FEATS), "rf_classes": list(DIR_NAMES),
                "step_min": STEP_MIN, "bin_edges": meta["bin_edges"],
            }, fh, indent=2, default=str)
        cov_te, below_te, width_te = coverage_lead(true_te, lo_te, hi_te)
        band_agg["cov"].append(cov_te); band_agg["below"].append(below_te)
        band_agg["width"].append(width_te); band_agg["alpha"].append(alphas)
        print(f"  band: coverage<=3h {np.nanmean(cov_te[sl]):.3f} "
              f"(nominal {NOMINAL}) | alpha mean {np.mean(alphas):.2f}")

        preds = {"persistence": persist_te, "climatology": clim_te,
                 "LSTM": lstm_te}

        true_class = np.full(true_te.shape, -1, int)
        fin = np.isfinite(true_te); true_class[fin] = bin_r0(true_te[fin]).astype(int)
        for a in ARMS:
            f_mae[a].append(mae_lead(true_te, preds[a]))
            f_rho[a].append(rho_lead(true_te, preds[a]))
            f_rel[a].append(relerr_lead(true_te, preds[a]))
            err = np.abs(true_te - preds[a])
            for c in range(len(CLASS_NAMES)):
                cm = (true_class == c) & fin
                for j in range(pred_steps):
                    v = err[cm[:, j], j]
                    if len(v):
                        strat[a][c][j].extend(v.tolist())
        f_n.append(len(te_idx))

        # RF directional
        tr_P = P.loc[P.index.isin(tr_nights)]; te_P = P.loc[P.index.isin(te_nights)]
        fold_counts.append({"fold": k, "lstm_train": len(tr_in_n), "lstm_val": len(val_n),
                            "lstm_test": len(te_lstm), "lstm_test_windows": int(len(te_idx)),
                            "rf_train": int(len(tr_P)), "rf_test": int(len(te_P)),
                            "first_test_night": str(te_nights[0]),
                            "last_test_night": str(te_nights[-1])})
        rf = RandomForestClassifier(n_estimators=RF_TREES, class_weight="balanced",
                                    random_state=42, n_jobs=-1)
        rf.fit(tr_P[DIR_FEATS].to_numpy(float), tr_P["dir_class"].to_numpy(int))
        joblib.dump(rf, os.path.join(fold_dir, "rf_directional.joblib"), compress=3)
        if len(te_P):
            cls = rf.predict(te_P[DIR_FEATS].to_numpy(float))
            prob = rf.predict_proba(te_P[DIR_FEATS].to_numpy(float))
            rf_cls = dict(zip(te_P.index, cls)); rf_prob = dict(zip(te_P.index, prob))
        else:
            rf_cls, rf_prob = {}, {}
        for nk in te_P.index:                  # RF scored on ALL its test nights
            rf_rows.append({"fold": k, "nkey": nk, "rf_dir": int(rf_cls[nk]),
                            "true_dir": int(P.loc[nk, "dir_class"])})

        te_nk = W["nkeys"][te_idx]
        if example is None:                    # first test night with rich targets
            for nk in te_nights:
                wsel = np.where(te_nk == nk)[0]
                if len(wsel) and np.isfinite(true_te[wsel[0]]).sum() >= 24:
                    wi = wsel[0]
                    example = pd.DataFrame({
                        "lead_min": leads, "lo": lo_te[wi], "p50": lstm_te[wi],
                        "hi": hi_te[wi], "observed": true_te[wi],
                        "anchor": float(y0te[wi]), "nkey": nk})
                    break
        for nk in te_nights:
            wsel = np.where(te_nk == nk)[0]
            if len(wsel) == 0 or nk not in P.index:
                continue
            wi = wsel[0]
            traj = lstm_te[wi]
            traj_lo = lo_te[wi]; traj_hi = hi_te[wi]
            hist_class = int(P.loc[nk, "hist_class"])
            lstm_rest_med = float(np.nanmedian(traj))
            lstm_rest_class = bin_r0_scalar(lstm_rest_med)
            if not np.isfinite(lstm_rest_class):
                lstm_rest_class = hist_class
            lstm_dir = int(np.sign(lstm_rest_class - hist_class) + 1)
            rf_c = int(rf_cls.get(nk, 1)); rf_p = rf_prob.get(nk, np.array([0., 1., 0.]))
            cards.append({
                "fold": k, "nkey": nk, "anchor_r0": float(y0te[wi]),
                "hist_med": float(P.loc[nk, "hist_med"]),
                "traj_rest_median": lstm_rest_med,
                "traj_rest_p10": float(np.nanmedian(traj_lo)),
                "traj_rest_p90": float(np.nanmedian(traj_hi)),
                "lstm_dir": lstm_dir, "rf_dir": rf_c,
                "true_dir": int(P.loc[nk, "dir_class"]),
                "agree": int(lstm_dir == rf_c),
                "rf_p_degrade": float(rf_p[0]), "rf_p_stable": float(rf_p[1]),
                "rf_p_improve": float(rf_p[2]),
                "true_rest_median": float(P.loc[nk, "rest_med"]),
            })
        print(f"  cards so far: {len(cards)}")

    # ---- aggregate forecast-level ----
    def wmean(curves, ns):
        c = np.array(curves); n = np.array(ns, float)
        num = np.nansum(c * n[:, None], 0)
        den = np.nansum(np.where(np.isfinite(c), n[:, None], 0.0), 0)
        return num / np.maximum(den, 1e-9)
    mae_c = {a: wmean(f_mae[a], f_n) for a in ARMS}
    rho_c = {a: np.nanmean(np.array(f_rho[a]), 0) for a in ARMS}
    rel_c = {a: wmean(f_rel[a], f_n) for a in ARMS}
    strat_m = {}
    for a in ARMS:
        mat = np.full((len(CLASS_NAMES), pred_steps), np.nan)
        for c in range(len(CLASS_NAMES)):
            for j in range(pred_steps):
                v = strat[a][c][j]
                if len(v) >= 25:
                    mat[c, j] = float(np.mean(v))
        strat_m[a] = mat

    pd.DataFrame({"lead_min": leads,
                  **{f"mae_{a}": mae_c[a] for a in ARMS},
                  **{f"relerr_{a}": rel_c[a] for a in ARMS},
                  **{f"rho_{a}": rho_c[a] for a in ARMS}}).to_csv(
        os.path.join(out_dir, "orch_forecast_vs_lead.csv"), index=False)
    cov_c = wmean(band_agg["cov"], f_n)
    below_c = wmean(band_agg["below"], f_n)
    width_c = wmean(band_agg["width"], f_n)
    pd.DataFrame({"lead_min": leads, "coverage": cov_c,
                  "below_p10": below_c, "width_cm": width_c}).to_csv(
        os.path.join(out_dir, "orch_band_vs_lead.csv"), index=False)

    # per-fold curves: fold-to-fold spread is the honest robustness signal,
    # since windows within a night are autocorrelated
    prows = []
    for k in range(len(folds)):
        for j in range(pred_steps):
            for a in ARMS:
                prows.append({"fold": k, "lead_min": int(leads[j]), "arm": a,
                              "mae": float(f_mae[a][k][j]),
                              "relerr": float(f_rel[a][k][j]),
                              "n_test_windows": int(f_n[k])})
    pd.DataFrame(prows).to_csv(os.path.join(out_dir, "orch_perfold_vs_lead.csv"),
                               index=False)
    srows = []
    for a in ARMS:
        for c, cn in enumerate(CLASS_NAMES):
            for j in range(pred_steps):
                srows.append({"arm": a, "class": cn, "lead_min": int(leads[j]),
                              "mae": (float(strat_m[a][c, j])
                                      if np.isfinite(strat_m[a][c, j]) else None)})
    pd.DataFrame(srows).to_csv(os.path.join(out_dir, "orch_stratified.csv"), index=False)

    # ---- directional ----
    if example is not None:
        example.to_csv(os.path.join(out_dir, "orch_example_night.csv"), index=False)
    C = pd.DataFrame(cards); C.to_csv(os.path.join(out_dir, "orch_cards.csv"), index=False)
    yt = C["true_dir"].to_numpy(int)
    RFall = pd.DataFrame(rf_rows)
    RFall.to_csv(os.path.join(out_dir, "orch_rf_all.csv"), index=False)
    pd.DataFrame(fold_counts).to_csv(os.path.join(out_dir, "orch_folds.csv"), index=False)

    def metrics_for(pred, yt=yt):
        pred = np.asarray(pred, int)
        rep = classification_report(yt, pred, labels=[0, 1, 2], target_names=DIR_NAMES,
                                    output_dict=True, zero_division=0)
        return {"macroF1": f1_score(yt, pred, average="macro", labels=[0,1,2], zero_division=0),
                "accuracy": accuracy_score(yt, pred),
                "DEGRADE_recall": rep["DEGRADE"]["recall"],
                "STABLE_recall": rep["STABLE"]["recall"],
                "IMPROVE_recall": rep["IMPROVE"]["recall"]}
    dir_rows = []
    for name, pred in [("always-STABLE", np.full(len(C), 1)),
                       ("LSTM (level)", C["lstm_dir"].to_numpy(int)),
                       ("RF", C["rf_dir"].to_numpy(int))]:
        m = metrics_for(pred); m["model"] = name; m["population"] = "cards"
        m["n"] = int(len(C)); dir_rows.append(m)
    yt_all = RFall["true_dir"].to_numpy(int)
    for name, pred in [("always-STABLE", np.full(len(RFall), 1)),
                       ("RF", RFall["rf_dir"].to_numpy(int))]:
        m = metrics_for(pred, yt_all); m["model"] = name; m["population"] = "all_rf"
        m["n"] = int(len(RFall)); dir_rows.append(m)
    conf = pd.crosstab(pd.Series(yt_all, name="true"),
                       pd.Series(RFall["rf_dir"].to_numpy(int), name="pred"))
    conf.to_csv(os.path.join(out_dir, "orch_rf_confusion_all.csv"))
    pd.DataFrame(dir_rows)[["model", "population", "n", "macroF1", "accuracy", "DEGRADE_recall",
                            "STABLE_recall", "IMPROVE_recall"]].to_csv(
        os.path.join(out_dir, "orch_directional.csv"), index=False)

    # ---- agreement gate + permutation ----
    agree = C["agree"].to_numpy(bool); rf_ok = (C["rf_dir"].to_numpy(int) == yt)
    acc_agree = float(rf_ok[agree].mean()) if agree.any() else np.nan
    acc_dis = float(rf_ok[~agree].mean()) if (~agree).any() else np.nan
    gap = acc_agree - acc_dis
    rng = np.random.default_rng(0); null = np.empty(N_PERM); na = int(agree.sum())
    for i in range(N_PERM):
        perm = rng.permutation(len(C))
        null[i] = rf_ok[perm[:na]].mean() - rf_ok[perm[na:]].mean()
    perm_p = float((null >= gap).mean())
    pd.DataFrame([{"agreement_rate": float(agree.mean()), "rf_acc_when_agree": acc_agree,
                   "rf_acc_when_disagree": acc_dis, "gap": gap, "perm_p": perm_p}]).to_csv(
        os.path.join(out_dir, "orch_agreement.csv"), index=False)

    p3 = float(np.nanmean(mae_c["persistence"][sl]))
    c3 = float(np.nanmean(mae_c["climatology"][sl]))
    l3 = float(np.nanmean(mae_c["LSTM"][sl]))
    gain_pers = 100.0 * (p3 - l3) / p3
    gain_clim = 100.0 * (c3 - l3) / c3
    summary = {
        "deployed_arm": "LSTM quantile p50",
        "gain_vs_persistence_pct_le3h": gain_pers,
        "gain_vs_climatology_pct_le3h": gain_clim,
        "bin_edges": meta["bin_edges"], "n_intersection_nights": len(common),
        "n_lstm_nights": len(lstm_nights), "n_rf_nights": len(rf_nights),
        "n_union_nights": len(union),
        "n_decision_nights": int(len(C)), "n_rf_test_nights": int(len(RFall)),
        "folds": fold_counts,
        "forecast": {a: {"mae_le3h": float(np.nanmean(mae_c[a][sl])),
                         "mae_all": float(np.nanmean(mae_c[a])),
                         "relerr_le3h": float(np.nanmean(rel_c[a][sl])),
                         "rho_le3h": float(np.nanmean(rho_c[a][sl]))} for a in ARMS},
        "band_coverage_le3h": float(np.nanmean(cov_c[sl])),
        "band_coverage_all": float(np.nanmean(cov_c)),
        "p10_reliability_all": float(1.0 - np.nanmean(below_c)),
        "band_width_all_cm": float(np.nanmean(width_c)),
        "directional": dir_rows, "agreement_rate": float(agree.mean()),
        "rf_acc_when_agree": acc_agree, "rf_acc_when_disagree": acc_dis,
        "agreement_gap": gap, "agreement_perm_p": perm_p,
        "test_dir_dist": {DIR_NAMES[i]: int((yt == i).sum()) for i in range(3)},
        "rf_test_dir_dist": {DIR_NAMES[i]: int((yt_all == i).sum()) for i in range(3)},
    }
    with open(os.path.join(out_dir, "orch_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)

    # ---- figures ----
    COL = {"persistence": "#888", "climatology": "#a98", "LSTM": "#27ae60"}
    STY = {"persistence": "--", "climatology": ":"}
    for curves, ylab, fname, title in [
        (mae_c, "masked MAE r0 (cm)", "orch_forecast.png", "TOOL 1: trajectory cm-MAE vs lead"),
        (rel_c, "median |pred-true|/true", "orch_relerr.png", "TOOL 1: relative error vs lead")]:
        fig, ax = plt.subplots(figsize=(9, 5.5))
        for a in ARMS:
            ax.plot(leads, curves[a], STY.get(a, "-"), color=COL[a],
                    lw=2 if a not in STY else 1.5, label=a)
        ax.set_xlabel("Lead (min)"); ax.set_ylabel(ylab)
        ax.set_title(f"{title} ({len(lstm_nights)} nights)")
        ax.legend(); ax.grid(ls="--", alpha=0.4); plt.tight_layout()
        plt.savefig(os.path.join(out_dir, fname), dpi=200, bbox_inches="tight"); plt.close()

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(leads, cov_c, "-", color="#27ae60", lw=2, label="empirical coverage")
    ax.axhline(NOMINAL, color="#333", ls="--", lw=1.2, label=f"nominal {NOMINAL:.0%}")
    ax.set_xlabel("Lead (min)"); ax.set_ylabel("coverage of calibrated 80% band")
    ax.set_ylim(0.4, 1.0)
    ax.set_title("TOOL 1: uncertainty-band coverage (calibrated, alpha>=1)")
    ax.legend(); ax.grid(ls="--", alpha=0.4); plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "orch_coverage.png"), dpi=200,
                bbox_inches="tight"); plt.close()

    fig, ax = plt.subplots(figsize=(8, 5))
    dplot = [d for d in dir_rows if d["population"] == "cards"]
    names = [d["model"] for d in dplot]; x = np.arange(len(names))
    ax.bar(x - 0.2, [d["macroF1"] for d in dplot], 0.4, color="#3b6fb0", label="macro-F1")
    ax.bar(x + 0.2, [d["DEGRADE_recall"] for d in dplot], 0.4, color="#d1722f",
           label="DEGRADE recall")
    ax.set_xticks(x); ax.set_xticklabels(names); ax.set_ylim(0, 1); ax.set_ylabel("score")
    ax.set_title(f"TOOL 2: directional (RF) ({len(C)} nights)")
    ax.legend(); ax.grid(ls="--", alpha=0.4, axis="y"); plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "orch_directional.png"), dpi=200, bbox_inches="tight"); plt.close()

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.bar([f"agree\n({100*agree.mean():.0f}% of nights)", "disagree"],
           [acc_agree, acc_dis], color=["#27ae60", "#c0392b"], alpha=0.8)
    ax.axhline(float(rf_ok.mean()), color="#333", ls="--", lw=1,
               label=f"RF overall {rf_ok.mean():.2f}")
    ax.set_ylim(0, 1); ax.set_ylabel("RF directional accuracy")
    ax.set_title(f"AGGREGATION: agreement gate\ngap {gap:+.2f} (perm p={perm_p:.3f})")
    for i, v in enumerate([acc_agree, acc_dis]):
        ax.text(i, v + 0.02, f"{v:.2f}", ha="center")
    ax.legend(); plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "orch_agreement.png"), dpi=200, bbox_inches="tight"); plt.close()

    if len(C) >= 6:
        ex = C.sample(6, random_state=0).reset_index(drop=True)
        fig, axes = plt.subplots(2, 3, figsize=(15, 8))
        for ax, (_, r) in zip(axes.ravel(), ex.iterrows()):
            ax.bar([0, 1, 2], [r["rf_p_degrade"], r["rf_p_stable"], r["rf_p_improve"]],
                   color=["#c0392b", "#888", "#27ae60"], alpha=0.6)
            ax.set_xticks([0, 1, 2]); ax.set_xticklabels(DIR_NAMES, fontsize=7); ax.set_ylim(0, 1)
            verdict = "AGREE (high conf)" if r["agree"] else "disagree (low conf)"
            ax.set_title(f"{r['nkey']}  hist {r['hist_med']:.1f}cm\n"
                         f"traj rest {r['traj_rest_median']:.1f}cm ({DIR_NAMES[int(r['lstm_dir'])]}) | "
                         f"RF {DIR_NAMES[int(r['rf_dir'])]}\n{verdict} | truth "
                         f"{DIR_NAMES[int(r['true_dir'])]}", fontsize=8)
        fig.suptitle("Night-level product cards: trajectory + RF direction + agreement", y=1.01)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "orch_cards.png"), dpi=200, bbox_inches="tight"); plt.close()

    print("\n" + "=" * 80)
    print("ORCHESTRATOR — two-tool night-level forecast")
    print("=" * 80)
    print(f"  r0 bins {meta['bin_edges']} | LSTM nights {len(lstm_nights)} | RF nights "
          f"{len(rf_nights)} | union {len(union)} | decision nights {len(C)} | "
          f"RF test nights {len(RFall)}")
    for fc in fold_counts:
        print(f"    fold {fc['fold']}: LSTM train/val/test {fc['lstm_train']}/{fc['lstm_val']}/"
              f"{fc['lstm_test']} ({fc['lstm_test_windows']} win) | RF train/test "
              f"{fc['rf_train']}/{fc['rf_test']} | test {fc['first_test_night']}..{fc['last_test_night']}")
    print(f"  test dir dist: {summary['test_dir_dist']}")
    print(f"\n  TOOL 1 QUANTITATIVE  [LSTM p50]"
          f"  (cm-MAE <=3h | all | relerr<=3h | rho<=3h):")
    for a in ARMS:
        s = summary["forecast"][a]
        print(f"    {a:<12} {s['mae_le3h']:.3f} | {s['mae_all']:.3f} | "
              f"{s['relerr_le3h']:.3f} | {s['rho_le3h']:.3f}")
    print(f"    -> LSTM beats persistence by {gain_pers:.1f}% and "
          f"climatology by {gain_clim:.1f}% (<=3h)")
    print(f"  band: coverage<=3h {np.nanmean(cov_c[sl]):.3f} all "
          f"{np.nanmean(cov_c):.3f} (nominal {NOMINAL}) | p10 reliability "
          f"{1.0-np.nanmean(below_c):.3f} | width {np.nanmean(width_c):.2f} cm")
    print(f"\n  TOOL 2 DIRECTIONAL (macro-F1 | acc | DEGRADE recall):")
    for d in dir_rows:
        print(f"    {d['model']:<16} [{d['population']:<6} n={d['n']}] {d['macroF1']:.3f} | {d['accuracy']:.3f} | "
              f"{d['DEGRADE_recall']:.3f}")
    print(f"\n  AGGREGATION (agreement gate):")
    print(f"    agree {100*agree.mean():.0f}% of nights | RF acc agree {acc_agree:.3f} "
          f"vs disagree {acc_dis:.3f} | gap {gap:+.3f} (perm p={perm_p:.3f})")
    print(f"\n  saved to {out_dir}/")
    print(f"  models -> {out_dir}/models/fold_<k>/  (lstm_seed*.weights.h5, "
          "lstm_norm.npz, lstm_aux.npz, rf_directional.joblib, manifest.json)")


if __name__ == "__main__":
    main()
