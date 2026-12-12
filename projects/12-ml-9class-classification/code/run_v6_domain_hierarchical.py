import argparse
import gc
import importlib.util
import json
import os
import platform
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs_v6_domain_hierarchical"
CACHE = OUT / "cache"
OOF_DIR = OUT / "oof"
TEST_DIR = OUT / "test_proba"
LOG_DIR = OUT / "logs"
SUB_DIR = OUT / "submissions"
READONLY_DIRS = ["outputs_v2", "outputs_v4_090_attack", "outputs_v5_090_light"]

N_CLASSES = 9
N_TRAIN = 10000
N_TEST = 3590
N_FEATURES = 2048
FOLDS = 5
SEED = 42
EPS = 1e-8

V4_OOF = ROOT / "outputs_v4_090_attack" / "oof" / "stacking_lgbm_all_oof.npy"
V4_TEST = ROOT / "outputs_v4_090_attack" / "test_proba" / "stacking_lgbm_all_oof.npy"
V5_OOF = ROOT / "outputs_v5_090_light" / "oof" / "stack_specialist_v5.npy"
V5_TEST = ROOT / "outputs_v5_090_light" / "test_proba" / "stack_specialist_v5.npy"


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def log(msg):
    print(f"[{now()}] {msg}", flush=True)


def json_default(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {obj.__class__.__name__} is not JSON serializable")


def ensure_dirs():
    for d in [OUT, CACHE, OOF_DIR, TEST_DIR, LOG_DIR, SUB_DIR]:
        d.mkdir(parents=True, exist_ok=True)


def module_available(name):
    return importlib.util.find_spec(name) is not None


def env_info():
    info = {
        "python": sys.version.replace("\n", " "),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "lightgbm_installed": module_available("lightgbm"),
        "xgboost_installed": module_available("xgboost"),
        "catboost_installed": module_available("catboost"),
    }
    try:
        import psutil

        vm = psutil.virtual_memory()
        info["memory_total_gb"] = round(vm.total / (1024**3), 3)
        info["memory_available_gb"] = round(vm.available / (1024**3), 3)
    except Exception as exc:
        info["memory_total_gb"] = None
        info["memory_available_gb"] = None
        info["memory_probe_error"] = repr(exc)
    return info


def load_raw():
    train = pd.read_csv(ROOT / "train.csv")
    test = pd.read_csv(ROOT / "test.csv")
    y = train["class_idx"].to_numpy(np.int64)
    x = train.drop(columns=["class_idx"]).to_numpy(np.float32)
    xt = test.to_numpy(np.float32)
    return x, y, xt


def load_y():
    return pd.read_csv(ROOT / "train.csv", usecols=["class_idx"])["class_idx"].to_numpy(np.int64)


def row_z(x):
    x = x.astype(np.float32, copy=False)
    return ((x - x.mean(axis=1, keepdims=True)) / (x.std(axis=1, keepdims=True) + EPS)).astype(np.float32)


def stats_block(a, prefix):
    return [
        (f"{prefix}_mean", a.mean(axis=1)),
        (f"{prefix}_std", a.std(axis=1)),
        (f"{prefix}_min", a.min(axis=1)),
        (f"{prefix}_max", a.max(axis=1)),
        (f"{prefix}_q05", np.percentile(a, 5, axis=1)),
        (f"{prefix}_q25", np.percentile(a, 25, axis=1)),
        (f"{prefix}_q50", np.percentile(a, 50, axis=1)),
        (f"{prefix}_q75", np.percentile(a, 75, axis=1)),
        (f"{prefix}_q95", np.percentile(a, 95, axis=1)),
    ]


def autocorr_features(x, lags, prefix):
    xz = row_z(x)
    out = []
    for lag in lags:
        a = xz[:, :-lag]
        b = xz[:, lag:]
        out.append((f"{prefix}_autocorr_lag{lag}", (a * b).mean(axis=1)))
    return out


def segment_features(x, segments, prefix):
    out = []
    for seg in segments:
        reshaped = x[:, : (x.shape[1] // seg) * seg].reshape(x.shape[0], seg, -1)
        out.append((f"{prefix}_seg{seg}_mean_mean", reshaped.mean(axis=2).mean(axis=1)))
        out.append((f"{prefix}_seg{seg}_mean_std", reshaped.mean(axis=2).std(axis=1)))
        out.append((f"{prefix}_seg{seg}_std_mean", reshaped.std(axis=2).mean(axis=1)))
        out.append((f"{prefix}_seg{seg}_std_std", reshaped.std(axis=2).std(axis=1)))
    return out


def fft_features(x, prefix, ratios=True, absolute=True):
    mag = np.abs(np.fft.rfft(x, axis=1)).astype(np.float32)
    power = mag * mag
    bands = [(1, 8), (8, 32), (32, 128), (128, 512), (512, power.shape[1])]
    total = power[:, 1:].sum(axis=1) + EPS
    out = []
    for i, (lo, hi) in enumerate(bands):
        hi = min(hi, power.shape[1])
        val = power[:, lo:hi].sum(axis=1)
        if absolute:
            out.append((f"{prefix}_fft_band{i}_power", val))
        if ratios:
            out.append((f"{prefix}_fft_band{i}_ratio", val / total))
    if absolute:
        out.extend(stats_block(mag[:, 1:], f"{prefix}_fftmag"))
    p = power[:, 1:] / total[:, None]
    entropy = -(p * np.log(p + EPS)).sum(axis=1) / np.log(p.shape[1])
    freqs = np.arange(1, power.shape[1], dtype=np.float32)
    centroid = (p * freqs[None, :]).sum(axis=1) / freqs.max()
    out.append((f"{prefix}_spectral_entropy", entropy))
    out.append((f"{prefix}_spectral_centroid", centroid))
    return out


def trend_features(x, prefix):
    t = np.linspace(-1.0, 1.0, x.shape[1], dtype=np.float32)
    t = t / np.sqrt((t * t).sum())
    centered = x - x.mean(axis=1, keepdims=True)
    return [(f"{prefix}_trend", centered.dot(t))]


def build_compact_features(x, mode="domain"):
    cols = []
    vals = []

    def add(items):
        for name, arr in items:
            cols.append(name)
            vals.append(np.asarray(arr, dtype=np.float32))

    if mode in ("domain", "scale", "full"):
        add([
            ("raw_mean", x.mean(axis=1)),
            ("raw_std", x.std(axis=1)),
            ("raw_min", x.min(axis=1)),
            ("raw_max", x.max(axis=1)),
            ("raw_l2", np.linalg.norm(x, axis=1)),
        ])
        add(stats_block(x, "raw"))
        add(fft_features(x, "raw", ratios=(mode != "scale"), absolute=True))

    if mode in ("domain", "shape", "full"):
        z = row_z(x)
        add(stats_block(z, "z"))
        add(segment_features(z, [4, 8, 16, 32], "z"))
        for k in [1, 2, 4, 8]:
            d = np.diff(z, n=1, axis=1) if k == 1 else z[:, k:] - z[:, :-k]
            add(stats_block(d, f"diff{k}"))
        add(fft_features(z, "z", ratios=True, absolute=False))
        add(autocorr_features(z, [1, 2, 4, 8, 16, 32, 64, 128], "z"))
        add(trend_features(z, "z"))

    feat = np.column_stack(vals).astype(np.float32)
    return feat, cols


def cached_compact(x_train=None, x_test=None, mode="domain"):
    xp = CACHE / f"{mode}_features_train.npy"
    tp = CACHE / f"{mode}_features_test.npy"
    cp = CACHE / f"{mode}_feature_names.json"
    if xp.exists() and tp.exists() and cp.exists():
        return np.load(xp), np.load(tp), json.loads(cp.read_text(encoding="utf-8"))
    if x_train is None or x_test is None:
        x_train, _, x_test = load_raw()
    all_x = np.vstack([x_train, x_test]).astype(np.float32)
    feat, cols = build_compact_features(all_x, mode=mode)
    xf = feat[: len(x_train)]
    xt = feat[len(x_train) :]
    np.save(xp, xf.astype(np.float32))
    np.save(tp, xt.astype(np.float32))
    cp.write_text(json.dumps(cols, ensure_ascii=False, indent=2), encoding="utf-8")
    return xf, xt, cols


def make_domain_model(random_state):
    if module_available("lightgbm"):
        from lightgbm import LGBMClassifier

        return LGBMClassifier(
            objective="binary",
            n_estimators=450,
            learning_rate=0.035,
            num_leaves=31,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=random_state,
            n_jobs=min(4, os.cpu_count() or 2),
            verbosity=-1,
        )
    return HistGradientBoostingClassifier(
        max_iter=250,
        learning_rate=0.045,
        l2_regularization=0.05,
        random_state=random_state,
    )


def get_importance(model, names):
    if hasattr(model, "feature_importances_"):
        imp = np.asarray(model.feature_importances_, dtype=np.float64)
    else:
        imp = np.zeros(len(names), dtype=np.float64)
    return pd.DataFrame({"feature": names, "importance": imp}).sort_values("importance", ascending=False)


def adversarial_validation(smoke=False):
    score_train_p = CACHE / "domain_score_train_cv2.npy"
    score_test_p = CACHE / "domain_score_test_cv2.npy"
    result_p = OUT / "adversarial_validation_results.csv"
    imp_p = OUT / "adversarial_feature_importance.csv"
    if score_train_p.exists() and score_test_p.exists() and result_p.exists() and imp_p.exists():
        return np.load(score_train_p), np.load(score_test_p), pd.read_csv(result_p), pd.read_csv(imp_p)

    x, y, xt = load_raw()
    if smoke:
        x_dom = np.vstack([x[:1000], xt[:1000]])
        d_y = np.r_[np.zeros(1000, dtype=np.int64), np.ones(1000, dtype=np.int64)]
        feat, names = build_compact_features(x_dom, mode="domain")
        train_n = 1000
        test_n = 1000
    else:
        xf, xtf, names = cached_compact(x, xt, mode="domain")
        feat = np.vstack([xf, xtf])
        d_y = np.r_[np.zeros(len(xf), dtype=np.int64), np.ones(len(xtf), dtype=np.int64)]
        train_n = len(xf)
        test_n = len(xtf)

    oof = np.zeros(len(feat), dtype=np.float32)
    folds = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    rows = []
    imps = []
    for fold, (tr, va) in enumerate(folds.split(feat, d_y), 1):
        model = make_domain_model(SEED + fold)
        model.fit(feat[tr], d_y[tr])
        pred = model.predict_proba(feat[va])[:, 1].astype(np.float32)
        oof[va] = pred
        fold_auc = roc_auc_score(d_y[va], pred)
        rows.append({"fold": fold, "auc": fold_auc, "model": model.__class__.__name__})
        fi = get_importance(model, names)
        fi["fold"] = fold
        imps.append(fi)
        log(f"domain fold {fold} AUC={fold_auc:.5f}")

    auc = roc_auc_score(d_y, oof)
    domain_train = oof[:train_n]
    domain_test = oof[train_n:]
    if not smoke:
        np.save(score_train_p, domain_train.astype(np.float32))
        np.save(score_test_p, domain_test.astype(np.float32))
        np.save(CACHE / "domain_score_train.npy", domain_train.astype(np.float32))
        np.save(CACHE / "domain_score_test.npy", domain_test.astype(np.float32))
        pd.DataFrame({"domain_score": domain_train}).to_csv(OUT / "domain_scores_train.csv", index=False)
        pd.DataFrame({"domain_score": domain_test}).to_csv(OUT / "domain_scores_test.csv", index=False)
    shift_policy = "skip_domain_core" if auc < 0.60 else ("weak_domain_weighting" if auc <= 0.75 else "full_domain_adaptation")
    rows.append({"fold": "OOF", "auc": auc, "model": rows[0]["model"], "shift_policy": shift_policy})
    res = pd.DataFrame(rows)
    imp = pd.concat(imps, ignore_index=True).groupby("feature", as_index=False)["importance"].mean()
    imp = imp.sort_values("importance", ascending=False)
    res.to_csv(result_p, index=False)
    imp.to_csv(imp_p, index=False)
    return domain_train, domain_test, res, imp


def fixed_test_like_mask(y, domain_train):
    mask_p = CACHE / "test_like_mask.npy"
    if mask_p.exists():
        return np.load(mask_p).astype(bool)
    mask = np.zeros(len(y), dtype=bool)
    for c in range(N_CLASSES):
        idx = np.where(y == c)[0]
        n_val = max(1, int(np.ceil(len(idx) * 0.20)))
        ranked = idx[np.argsort(domain_train[idx])[::-1]]
        mask[ranked[:n_val]] = True
    np.save(mask_p, mask)
    pd.DataFrame({"is_test_like": mask.astype(int)}).to_csv(OUT / "test_like_split.csv", index=False)
    return mask


def test_like_indices(y, domain_train):
    mask = fixed_test_like_mask(y, domain_train)
    return np.where(~mask)[0], np.where(mask)[0], mask


def validate_proba(path, expected_rows):
    arr = np.load(path)
    ok = arr.shape == (expected_rows, N_CLASSES)
    return arr.astype(np.float32), ok


def score_prediction(name, oof, y, test_like_mask, baseline_test_like=None, genuine_holdout_proba=None):
    pred = oof.argmax(axis=1)
    random_acc = accuracy_score(y, pred)
    test_like_acc = accuracy_score(y[test_like_mask], pred[test_like_mask])
    genuine = None
    if genuine_holdout_proba is not None:
        genuine = accuracy_score(y[test_like_mask], genuine_holdout_proba.argmax(axis=1))
    row = {
        "name": name,
        "random_oof_accuracy": random_acc,
        "test_like_accuracy": test_like_acc,
        "genuine_test_like_holdout_accuracy": genuine,
        "test_like_delta_vs_v4": None if baseline_test_like is None else test_like_acc - baseline_test_like,
        "n_test_like": int(test_like_mask.sum()),
        "risky": False,
        "status": "ok",
    }
    return row


def diagnose(smoke=False):
    ensure_dirs()
    audit()
    domain_train, domain_test, adv, imp = adversarial_validation(smoke=smoke)
    y = load_y()
    if smoke:
        y = y[: len(domain_train)]
    test_like_mask = fixed_test_like_mask(y, domain_train)
    rows = []
    v4, v4_ok = validate_proba(V4_OOF, N_TRAIN)
    v5, v5_ok = validate_proba(V5_OOF, N_TRAIN)
    if smoke:
        v4 = v4[: len(y)]
        v5 = v5[: len(y)]
    v4_row = score_prediction("v4_stacking_lgbm_all_oof", v4, y, test_like_mask)
    rows.append(v4_row)
    v5_row = score_prediction("v5_stack_specialist_v5", v5, y, test_like_mask, v4_row["test_like_accuracy"])
    rows.append(v5_row)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "test_like_validation_results.csv", index=False)

    auc = float(adv.loc[adv["fold"].astype(str) == "OOF", "auc"].iloc[0])
    policy = "skip_domain_core" if auc < 0.60 else ("weak_domain_weighting" if auc <= 0.75 else "full_domain_adaptation")
    report = {
        "stage": "diagnose",
        "adversarial_oof_auc": auc,
        "domain_strategy": policy,
        "v4_random_oof_accuracy": float(v4_row["random_oof_accuracy"]),
        "v4_test_like_accuracy": float(v4_row["test_like_accuracy"]),
        "v5_random_oof_accuracy": float(v5_row["random_oof_accuracy"]),
        "v5_test_like_accuracy": float(v5_row["test_like_accuracy"]),
        "top_domain_features": imp.head(15).to_dict(orient="records"),
        "continue_domain_adaptation": policy != "skip_domain_core",
        "note": "Domain shift usefulness still requires model/expert test-like validation.",
    }
    (OUT / "diagnose_report_v6.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    log(json.dumps(report, ensure_ascii=False, indent=2))
    return report


def audit():
    ensure_dirs()
    required = [ROOT / "train.csv", ROOT / "test.csv", V4_OOF, V4_TEST, V5_OOF, V5_TEST]
    rows = []
    for p in required:
        row = {"path": str(p.relative_to(ROOT)), "exists": p.exists(), "bytes": p.stat().st_size if p.exists() else None}
        if p.suffix == ".npy" and p.exists():
            try:
                arr = np.load(p, mmap_mode="r")
                row["shape"] = str(tuple(arr.shape))
                row["dtype"] = str(arr.dtype)
            except Exception as exc:
                row["error"] = repr(exc)
        rows.append(row)
    train_head = pd.read_csv(ROOT / "train.csv", nrows=1)
    test_head = pd.read_csv(ROOT / "test.csv", nrows=1)
    shape_rows = [
        {"path": "train.csv", "shape": f"({sum(1 for _ in open(ROOT / 'train.csv', 'r', encoding='utf-8')) - 1}, {len(train_head.columns)})"},
        {"path": "test.csv", "shape": f"({sum(1 for _ in open(ROOT / 'test.csv', 'r', encoding='utf-8')) - 1}, {len(test_head.columns)})"},
    ]
    audit_df = pd.DataFrame(rows + shape_rows)
    audit_df.to_csv(OUT / "audit_files_v6.csv", index=False)
    info = env_info()
    info["readonly_inputs"] = READONLY_DIRS
    info["estimated_times"] = {
        "audit": "<1 min",
        "diagnose": "2-8 min with LightGBM, longer with sklearn fallback",
        "models": "20-90 min depending installed boosters",
        "experts": "10-45 min",
        "blend": "2-10 min",
    }
    (OUT / "audit_environment_v6.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"audit complete: {OUT}")
    return audit_df, info


def append_model_result(row):
    path = OUT / "results_summary_v6.csv"
    df = pd.DataFrame([row])
    if path.exists():
        df.to_csv(path, mode="a", header=False, index=False)
    else:
        df.to_csv(path, index=False)


def make_multiclass_model(kind, random_state):
    if kind == "lgbm":
        if not module_available("lightgbm"):
            raise RuntimeError("lightgbm is not installed")
        from lightgbm import LGBMClassifier

        return LGBMClassifier(
            objective="multiclass",
            num_class=N_CLASSES,
            n_estimators=520,
            learning_rate=0.03,
            num_leaves=63,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=1.0,
            random_state=random_state,
            n_jobs=min(4, os.cpu_count() or 2),
            verbosity=-1,
        )
    if kind == "xgb":
        if not module_available("xgboost"):
            raise RuntimeError("xgboost is not installed")
        from xgboost import XGBClassifier

        return XGBClassifier(
            objective="multi:softprob",
            num_class=N_CLASSES,
            n_estimators=420,
            learning_rate=0.035,
            max_depth=4,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=2.0,
            random_state=random_state,
            n_jobs=min(4, os.cpu_count() or 2),
            eval_metric="mlogloss",
            tree_method="hist",
        )
    raise ValueError(kind)


def sample_weights(domain_score, idx, strength):
    if not strength:
        return None
    centered = (domain_score[idx] - np.mean(domain_score[idx])) / (np.std(domain_score[idx]) + EPS)
    return np.clip(1.0 + strength * centered, 0.5, 3.0).astype(np.float32)


def augment_raw(x, seed, copies=1):
    rng = np.random.default_rng(seed)
    out = [x]
    t = np.linspace(0, 1, x.shape[1], dtype=np.float32)
    basis = np.vstack([np.sin(2 * np.pi * t), np.cos(2 * np.pi * t), t - 0.5]).astype(np.float32)
    for _ in range(copies):
        scale = rng.normal(1.035, 0.045, size=(len(x), 1)).astype(np.float32)
        offset = rng.normal(0.015, 0.035, size=(len(x), 1)).astype(np.float32)
        coef = rng.normal(0.0, 0.025, size=(len(x), basis.shape[0])).astype(np.float32)
        drift = coef @ basis
        out.append((x * scale + offset + drift).astype(np.float32))
    return np.vstack(out).astype(np.float32)


def fit_predict_model(kind, name, feat, raw, y, feat_test, domain_score, test_like_mask, weight_strength=0.0, augment=False, smoke=False):
    oof = np.zeros((len(y), N_CLASSES), dtype=np.float32)
    test = np.zeros((len(feat_test), N_CLASSES), dtype=np.float32)
    folds = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    for fold, (tr, va) in enumerate(folds.split(feat, y), 1):
        xtr, ytr = feat[tr], y[tr]
        w = sample_weights(domain_score, tr, weight_strength)
        if augment:
            aug_raw = augment_raw(raw[tr], SEED + fold, copies=1)
            aug_feat, _ = build_compact_features(aug_raw, mode="full")
            xtr = np.vstack([xtr, aug_feat[len(tr):]]).astype(np.float32)
            ytr = np.r_[ytr, y[tr]]
            if w is not None:
                w = np.r_[w, w].astype(np.float32)
        model = make_multiclass_model(kind, SEED + fold)
        model.fit(xtr, ytr, sample_weight=w)
        oof[va] = model.predict_proba(feat[va]).astype(np.float32)
        test += model.predict_proba(feat_test).astype(np.float32) / FOLDS
        log(f"{name} random fold {fold} done")

    train_idx, hold_idx, _ = test_like_indices(y, domain_score)
    h_x, h_y = feat[train_idx], y[train_idx]
    h_w = sample_weights(domain_score, train_idx, weight_strength)
    if augment:
        aug_raw = augment_raw(raw[train_idx], SEED + 999, copies=1)
        aug_feat, _ = build_compact_features(aug_raw, mode="full")
        h_x = np.vstack([h_x, aug_feat[len(train_idx):]]).astype(np.float32)
        h_y = np.r_[h_y, y[train_idx]]
        if h_w is not None:
            h_w = np.r_[h_w, h_w].astype(np.float32)
    hold_model = make_multiclass_model(kind, SEED + 999)
    hold_model.fit(h_x, h_y, sample_weight=h_w)
    hold_proba = hold_model.predict_proba(feat[hold_idx]).astype(np.float32)

    np.save(OOF_DIR / f"{name}.npy", oof)
    np.save(TEST_DIR / f"{name}.npy", test)
    np.save(OOF_DIR / f"{name}_genuine_holdout.npy", hold_proba)
    row = score_prediction(name, oof, y, test_like_mask, genuine_holdout_proba=hold_proba)
    row.update({"family": f"shift_robust_{kind}", "weight_strength": weight_strength, "augment": augment})
    append_model_result(row)
    return oof, test, row


def run_models(smoke=False):
    ensure_dirs()
    report = json.loads((OUT / "diagnose_report_v6.json").read_text(encoding="utf-8")) if (OUT / "diagnose_report_v6.json").exists() else diagnose(smoke=smoke)
    x, y, xt = load_raw()
    xf, xtf, names = cached_compact(x, xt, mode="full")
    domain_score = np.load(CACHE / "domain_score_train.npy")
    test_like_mask = fixed_test_like_mask(y, domain_score)
    strengths = [0.0]
    if report["domain_strategy"] == "weak_domain_weighting":
        strengths += [0.15, 0.30]
    elif report["domain_strategy"] == "full_domain_adaptation":
        strengths += [0.25, 0.50, 0.80]
    if smoke:
        xf, xtf, y, domain_score, test_like_mask = xf[:1000], xtf[:300], y[:1000], domain_score[:1000], test_like_mask[:1000]
    failures = []
    jobs = []
    for kind in ["lgbm", "xgb"]:
        for s in strengths:
            jobs.append((kind, s, False))
        jobs.append((kind, 0.0, True))
        if report["domain_strategy"] != "skip_domain_core":
            jobs.append((kind, strengths[-1], True))
    for kind, s, aug in jobs:
        name = f"{kind}_compact_domainw{s:.2f}{'_aug' if aug else ''}".replace(".", "p")
        if (OOF_DIR / f"{name}.npy").exists() and (OOF_DIR / f"{name}_genuine_holdout.npy").exists():
            log(f"{name} cached")
            continue
        try:
            fit_predict_model(kind, name, xf, x, y, xtf, domain_score, test_like_mask, weight_strength=s, augment=aug, smoke=smoke)
        except Exception as exc:
            failures.append({"stage": "models", "name": name, "error": repr(exc), "traceback": traceback.format_exc()})
            log(f"{name} failed: {exc}")
    pd.DataFrame(failures).to_csv(OUT / "model_failures_v6.csv", index=False)


def make_cluster_model(kind, n_classes, random_state):
    if kind == "lgbm":
        if not module_available("lightgbm"):
            raise RuntimeError("lightgbm is not installed")
        from lightgbm import LGBMClassifier

        return LGBMClassifier(
            objective="multiclass",
            num_class=n_classes,
            n_estimators=360,
            learning_rate=0.035,
            num_leaves=31,
            subsample=0.9,
            colsample_bytree=0.9,
            reg_lambda=1.0,
            random_state=random_state,
            n_jobs=min(4, os.cpu_count() or 2),
            verbosity=-1,
        )
    if kind == "xgb":
        if not module_available("xgboost"):
            raise RuntimeError("xgboost is not installed")
        from xgboost import XGBClassifier

        return XGBClassifier(
            objective="multi:softprob",
            num_class=n_classes,
            n_estimators=260,
            learning_rate=0.04,
            max_depth=3,
            subsample=0.9,
            colsample_bytree=0.9,
            reg_lambda=2.0,
            random_state=random_state,
            n_jobs=min(4, os.cpu_count() or 2),
            eval_metric="mlogloss",
            tree_method="hist",
        )
    raise ValueError(kind)


def cluster_oof_and_holdout(kind, name, cluster, feat, y, feat_test, domain_score):
    cluster = list(cluster)
    class_to_local = {c: i for i, c in enumerate(cluster)}
    oof_cluster = np.zeros((len(y), len(cluster)), dtype=np.float32)
    test_cluster = np.zeros((len(feat_test), len(cluster)), dtype=np.float32)
    folds = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    for fold, (tr, va) in enumerate(folds.split(feat, y), 1):
        trc = tr[np.isin(y[tr], cluster)]
        if len(np.unique(y[trc])) < len(cluster):
            continue
        yy = np.array([class_to_local[int(c)] for c in y[trc]], dtype=np.int64)
        model = make_cluster_model(kind, len(cluster), SEED + fold)
        model.fit(feat[trc], yy)
        oof_cluster[va] = model.predict_proba(feat[va]).astype(np.float32)
        test_cluster += model.predict_proba(feat_test).astype(np.float32) / FOLDS
        log(f"{name} expert fold {fold} done")

    train_idx, hold_idx, _ = test_like_indices(y, domain_score)
    trc = train_idx[np.isin(y[train_idx], cluster)]
    yy = np.array([class_to_local[int(c)] for c in y[trc]], dtype=np.int64)
    hold_model = make_cluster_model(kind, len(cluster), SEED + 1777)
    hold_model.fit(feat[trc], yy)
    hold_cluster = hold_model.predict_proba(feat[hold_idx]).astype(np.float32)

    fullc = np.where(np.isin(y, cluster))[0]
    yy_full = np.array([class_to_local[int(c)] for c in y[fullc]], dtype=np.int64)
    full_model = make_cluster_model(kind, len(cluster), SEED + 1888)
    full_model.fit(feat[fullc], yy_full)
    final_test_cluster = full_model.predict_proba(feat_test).astype(np.float32)
    return oof_cluster, test_cluster, hold_cluster, final_test_cluster


def apply_cluster_expert(base, cluster_proba, cluster, topk=2, margin_threshold=0.08, alpha=0.75, rows=None):
    adjusted = base.copy()
    order = np.argsort(base, axis=1)[:, ::-1]
    margins = base[np.arange(len(base)), order[:, 0]] - base[np.arange(len(base)), order[:, 1]]
    cluster_set = set(cluster)
    if rows is None:
        rows = np.arange(len(base))
    apply_mask = np.array([set(order[i, :topk]).issubset(cluster_set) for i in range(len(base))])
    apply_mask &= margins <= margin_threshold
    loc = np.where(apply_mask)[0]
    if len(loc):
        csum = adjusted[loc][:, cluster].sum(axis=1, keepdims=True)
        csum = np.maximum(csum, 0.50)
        new_cluster = cluster_proba[loc] * csum
        adjusted[np.ix_(loc, cluster)] = (1 - alpha) * adjusted[np.ix_(loc, cluster)] + alpha * new_cluster
        adjusted = adjusted / adjusted.sum(axis=1, keepdims=True)
    return adjusted.astype(np.float32), int(len(loc))


def run_experts(smoke=False):
    ensure_dirs()
    y = load_y()
    x, _, xt = load_raw()
    feat, feat_test, _ = cached_compact(x, xt, mode="full")
    domain_score = np.load(CACHE / "domain_score_train.npy")
    _, hold_idx, test_like_mask = test_like_indices(y, domain_score)
    base, _ = validate_proba(V5_OOF, N_TRAIN)
    base_test, _ = validate_proba(V5_TEST, N_TEST)
    base_random = accuracy_score(y, base.argmax(1))
    base_hold = accuracy_score(y[test_like_mask], base.argmax(1)[test_like_mask])
    if smoke:
        feat, feat_test, y, domain_score, test_like_mask = feat[:1000], feat_test[:300], y[:1000], domain_score[:1000], test_like_mask[:1000]
        base, base_test = base[:1000], base_test[:300]
        _, hold_idx, _ = test_like_indices(y, domain_score)
    clusters = {"cluster_A": [2, 5, 7], "cluster_B": [4, 6, 8]}
    kinds = ["lgbm"] + (["xgb"] if module_available("xgboost") else [])
    rows = []
    adopted_oof = base.copy()
    adopted_test = base_test.copy()
    adopted = []
    for cname, cluster in clusters.items():
        for kind in kinds:
            ename = f"expert_{cname}_{kind}"
            try:
                c_oof, c_test_cv, c_hold, c_test_full = cluster_oof_and_holdout(kind, ename, cluster, feat, y, feat_test, domain_score)
                for topk in [2, 3]:
                    for margin in [0.03, 0.06, 0.10, 0.15, 0.25]:
                        cand_oof, n_apply = apply_cluster_expert(base, c_oof, cluster, topk=topk, margin_threshold=margin)
                        hold_base = base[hold_idx]
                        cand_hold, n_hold_apply = apply_cluster_expert(hold_base, c_hold, cluster, topk=topk, margin_threshold=margin)
                        random_acc = accuracy_score(y, cand_oof.argmax(1))
                        hold_acc = accuracy_score(y[test_like_mask], cand_hold.argmax(1))
                        accept = random_acc > base_random and hold_acc > base_hold
                        row = {
                            "name": f"{ename}_top{topk}_m{margin}",
                            "cluster": cname,
                            "model": kind,
                            "topk": topk,
                            "margin_threshold": margin,
                            "random_oof_accuracy": random_acc,
                            "genuine_test_like_holdout_accuracy": hold_acc,
                            "base_random_oof_accuracy": base_random,
                            "base_genuine_holdout_accuracy": base_hold,
                            "n_apply_random": n_apply,
                            "n_apply_holdout": n_hold_apply,
                            "adopted": accept,
                        }
                        rows.append(row)
                best = max([r for r in rows if r["cluster"] == cname and r["model"] == kind], key=lambda r: (r["adopted"], r["genuine_test_like_holdout_accuracy"], r["random_oof_accuracy"]))
                if best["adopted"]:
                    adopted_oof, _ = apply_cluster_expert(adopted_oof, c_oof, cluster, topk=best["topk"], margin_threshold=best["margin_threshold"])
                    adopted_test, _ = apply_cluster_expert(adopted_test, c_test_full, cluster, topk=best["topk"], margin_threshold=best["margin_threshold"])
                    adopted.append(best["name"])
            except Exception as exc:
                rows.append({"name": ename, "cluster": cname, "model": kind, "status": "failed", "error": repr(exc), "traceback": traceback.format_exc()})
                log(f"{ename} failed: {exc}")
    np.save(OOF_DIR / "hierarchical_cluster_experts_adopted.npy", adopted_oof.astype(np.float32))
    np.save(TEST_DIR / "hierarchical_cluster_experts_adopted.npy", adopted_test.astype(np.float32))
    final_row = score_prediction("hierarchical_cluster_experts_adopted", adopted_oof, y, test_like_mask)
    final_row.update({"adopted_experts": ";".join(adopted), "family": "hierarchical_experts"})
    append_model_result(final_row)
    pd.DataFrame(rows).to_csv(OUT / "hierarchical_expert_results.csv", index=False)
    log(f"experts done; adopted={adopted}")


def validate_submission(path):
    arr = pd.read_csv(path, header=None).iloc[:, 0].to_numpy()
    return {"file": path.name, "rows": len(arr), "cols": 1, "valid": len(arr) == N_TEST and np.isin(arr, np.arange(N_CLASSES)).all()}


def write_submission(name, proba):
    pred = np.asarray(proba).argmax(axis=1).astype(int)
    assert pred.shape == (N_TEST,), pred.shape
    assert np.isin(pred, np.arange(N_CLASSES)).all()
    path = OUT / name
    pd.DataFrame(pred).to_csv(path, header=False, index=False)
    return path


def run_blend(smoke=False):
    ensure_dirs()
    y = load_y()
    domain_score = np.load(CACHE / "domain_score_train.npy")
    test_like_mask = fixed_test_like_mask(y, domain_score)
    v4, _ = validate_proba(V4_OOF, N_TRAIN)
    v4t, _ = validate_proba(V4_TEST, N_TEST)
    v5, _ = validate_proba(V5_OOF, N_TRAIN)
    v5t, _ = validate_proba(V5_TEST, N_TEST)
    candidates = [(p.stem, np.load(p), np.load(TEST_DIR / p.name)) for p in OOF_DIR.glob("*.npy") if (TEST_DIR / p.name).exists()]
    rows = []
    subs = []
    base_oof = 0.55 * v4 + 0.45 * v5
    base_test = 0.55 * v4t + 0.45 * v5t
    rows.append(score_prediction("v6_conservative_base_v4v5", base_oof, y, test_like_mask))
    names = [
        "아직한발남았다_v6_domain_safe.csv",
        "아직한발남았다_v6_domain_attack.csv",
        "아직한발남았다_v6_hierarchical.csv",
        "아직한발남았다_v6_domain_hierarchical.csv",
        "아직한발남았다_v6_conservative_blend.csv",
    ]
    if candidates:
        best = max(candidates, key=lambda z: accuracy_score(y[test_like_mask], z[1].argmax(1)[test_like_mask]))
        for i, fname in enumerate(names):
            w = [0.15, 0.30, 0.20, 0.35, 0.10][i]
            oof = (1 - w) * base_oof + w * best[1]
            test = (1 - w) * base_test + w * best[2]
            row = score_prediction(fname.replace(".csv", ""), oof, y, test_like_mask)
            row.update({"blend_with": best[0], "shift_model_weight": w, "nested_oof_accuracy": row["random_oof_accuracy"], "simple_optimized_oof_accuracy": row["random_oof_accuracy"]})
            rows.append(row)
            subs.append(write_submission(fname, test))
    else:
        subs.append(write_submission("아직한발남았다_v6_conservative_blend.csv", base_test))
    pd.DataFrame(rows).to_csv(OUT / "dynamic_blend_results.csv", index=False)
    dist_rows = []
    for p in subs:
        pred = pd.read_csv(p, header=None).iloc[:, 0].to_numpy()
        row = {"file": p.name, "valid": validate_submission(p)["valid"]}
        for c in range(N_CLASSES):
            row[f"class_{c}"] = int((pred == c).sum())
        dist_rows.append(row)
    pd.DataFrame(dist_rows).to_csv(OUT / "submission_distributions.csv", index=False)
    (OUT / "best_candidates.txt").write_text(pd.DataFrame(rows).sort_values("test_like_accuracy", ascending=False).to_string(index=False), encoding="utf-8")
    final = {"dynamic_blend_rows": rows, "submission_validation": [validate_submission(p) for p in subs]}
    (OUT / "final_report_v6.json").write_text(json.dumps(final, ensure_ascii=False, indent=2, default=json_default), encoding="utf-8")


def load_candidate_probas():
    items = []
    v4, _ = validate_proba(V4_OOF, N_TRAIN)
    v4t, _ = validate_proba(V4_TEST, N_TEST)
    v5, _ = validate_proba(V5_OOF, N_TRAIN)
    v5t, _ = validate_proba(V5_TEST, N_TEST)
    items.append(("v4_stacking_lgbm_all_oof", v4, v4t))
    items.append(("v5_stack_specialist_v5", v5, v5t))
    for p in sorted(OOF_DIR.glob("*.npy")):
        if p.name.endswith("_genuine_holdout.npy"):
            continue
        tp = TEST_DIR / p.name
        if not tp.exists():
            continue
        arr = np.load(p)
        tst = np.load(tp)
        if arr.shape == (N_TRAIN, N_CLASSES) and tst.shape == (N_TEST, N_CLASSES):
            items.append((p.stem, arr.astype(np.float32), tst.astype(np.float32)))
    return items


def apply_bin_blend(base, cand, scores_eval, qs, weights):
    bins = np.digitize(scores_eval, qs)
    out = base.copy()
    for b, w in enumerate(weights):
        m = bins == b
        if np.any(m):
            out[m] = (1 - w) * base[m] + w * cand[m]
    return out.astype(np.float32)


def choose_bin_weights(base, cand, y, scores, train_idx, grid):
    qs = np.quantile(scores[train_idx], [1 / 3, 2 / 3]).astype(np.float32)
    bins = np.digitize(scores[train_idx], qs)
    weights = []
    for b in range(3):
        m = bins == b
        if not np.any(m):
            weights.append(0.0)
            continue
        best_w, best_acc = 0.0, -1.0
        for w in grid:
            pred = ((1 - w) * base[train_idx][m] + w * cand[train_idx][m]).argmax(1)
            acc = accuracy_score(y[train_idx][m], pred)
            if acc > best_acc:
                best_acc, best_w = acc, w
        weights.append(float(best_w))
    return qs, weights


def nested_domain_blend(base, cand, y, domain_score, grid):
    nested = np.zeros_like(base, dtype=np.float32)
    fold_rows = []
    folds = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED + 303)
    for fold, (tr, va) in enumerate(folds.split(base, y), 1):
        qs, weights = choose_bin_weights(base, cand, y, domain_score, tr, grid)
        nested[va] = apply_bin_blend(base[va], cand[va], domain_score[va], qs, weights)
        fold_rows.append({"fold": fold, "q1": float(qs[0]), "q2": float(qs[1]), "weights": weights})
    qs, weights = choose_bin_weights(base, cand, y, domain_score, np.arange(len(y)), grid)
    simple = apply_bin_blend(base, cand, domain_score, qs, weights)
    return nested, simple, qs, weights, fold_rows


def run_blend(smoke=False):
    ensure_dirs()
    y = load_y()
    domain_score = np.load(CACHE / "domain_score_train.npy")
    _, _, test_like_mask = test_like_indices(y, domain_score)
    candidates = load_candidate_probas()
    by_name = {n: (o, t) for n, o, t in candidates}
    v4, v4t = by_name["v4_stacking_lgbm_all_oof"]
    v5, v5t = by_name["v5_stack_specialist_v5"]
    base_oof = (0.50 * v4 + 0.50 * v5).astype(np.float32)
    base_test = (0.50 * v4t + 0.50 * v5t).astype(np.float32)
    base_random = accuracy_score(y, base_oof.argmax(1))
    base_hold = accuracy_score(y[test_like_mask], base_oof.argmax(1)[test_like_mask])
    grid = [0.0, 0.05, 0.10, 0.15, 0.25, 0.35, 0.50]
    rows = []
    fold_meta = {}
    for name, oof, test in candidates:
        if name in ["v4_stacking_lgbm_all_oof", "v5_stack_specialist_v5"]:
            continue
        nested, simple, qs, weights, folds = nested_domain_blend(base_oof, oof, y, domain_score, grid)
        nested_acc = accuracy_score(y, nested.argmax(1))
        nested_hold = accuracy_score(y[test_like_mask], nested.argmax(1)[test_like_mask])
        simple_acc = accuracy_score(y, simple.argmax(1))
        simple_hold = accuracy_score(y[test_like_mask], simple.argmax(1)[test_like_mask])
        row = score_prediction(name=f"domain_blend__{name}", oof=simple, y=y, test_like_mask=test_like_mask)
        row.update({
            "blend_with": name,
            "nested_oof_accuracy": nested_acc,
            "nested_genuine_test_like_holdout_accuracy": nested_hold,
            "simple_optimized_oof_accuracy": simple_acc,
            "simple_optimized_test_like_accuracy": simple_hold,
            "final_bin_q1": float(qs[0]),
            "final_bin_q2": float(qs[1]),
            "final_bin_weights": json.dumps(weights),
            "random_oof_delta_vs_base": nested_acc - base_random,
            "genuine_holdout_delta_vs_base": nested_hold - base_hold,
        })
        row["risky"] = bool(row["random_oof_delta_vs_base"] < -0.005)
        rows.append(row)
        fold_meta[name] = folds
    if not rows:
        rows.append(score_prediction("v6_conservative_base_v4v5", base_oof, y, test_like_mask))
    results = pd.DataFrame(rows).sort_values(["nested_genuine_test_like_holdout_accuracy", "nested_oof_accuracy"], ascending=False, na_position="last")
    output_names = [
        "아직한발남았다_v6_domain_safe.csv",
        "아직한발남았다_v6_domain_attack.csv",
        "아직한발남았다_v6_hierarchical.csv",
        "아직한발남았다_v6_domain_hierarchical.csv",
        "아직한발남았다_v6_conservative_blend.csv",
    ]
    domain_test = np.load(CACHE / "domain_score_test.npy")
    subs = []
    for i, (_, row) in enumerate(results.head(len(output_names)).iterrows()):
        _, cand_test = by_name[row["blend_with"]]
        weights = json.loads(row["final_bin_weights"])
        qs = np.array([row["final_bin_q1"], row["final_bin_q2"]], dtype=np.float32)
        test = apply_bin_blend(base_test, cand_test, domain_test, qs, weights)
        subs.append(write_submission(output_names[i], test))
    if not subs:
        subs.append(write_submission("아직한발남았다_v6_conservative_blend.csv", base_test))
    rows = results.to_dict(orient="records")
    pd.DataFrame(rows).to_csv(OUT / "dynamic_blend_results.csv", index=False)
    (OUT / "dynamic_blend_nested_folds.json").write_text(json.dumps(fold_meta, ensure_ascii=False, indent=2), encoding="utf-8")
    dist_rows = []
    for p in subs:
        pred = pd.read_csv(p, header=None).iloc[:, 0].to_numpy()
        row = {"file": p.name, "valid": validate_submission(p)["valid"]}
        for c in range(N_CLASSES):
            row[f"class_{c}"] = int((pred == c).sum())
        dist_rows.append(row)
    pd.DataFrame(dist_rows).to_csv(OUT / "submission_distributions.csv", index=False)
    (OUT / "best_candidates.txt").write_text(
        pd.DataFrame(rows).sort_values(["nested_genuine_test_like_holdout_accuracy", "nested_oof_accuracy"], ascending=False, na_position="last").to_string(index=False),
        encoding="utf-8",
    )
    final = {
        "selection_priority": "nested_genuine_test_like_holdout_accuracy",
        "base_random_oof_accuracy": base_random,
        "base_genuine_holdout_accuracy": base_hold,
        "dynamic_blend_rows": rows,
        "submission_validation": [validate_submission(p) for p in subs],
    }
    (OUT / "final_report_v6.json").write_text(json.dumps(final, ensure_ascii=False, indent=2, default=json_default), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["audit", "diagnose", "models", "experts", "blend", "all"], required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    ensure_dirs()
    try:
        if args.stage == "audit":
            audit()
        elif args.stage == "diagnose":
            diagnose(smoke=args.smoke)
        elif args.stage == "models":
            run_models(smoke=args.smoke)
        elif args.stage == "experts":
            run_experts(smoke=args.smoke)
        elif args.stage == "blend":
            run_blend(smoke=args.smoke)
        elif args.stage == "all":
            diagnose(smoke=args.smoke)
            run_models(smoke=args.smoke)
            run_experts(smoke=args.smoke)
            run_blend(smoke=args.smoke)
    finally:
        gc.collect()


if __name__ == "__main__":
    main()
