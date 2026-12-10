"""Model training, threshold calibration, and scoring utilities for 8 models."""

from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path
from time import perf_counter
from typing import Any, Mapping

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    IsolationForest,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from core.config import CONFIG, DEFAULT_ARTIFACTS_DIR, FORBIDDEN_COLUMNS, SEED
from core.rules import aml_review_flags, passthrough_flags, reporting_candidates


def chronological_split(x: pd.DataFrame) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Split strictly by unique step order: 60% train / 20% val / 20% test."""
    steps = np.sort(x.step.unique())
    if len(steps) < 10:
        raise ValueError("Cần ít nhất 10 mốc thời gian.")
    t1, t2 = steps[int(len(steps) * 0.6)], steps[int(len(steps) * 0.8)]
    return x.step.lt(t1), x.step.ge(t1) & x.step.lt(t2), x.step.ge(t2)


def choose_threshold(y: pd.Series, scores: np.ndarray, budget: float) -> tuple[float, float]:
    """Supervised threshold maximizing validation F2 within the alert budget."""
    p, r, thresholds = precision_recall_curve(y, scores)
    rates = (len(scores) - np.searchsorted(np.sort(scores), thresholds, side="left")) / len(scores)
    f2 = 5 * p[:-1] * r[:-1] / np.maximum(4 * p[:-1] + r[:-1], 1e-12)
    allowed = np.flatnonzero(rates <= budget)
    if not len(allowed):
        return float(np.nextafter(np.max(scores), np.inf)), 0.0
    j = allowed[np.argmax(f2[allowed])]
    return float(thresholds[j]), float(f2[j])


def choose_unlabeled_threshold(scores: np.ndarray, budget: float) -> float:
    """Unsupervised tail threshold respecting alert budget without using labels."""
    if not 0 < budget < 1:
        raise ValueError("validation_alert_budget phải nằm trong (0, 1).")
    arr = np.asarray(scores, dtype=float)
    if not len(arr) or not np.isfinite(arr).all():
        raise ValueError("Điểm validation phải hữu hạn và không rỗng.")
    values, counts = np.unique(arr, return_counts=True)
    rates = np.cumsum(counts[::-1])[::-1] / len(arr)
    allowed = np.flatnonzero(rates <= budget)
    return float(values[allowed[0]]) if len(allowed) else float(np.nextafter(values[-1], np.inf))


def model_scores(
    model: Any,
    features: pd.DataFrame,
    kind: str,
    batch_size: int = 20_000,
) -> np.ndarray:
    """Compute unified risk scores (higher = riskier) in batches."""
    if len(features) == 0:
        return np.array([], dtype=float)

    parts = []
    for start in range(0, len(features), batch_size):
        batch = features.iloc[start : start + batch_size]
        if kind == "supervised":
            score = model.predict_proba(batch)[:, 1]
        elif kind in ("isolation", "lof"):
            score = -model.score_samples(batch)
        elif kind == "kmeans":
            score = model.transform(batch).min(axis=1)
        elif kind == "pca":
            scaled = model.named_steps["standardscaler"].transform(batch)
            pca = model.named_steps["pca"]
            score = np.mean((scaled - pca.inverse_transform(pca.transform(scaled))) ** 2, axis=1)
        else:
            raise ValueError(f"Không hỗ trợ loại điểm: {kind}")
        parts.append(np.asarray(score, dtype=float))

    result = np.concatenate(parts)
    if not np.isfinite(result).all():
        raise ValueError(f"Điểm {kind} chứa NaN/inf.")
    return result


def build_candidate_models(
    n_train: int,
    n_lof: int,
    n_features: int,
    seed: int = SEED,
) -> dict[str, tuple[str, Any]]:
    """Construct the 4 supervised + 4 unsupervised model specifications."""
    return {
        "logistic_regression": (
            "supervised",
            make_pipeline(
                StandardScaler(),
                LogisticRegression(class_weight="balanced", max_iter=1000, random_state=seed),
            ),
        ),
        "decision_tree": (
            "supervised",
            DecisionTreeClassifier(
                max_depth=12, min_samples_leaf=20, class_weight="balanced", random_state=seed
            ),
        ),
        "random_forest": (
            "supervised",
            RandomForestClassifier(
                n_estimators=120,
                max_depth=16,
                min_samples_leaf=5,
                max_samples=0.7,
                class_weight="balanced_subsample",
                n_jobs=-1,
                random_state=seed,
            ),
        ),
        "hist_gradient_boosting": (
            "supervised",
            HistGradientBoostingClassifier(
                max_leaf_nodes=31,
                max_iter=150,
                learning_rate=0.08,
                l2_regularization=10,
                class_weight="balanced",
                early_stopping=False,
                random_state=seed,
            ),
        ),
        "isolation_forest": (
            "isolation",
            IsolationForest(
                n_estimators=200,
                max_samples=min(2048, n_train),
                contamination="auto",
                random_state=seed,
                n_jobs=-1,
            ),
        ),
        "local_outlier_factor": (
            "lof",
            make_pipeline(
                StandardScaler(),
                LocalOutlierFactor(
                    n_neighbors=max(1, min(35, n_lof - 1)),
                    novelty=True,
                    contamination="auto",
                    n_jobs=-1,
                ),
            ),
        ),
        "minibatch_kmeans": (
            "kmeans",
            make_pipeline(
                StandardScaler(),
                MiniBatchKMeans(
                    n_clusters=min(8, n_train),
                    batch_size=4096,
                    n_init=3,
                    random_state=seed,
                ),
            ),
        ),
        "pca_reconstruction": (
            "pca",
            make_pipeline(
                StandardScaler(),
                PCA(
                    n_components=max(1, min(8, n_features - 1, n_train - 1)),
                    svd_solver="full",
                ),
            ),
        ),
    }


def fit_models(
    x: pd.DataFrame,
    features: pd.DataFrame,
    output_dir: str | Path = DEFAULT_ARTIFACTS_DIR,
    dataset_description: str = "PaySim: synthetic fraud, not Vietnamese AML ground truth",
    config: Mapping = CONFIG,
) -> tuple[pd.DataFrame, dict[str, Any], pd.DataFrame]:
    """Train & benchmark 8 models chronologically and export serving artifacts."""
    if not x.index.equals(features.index):
        raise ValueError("Chỉ mục giao dịch và đặc trưng phải trùng khớp.")
    if FORBIDDEN_COLUMNS.intersection(features.columns):
        raise ValueError("Đặc trưng chứa nhãn hoặc thông tin sau giao dịch.")

    train, val, test = chronological_split(x)
    if x.isFraud.isna().any() or not x.isFraud.isin([0, 1]).all():
        raise ValueError("isFraud phải có nhãn 0/1 đầy đủ.")
    y = x.isFraud.astype(int)
    for mask in (train, val, test):
        if y[mask].nunique() != 2:
            raise ValueError(
                "Mỗi tập cần đủ hai lớp. Mở rộng khoảng dữ liệu, không chia random để chữa lỗi."
            )

    budget = config["validation_alert_budget"]
    if not 0 < budget < 1:
        raise ValueError("validation_alert_budget phải nằm trong (0, 1).")

    X_train, X_val, X_test = features.loc[train], features.loc[val], features.loc[test]
    lof_train = X_train.sample(
        n=min(config["lof_max_train_rows"], len(X_train)), random_state=SEED
    )
    candidates = build_candidate_models(
        n_train=len(X_train),
        n_lof=len(lof_train),
        n_features=X_train.shape[1],
        seed=SEED,
    )

    models: dict[str, Any] = {}
    thresholds: dict[str, float] = {}
    trials: list[dict[str, Any]] = []

    for name, (kind, model) in candidates.items():
        print(f"Training {name} ...", flush=True)
        fit_data = lof_train if kind == "lof" else X_train
        started = perf_counter()
        if kind == "supervised":
            model.fit(fit_data, y.loc[train])
        else:
            model.fit(fit_data)
        fit_seconds = perf_counter() - started

        started = perf_counter()
        scores = model_scores(model, X_val, kind)
        validation_score_seconds = perf_counter() - started

        if kind == "supervised":
            threshold, _ = choose_threshold(y.loc[val], scores, budget)
            threshold_rule = "validation F2 with alert budget"
        else:
            threshold = choose_unlabeled_threshold(scores, budget)
            threshold_rule = "unlabeled validation alert budget"

        pred = scores >= threshold
        trials.append(
            {
                "name": name,
                "group": "supervised" if kind == "supervised" else "unsupervised",
                "threshold_rule": threshold_rule,
                "threshold": threshold,
                "fit_rows": len(fit_data),
                "fit_seconds": fit_seconds,
                "validation_score_seconds": validation_score_seconds,
                "validation_f2": float(fbeta_score(y.loc[val], pred, beta=2, zero_division=0)),
                "validation_ap": float(average_precision_score(y.loc[val], scores)),
                "validation_alert_rate": float(pred.mean()),
            }
        )
        models[name], thresholds[name] = model, threshold

    table = pd.DataFrame(trials).sort_values(
        ["validation_f2", "validation_ap", "name"], ascending=[False, False, True]
    ).reset_index(drop=True)
    best_name = str(table.loc[table.group.eq("supervised"), "name"].iloc[0])
    anomaly_name = "isolation_forest"

    review = x.loc[test, ["step", "nameOrig", "nameDest", "amount", "type", "isFraud"]].copy()
    rows: list[dict[str, Any]] = []
    test_scores: dict[str, np.ndarray] = {}

    for row in table.to_dict("records"):
        name = row["name"]
        kind = candidates[name][0]
        started = perf_counter()
        scores = model_scores(models[name], X_test, kind)
        score_seconds = perf_counter() - started
        pred = scores >= thresholds[name]
        tn, fp, fn, tp = confusion_matrix(y.loc[test], pred, labels=[0, 1]).ravel()
        rows.append(
            {
                **row,
                "test_average_precision": float(average_precision_score(y.loc[test], scores)),
                "test_roc_auc": float(roc_auc_score(y.loc[test], scores)),
                "test_precision": float(precision_score(y.loc[test], pred, zero_division=0)),
                "test_recall": float(recall_score(y.loc[test], pred, zero_division=0)),
                "test_f1": float(f1_score(y.loc[test], pred, zero_division=0)),
                "test_f2": float(fbeta_score(y.loc[test], pred, beta=2, zero_division=0)),
                "test_alert_rate": float(pred.mean()),
                "test_score_seconds": score_seconds,
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
            }
        )
        test_scores[name] = scores
        review[f"{name}_score"] = scores
        review[f"{name}_review"] = pred

    comparison = pd.DataFrame(rows)
    review["fraud_score"] = test_scores[best_name]
    review["model_review"] = review[f"{best_name}_review"]
    review["anomaly_score"] = test_scores[anomaly_name]
    review["anomaly_review"] = review[f"{anomaly_name}_review"]
    review["passthrough_review"] = passthrough_flags(features.loc[test], config=config)
    review = review.join(reporting_candidates(review, as_of=config["legal_as_of"], config=config))
    review = review.join(aml_review_flags(review, config=config))
    review["needs_review"] = review[["model_review", "anomaly_review", "passthrough_review"]].any(
        axis=1
    )
    review["review_reasons"] = review.apply(
        lambda r: "; ".join(
            k for k in ("model_review", "anomaly_review", "passthrough_review") if r[k]
        ),
        axis=1,
    )

    best = comparison.set_index("name").loc[best_name]
    metrics = {
        "dataset": dataset_description,
        "model_count": len(models),
        "supervised_count": 4,
        "unsupervised_count": 4,
        "model": best_name,
        "threshold": thresholds[best_name],
        "anomaly_model": anomaly_name,
        "anomaly_threshold": thresholds[anomaly_name],
        "selection": "validation F2, then validation AP; never test",
        "train_rows": int(train.sum()),
        "validation_rows": int(val.sum()),
        "test_rows": int(test.sum()),
        "test_prevalence": float(y.loc[test].mean()),
        "train_end_step": float(x.loc[train, "step"].max()),
        "validation_end_step": float(x.loc[val, "step"].max()),
        "test_average_precision": float(best.test_average_precision),
        "test_precision": float(best.test_precision),
        "test_recall": float(best.test_recall),
        "test_f2": float(best.test_f2),
        "test_alert_rate": float(best.test_alert_rate),
        "test_confusion_matrix_tn_fp_fn_tp": [int(best[k]) for k in ("tn", "fp", "fn", "tp")],
        "combined_test_alert_rate": float(review.needs_review.mean()),
        "feature_columns": list(features.columns),
        "config": dict(config),
        "comparison": comparison.to_dict("records"),
    }

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "validation_trials.csv").write_text(
        table.to_csv(index=False), encoding="utf-8", newline=""
    )
    (output / "model_comparison.csv").write_text(
        comparison.to_csv(index=False), encoding="utf-8", newline=""
    )
    (output / "test_review.csv").write_text(
        review.to_csv(index=False), encoding="utf-8", newline=""
    )
    (output / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    model_buffer = BytesIO()
    joblib.dump(
        {
            "models": models,
            "model_kinds": {name: spec[0] for name, spec in candidates.items()},
            "thresholds": thresholds,
            "model": models[best_name],
            "selected_model": best_name,
            "model_threshold": thresholds[best_name],
            "isolation_forest": models[anomaly_name],
            "isolation_threshold": thresholds[anomaly_name],
            "features": list(features.columns),
            "config": dict(config),
            "score_convention": "higher is riskier; use model_scores for each model kind",
        },
        model_buffer,
        compress=3,
    )
    (output / "models.joblib").write_bytes(model_buffer.getbuffer())
    return table, metrics, review


def load_paysim(csv_path: str | Path | None = None, max_step: int | None = 48) -> pd.DataFrame:
    """Load PaySim CSV locally or download via kagglehub."""
    if csv_path is None:
        import kagglehub

        root = Path(kagglehub.dataset_download("ealaxi/paysim1"))
        csv_path = next(root.rglob("*.csv"))
    pieces = []
    for part in pd.read_csv(csv_path, chunksize=250_000, memory_map=True):
        if max_step is not None:
            part = part[part.step.le(max_step)]
        pieces.append(part)
    return pd.concat(pieces, ignore_index=True)


def generate_synthetic_smoke_data(n_rows: int = 4_000, n_steps: int = 48, seed: int = SEED) -> pd.DataFrame:
    """Generate small synthetic PaySim-like dataset for offline smoke testing only."""
    rng = np.random.default_rng(seed)
    steps = np.sort(rng.integers(1, n_steps + 1, size=n_rows))
    types = rng.choice(["PAYMENT", "CASH_IN", "CASH_OUT", "TRANSFER", "DEBIT"], size=n_rows, p=[0.35, 0.2, 0.25, 0.15, 0.05])
    orig = [f"C{idx}" for idx in rng.integers(1, 350, size=n_rows)]
    dest = [
        f"M{idx}" if t == "PAYMENT" else f"C{idx}"
        for t, idx in zip(types, rng.integers(1, 350, size=n_rows))
    ]
    old_orig = np.round(rng.lognormal(mean=10.5, sigma=1.4, size=n_rows), 2)
    old_dest = np.round(rng.lognormal(mean=10.2, sigma=1.5, size=n_rows), 2)
    amount = np.round(rng.lognormal(mean=8.8, sigma=1.3, size=n_rows), 2)
    is_fraud = np.zeros(n_rows, dtype=int)

    # Inject synthetic high-drain TRANSFER/CASH_OUT patterns across all steps
    fraud_idx = rng.choice(np.flatnonzero(np.isin(types, ["TRANSFER", "CASH_OUT"])), size=max(30, n_rows // 60), replace=False)
    for idx in fraud_idx:
        amount[idx] = max(old_orig[idx] * rng.uniform(0.92, 1.0), 50_000.0)
        old_orig[idx] = amount[idx]
        is_fraud[idx] = 1

    return pd.DataFrame(
        {
            "step": steps,
            "type": types,
            "amount": amount,
            "nameOrig": orig,
            "nameDest": dest,
            "oldbalanceOrig": old_orig,
            "oldbalanceDest": old_dest,
            "isFraud": is_fraud,
        }
    )
