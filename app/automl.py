"""Leakage-aware AutoML: compares several models with cross-validation, evaluates the winner on a
held-out split, explains it with permutation importance, and saves a deployable pipeline."""
from __future__ import annotations

import re
import time
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_validate, train_test_split
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

_ID_NAME = re.compile(r"(^|_)(id|uuid|guid)$|^id_", re.IGNORECASE)
_ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}")


class AutoMLError(ValueError):
    """User-facing problem with the data or the request (not a bug)."""


@dataclass
class AutoMLResult:
    table: str
    target: str
    task: str
    n_rows: int
    n_features: int
    metric: str
    higher_is_better: bool
    leaderboard: list[dict] = field(default_factory=list)
    best_model: str = ""
    holdout: dict = field(default_factory=dict)
    importances: list[dict] = field(default_factory=list)
    dropped_columns: list[dict] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    class_balance: dict | None = None
    model_path: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


# ------------------------------------------------------------------------- data preparation
def detect_task(y: pd.Series) -> str:
    n_unique = y.nunique(dropna=True)
    if not pd.api.types.is_numeric_dtype(y) or pd.api.types.is_bool_dtype(y):
        return "classification"
    if n_unique <= 2:
        return "classification"
    if pd.api.types.is_integer_dtype(y) and n_unique <= 10:
        return "classification"
    return "regression"


def _is_iso_date_column(s: pd.Series) -> bool:
    sample = s.dropna().astype(str).head(50)
    return bool(len(sample)) and bool(sample.map(lambda v: bool(_ISO_DATE.match(v))).mean() >= 0.95)


def _expand_dates(s: pd.Series, name: str) -> pd.DataFrame:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        parsed = pd.to_datetime(s, errors="coerce")
    return pd.DataFrame(
        {
            f"{name}_year": parsed.dt.year.astype("float64"),
            f"{name}_month": parsed.dt.month.astype("float64"),
            f"{name}_dayofweek": parsed.dt.dayofweek.astype("float64"),
            f"{name}_days_since_2000": ((parsed - pd.Timestamp("2000-01-01")).dt.days).astype("float64"),
        },
        index=s.index,
    )


def _prepare_features(
    df: pd.DataFrame, target: str, exclude: set[str]
) -> tuple[pd.DataFrame, list[dict]]:
    n = len(df)
    dropped: list[dict] = []
    parts: list[pd.DataFrame] = []
    for col in df.columns:
        if col == target:
            continue
        if col in exclude:
            dropped.append({"column": col, "reason": "excluded by request"})
            continue
        s = df[col]
        if s.isna().mean() > 0.5:
            dropped.append({"column": col, "reason": "more than 50% missing"})
            continue
        n_unique = s.nunique(dropna=True)
        if n_unique <= 1:
            dropped.append({"column": col, "reason": "constant"})
            continue
        numeric = pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
        if _ID_NAME.search(col):
            dropped.append({"column": col, "reason": "identifier (name looks like an ID)"})
            continue
        if (not numeric or pd.api.types.is_integer_dtype(s)) and n_unique == n and n > 20:
            dropped.append({"column": col, "reason": "unique for every row (identifier-like)"})
            continue
        if numeric:
            col_values = s.astype("float64").replace([np.inf, -np.inf], np.nan)
            parts.append(col_values.to_frame(col))
        elif pd.api.types.is_bool_dtype(s):
            parts.append(s.astype("float64").to_frame(col))
        elif _is_iso_date_column(s):
            parts.append(_expand_dates(s, col))
        elif n_unique > 50:
            dropped.append({"column": col, "reason": "high-cardinality text (>50 distinct values)"})
        else:
            obj = s.astype(object).map(lambda v: v if pd.isna(v) else str(v))
            obj = obj.where(obj.notna(), np.nan)
            parts.append(obj.to_frame(col))
    if not parts:
        raise AutoMLError("No usable feature columns remain after removing IDs, constants and empty columns.")
    return pd.concat(parts, axis=1), dropped


def _drop_leaky(X: pd.DataFrame, y_numeric: np.ndarray) -> tuple[pd.DataFrame, list[dict]]:
    dropped: list[dict] = []
    keep = []
    y_series = pd.Series(y_numeric, index=X.index, dtype="float64")
    for col in X.columns:
        if pd.api.types.is_numeric_dtype(X[col]):
            corr = X[col].corr(y_series)
            if corr is not None and np.isfinite(corr) and abs(corr) >= 0.98:
                dropped.append(
                    {"column": col, "reason": f"possible target leakage (|correlation| = {abs(corr):.3f})"}
                )
                continue
        keep.append(col)
    if not keep:
        raise AutoMLError("All feature columns look like they leak the target; nothing left to model.")
    return X[keep], dropped


def _build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_cols = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    categorical_cols = [c for c in X.columns if c not in numeric_cols]
    transformers = []
    if numeric_cols:
        transformers.append(
            (
                "num",
                Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]),
                numeric_cols,
            )
        )
    if categorical_cols:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                categorical_cols,
            )
        )
    return ColumnTransformer(transformers, remainder="drop")


# ------------------------------------------------------------------------- models
def _candidates(task: str, seed: int, use_torch: bool, notes: list[str]) -> dict[str, Any]:
    if task == "classification":
        models: dict[str, Any] = {
            "baseline (majority class)": DummyClassifier(strategy="prior"),
            "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
            "Random Forest": RandomForestClassifier(
                n_estimators=200, class_weight="balanced", n_jobs=-1, random_state=seed
            ),
            "Gradient Boosting": HistGradientBoostingClassifier(random_state=seed),
            "Neural Network (sklearn MLP)": MLPClassifier(
                hidden_layer_sizes=(64, 32), early_stopping=True, max_iter=400, random_state=seed
            ),
        }
    else:
        models = {
            "baseline (mean)": DummyRegressor(strategy="mean"),
            "Ridge Regression": Ridge(alpha=1.0),
            "Random Forest": RandomForestRegressor(n_estimators=200, n_jobs=-1, random_state=seed),
            "Gradient Boosting": HistGradientBoostingRegressor(random_state=seed),
            "Neural Network (sklearn MLP)": MLPRegressor(
                hidden_layer_sizes=(64, 32), early_stopping=True, max_iter=400, random_state=seed
            ),
        }
    if use_torch:
        try:
            from app.torch_mlp import TorchMLPClassifier, TorchMLPRegressor

            models["Deep Neural Network (PyTorch)"] = (
                TorchMLPClassifier(random_state=seed) if task == "classification" else TorchMLPRegressor(random_state=seed)
            )
        except Exception as exc:  # torch not installed or broken -> carry on without it
            notes.append(f"PyTorch model skipped ({type(exc).__name__}: {exc}).")
    return models


def _scoring(task: str, n_classes: int) -> tuple[dict[str, str], str, bool]:
    """Return (cross_validate scoring dict, primary metric name, higher_is_better)."""
    if task == "classification":
        if n_classes == 2:
            return {"roc_auc": "roc_auc", "f1_macro": "f1_macro", "accuracy": "accuracy"}, "roc_auc", True
        return {"f1_macro": "f1_macro", "accuracy": "accuracy"}, "f1_macro", True
    return (
        {
            "rmse": "neg_root_mean_squared_error",
            "mae": "neg_mean_absolute_error",
            "r2": "r2",
        },
        "rmse",
        False,
    )


def _cv_value(scores: dict, metric: str) -> float:
    vals = np.asarray(scores[f"test_{metric}"], dtype=float)
    mean = float(np.nanmean(vals))
    return -mean if metric in {"rmse", "mae"} else mean


def _holdout_metrics(task: str, pipe: Pipeline, X_te: pd.DataFrame, y_te: np.ndarray, classes: list) -> dict:
    pred = pipe.predict(X_te)
    if task == "regression":
        return {
            "rmse": float(root_mean_squared_error(y_te, pred)),
            "mae": float(mean_absolute_error(y_te, pred)),
            "r2": float(r2_score(y_te, pred)),
        }
    out: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_te, pred)),
        "f1_macro": float(f1_score(y_te, pred, average="macro", zero_division=0)),
    }
    try:
        proba = pipe.predict_proba(X_te)
        if len(classes) == 2:
            out["roc_auc"] = float(roc_auc_score(y_te, proba[:, 1]))
            out["precision_positive"] = float(precision_score(y_te, pred, zero_division=0))
            out["recall_positive"] = float(recall_score(y_te, pred, zero_division=0))
            out["confusion_matrix"] = confusion_matrix(y_te, pred, labels=[0, 1]).tolist()
            out["positive_class"] = str(classes[1])
        elif len(np.unique(y_te)) == len(classes):
            out["roc_auc_ovr"] = float(roc_auc_score(y_te, proba, multi_class="ovr", average="macro"))
    except Exception:
        pass
    return out


def _permutation_importance(
    task: str, pipe: Pipeline, X_te: pd.DataFrame, y_te: np.ndarray, n_classes: int, seed: int
) -> list[dict]:
    if len(X_te) > 2000:
        idx = np.random.default_rng(seed).choice(len(X_te), 2000, replace=False)
        X_te, y_te = X_te.iloc[idx], y_te[idx]
    if task == "regression":
        scoring = "neg_root_mean_squared_error"
    else:
        scoring = "roc_auc" if n_classes == 2 else "f1_macro"
    try:
        result = permutation_importance(
            pipe, X_te, y_te, scoring=scoring, n_repeats=5, random_state=seed, n_jobs=1
        )
    except Exception:
        return []
    order = np.argsort(-result.importances_mean)[:10]
    return [
        {
            "feature": str(X_te.columns[i]),
            "importance": round(float(result.importances_mean[i]), 5),
            "std": round(float(result.importances_std[i]), 5),
        }
        for i in order
    ]


# ------------------------------------------------------------------------- main entry point
def run_automl(
    df: pd.DataFrame,
    target: str,
    *,
    table: str = "data",
    task: str | None = None,
    exclude: set[str] | list[str] | tuple[str, ...] = (),
    seed: int = 42,
    cv_folds: int = 3,
    max_rows: int = 50000,
    use_torch: bool = False,
    models_dir: Path | None = None,
    model_tag: str | None = None,
) -> AutoMLResult:
    if target not in df.columns:
        raise AutoMLError(f"Column {target!r} not found. Available: {', '.join(map(str, df.columns))}")
    notes: list[str] = []
    data = df.dropna(subset=[target]).reset_index(drop=True)
    if len(data) < 30:
        raise AutoMLError(f"Only {len(data)} rows have a value for {target!r}; need at least 30 to train.")
    if len(data) > max_rows:
        data = data.sample(max_rows, random_state=seed).reset_index(drop=True)
        notes.append(f"Sampled {max_rows:,} of {len(df):,} rows for speed.")

    y_raw = data[target]
    task = task if task in {"classification", "regression"} else detect_task(y_raw)
    if task == "regression" and not pd.api.types.is_numeric_dtype(y_raw):
        raise AutoMLError(f"Cannot run regression: {target!r} is not numeric.")

    classes: list = []
    if task == "classification":
        encoder = LabelEncoder()
        y = encoder.fit_transform(y_raw.astype(str))
        classes = [str(c) for c in encoder.classes_]
        if len(classes) < 2:
            raise AutoMLError(f"{target!r} has only one distinct value; nothing to predict.")
        if len(classes) > 20:
            raise AutoMLError(
                f"{target!r} has {len(classes)} classes; this looks like an identifier or free text, not a label."
            )
        counts = np.bincount(y)
        if counts.min() < 2:
            raise AutoMLError("At least one class has fewer than 2 rows; cannot cross-validate.")
        y_numeric = y.astype(float)
        balance = {classes[i]: round(float(counts[i] / len(y)), 4) for i in range(len(classes))}
        if len(classes) == 2 and counts.min() / len(y) < 0.1:
            notes.append(
                f"Classes are imbalanced (minority {counts.min() / len(y):.1%}); prefer ROC-AUC/recall over accuracy."
            )
    else:
        y = y_raw.astype("float64").to_numpy()
        y_numeric = y
        balance = None

    X, dropped = _prepare_features(data, target, set(exclude))
    X, leaky = _drop_leaky(X, y_numeric)
    dropped += leaky
    for d in leaky:
        notes.append(f"Dropped '{d['column']}': {d['reason']}.")

    stratify = None
    if task == "classification":
        n_test = int(round(len(y) * 0.2))
        if n_test >= len(classes) and np.bincount(y).min() >= 2:
            stratify = y
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=seed, stratify=stratify)

    n_classes = len(classes)
    scoring, primary, higher_is_better = _scoring(task, n_classes)
    if task == "classification":
        min_class_train = int(np.bincount(y_tr, minlength=n_classes).min())
        folds = max(2, min(cv_folds, min_class_train))
        splitter: Any = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    else:
        folds = max(2, min(cv_folds, len(y_tr)))
        splitter = KFold(n_splits=folds, shuffle=True, random_state=seed)

    preprocessor = _build_preprocessor(X)
    models = _candidates(task, seed, use_torch, notes)
    leaderboard: list[dict] = []
    fitted_ok: dict[str, Any] = {}

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name, estimator in models.items():
            pipe = Pipeline([("prep", preprocessor), ("model", estimator)])
            try:
                start = time.perf_counter()
                scores = cross_validate(
                    pipe, X_tr, y_tr, cv=splitter, scoring=scoring, n_jobs=1, error_score="raise"
                )
                elapsed = time.perf_counter() - start
            except Exception as exc:
                notes.append(f"{name} failed and was skipped ({type(exc).__name__}: {str(exc)[:120]}).")
                continue
            row: dict[str, Any] = {"model": name, "seconds": round(elapsed, 2), "is_baseline": name.startswith("baseline")}
            for metric in scoring:
                row[f"cv_{metric}"] = round(_cv_value(scores, metric), 4)
            row["cv_primary"] = row[f"cv_{primary}"]
            leaderboard.append(row)
            fitted_ok[name] = estimator

        contenders = [r for r in leaderboard if not r["is_baseline"]]
        if not contenders:
            raise AutoMLError("No model could be trained on this data. " + " ".join(notes[-3:]))
        best_row = (max if higher_is_better else min)(contenders, key=lambda r: r["cv_primary"])
        best_name = best_row["model"]

        from sklearn.base import clone

        best_pipe = Pipeline([("prep", clone(preprocessor)), ("model", clone(fitted_ok[best_name]))])
        best_pipe.fit(X_tr, y_tr)
        holdout = _holdout_metrics(task, best_pipe, X_te, y_te, classes)
        importances = _permutation_importance(task, best_pipe, X_te, y_te, n_classes, seed)

        model_path = None
        if models_dir is not None:
            final_pipe = Pipeline([("prep", clone(preprocessor)), ("model", clone(fitted_ok[best_name]))])
            final_pipe.fit(X, y)
            models_dir = Path(models_dir)
            models_dir.mkdir(parents=True, exist_ok=True)
            tag = re.sub(r"[^0-9A-Za-z_-]+", "_", model_tag or f"{table}_{target}")
            path = models_dir / f"{tag}.joblib"
            joblib.dump(
                {
                    "pipeline": final_pipe,
                    "features": list(X.columns),
                    "target": target,
                    "task": task,
                    "classes": classes,
                    "table": table,
                },
                path,
            )
            model_path = str(path)

    leaderboard.sort(key=lambda r: r["cv_primary"], reverse=higher_is_better)
    return AutoMLResult(
        table=table,
        target=target,
        task=task,
        n_rows=int(len(data)),
        n_features=int(X.shape[1]),
        metric=primary,
        higher_is_better=higher_is_better,
        leaderboard=leaderboard,
        best_model=best_name,
        holdout={k: (round(v, 4) if isinstance(v, float) else v) for k, v in holdout.items()},
        importances=importances,
        dropped_columns=dropped,
        warnings=notes,
        class_balance=balance,
        model_path=model_path,
    )


# ------------------------------------------------------------------------- inference
def predict_with_bundle(model_path: str | Path, df: pd.DataFrame) -> pd.DataFrame:
    """Score new rows with a model saved by `run_automl`.

    `df` is a raw table (same columns as when the model was trained). Date columns are expanded
    into the same derived features the model was trained on. Returns a DataFrame with
    `prediction` (and `probability` of the positive class for binary problems).
    """
    bundle = joblib.load(model_path)
    features: list[str] = bundle["features"]
    frame = df.copy()
    suffixes = ("_year", "_month", "_dayofweek", "_days_since_2000")
    for feature in features:
        if feature in frame.columns:
            continue
        for suffix in suffixes:
            if feature.endswith(suffix):
                base = feature[: -len(suffix)]
                if base in frame.columns:
                    derived = _expand_dates(frame[base], base)
                    for col in derived.columns:
                        frame[col] = derived[col]
                break
    missing = [f for f in features if f not in frame.columns]
    if missing:
        raise AutoMLError(f"Input data is missing required column(s): {', '.join(missing)}")
    X = frame[features].copy()
    for col in X.columns:
        if not pd.api.types.is_numeric_dtype(X[col]):
            obj = X[col].astype(object).map(lambda v: v if pd.isna(v) else str(v))
            X[col] = obj.where(obj.notna(), np.nan)
    pipeline = bundle["pipeline"]
    raw = pipeline.predict(X)
    out = pd.DataFrame(index=df.index)
    if bundle["task"] == "classification":
        classes = bundle["classes"]
        out["prediction"] = [classes[int(i)] for i in raw]
        if len(classes) == 2:
            out["probability"] = pipeline.predict_proba(X)[:, 1]
    else:
        out["prediction"] = raw
    return out
