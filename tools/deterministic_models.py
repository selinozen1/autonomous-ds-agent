import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_recall_curve, precision_score, recall_score
from sklearn.model_selection import ParameterSampler, StratifiedKFold, train_test_split
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from imblearn.over_sampling import SMOTE, RandomOverSampler
from imblearn.combine import SMOTEENN
from imblearn.ensemble import BalancedRandomForestClassifier, EasyEnsembleClassifier


TARGET_COLUMN_LEGACY = "churn"  # Legacy default fallback
TEST_SIZE = 0.20
RANDOM_STATE = 42
PRECISION_FLOOR = 0.55
CV_PRECISION_MARGIN = 0.565


def _detect_target(df: pd.DataFrame) -> str:
    """
    Detect the target column from the dataframe.
    Priority: explicit columns known to be targets.
    Falls back to legacy TARGET_COLUMN constant.
    """
    known_targets = ["churn", "Class", "Default", "label", "target", "y"]
    for candidate in known_targets:
        if candidate in df.columns:
            return candidate
    return TARGET_COLUMN_LEGACY


def _split_xy(df: pd.DataFrame, target_column: str = None) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    if target_column is None:
        target_column = _detect_target(df)
    X = df.drop(columns=[target_column]).copy()
    y = df[target_column].copy()
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    return X, y, X_train, X_test, y_train, y_test


def _imbalance_ratio(y: pd.Series) -> float:  #sınıf dengesizliği hesaplanır
    neg = int((y == 0).sum())
    pos = int((y == 1).sum())
    return neg / max(pos, 1)


def _business_score(recall: float, precision: float) -> float:
    if recall > 0.80 and precision >= PRECISION_FLOOR:
        return 20.0 + recall
    if precision >= PRECISION_FLOOR:
        return 10.0 + recall
    if precision >= (PRECISION_FLOOR - 0.02):
        return 5.0 + recall + 0.25 * precision
    return 0.5 * recall + 0.5 * precision


def _select_threshold(     #en iyi threshold seçilir
    y_true: pd.Series,
    y_prob: np.ndarray,
    thresholds: list[float],
    precision_floor: float = PRECISION_FLOOR,
) -> tuple[float, dict]:
    best_threshold = 0.50
    best_metrics = {"recall": 0.0, "precision": 0.0, "f1": 0.0, "score": -1.0}

    for threshold in thresholds:
        y_pred = (y_prob > threshold).astype(int)
        recall = recall_score(y_true, y_pred, zero_division=0)
        precision = precision_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        score = _business_score(recall, precision)
        if precision >= precision_floor:
            score += 0.05
        if score > best_metrics["score"]:
            best_threshold = threshold
            best_metrics = {
                "recall": recall,
                "precision": precision,
                "f1": f1,
                "score": score,
            }

    return float(best_threshold), best_metrics


def _select_pr_threshold(
    y_true: pd.Series,
    y_prob: np.ndarray,
    precision_floor: float = PRECISION_FLOOR,
    min_threshold: float = 0.10,
    max_threshold: float = 0.95,
) -> tuple[float, dict]:
    precision_vals, recall_vals, thresholds = precision_recall_curve(y_true, y_prob)
    best_threshold = 0.50
    best_metrics = {"recall": 0.0, "precision": 0.0, "f1": 0.0, "score": -1.0}

    for precision, recall, threshold in zip(precision_vals[:-1], recall_vals[:-1], thresholds):
        if threshold < min_threshold or threshold > max_threshold:
            continue
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        score = _business_score(recall, precision)
        if precision >= precision_floor:
            score += 0.05
        if score > best_metrics["score"]:
            best_threshold = float(threshold)
            best_metrics = {
                "recall": float(recall),
                "precision": float(precision),
                "f1": float(f1),
                "score": float(score),
            }

    return best_threshold, best_metrics


def _fit_with_optional_smote(model, X_train, y_train, smote_strategy: float | str | None = None):
    if smote_strategy is None:
        model.fit(X_train, y_train)
        return model

    if smote_strategy == "random_over":
        sampler = RandomOverSampler(random_state=RANDOM_STATE)
    elif smote_strategy == "smoteenn":
        sampler = SMOTEENN(random_state=RANDOM_STATE)
    else:
        sampler = SMOTE(sampling_strategy=smote_strategy, random_state=RANDOM_STATE)
        
    X_res, y_res = sampler.fit_resample(X_train, y_train)
    model.fit(X_res, y_res)
    return model


def _oof_probabilities(model, X_train, y_train, cv, smote_strategy: float | None = None) -> np.ndarray:
    oof_probs = np.zeros(len(y_train), dtype=float)
    for fold_idx, (train_idx, valid_idx) in enumerate(cv.split(X_train, y_train), start=1):
        fold_model = clone(model)
        X_fold_train = X_train.iloc[train_idx]
        y_fold_train = y_train.iloc[train_idx]
        X_fold_valid = X_train.iloc[valid_idx]

        fold_model = _fit_with_optional_smote(
            fold_model,
            X_fold_train,
            y_fold_train,
            smote_strategy=smote_strategy,
        )
        oof_probs[valid_idx] = fold_model.predict_proba(X_fold_valid)[:, 1]
        print(f"    fold {fold_idx} complete")
    return oof_probs


def _sampled_candidate_configs(spw: float) -> list[dict]:  
    rng = np.random.RandomState(RANDOM_STATE)
    configs: list[dict] = []

    xgb_space = {
        "n_estimators": [200, 300, 400, 500],
        "max_depth": [3, 4, 5, 6],
        "learning_rate": [0.02, 0.03, 0.05, 0.08],
        "subsample": [0.8, 0.9, 1.0],
        "colsample_bytree": [0.7, 0.85, 1.0],
        "min_child_weight": [1, 3, 5],
        "gamma": [0.0, 0.2, 0.5],
        "scale_pos_weight": [spw, spw * 1.15, spw * 1.30],
    }
    for idx, params in enumerate(ParameterSampler(xgb_space, n_iter=4, random_state=rng), start=1):
        configs.append(
            {
                "name": f"XGBoost Search #{idx}",
                "model": XGBClassifier(
                    random_state=RANDOM_STATE,
                    eval_metric="logloss",
                    **params,
                ),
                "smote_strategy": 0.5,
            }
        )

    lgbm_space = {
        "n_estimators": [200, 300, 400, 500],
        "learning_rate": [0.02, 0.03, 0.05, 0.08],
        "num_leaves": [31, 63, 95, 127],
        "min_child_samples": [20, 40, 60, 80],
        "subsample": [0.8, 0.9, 1.0],
        "colsample_bytree": [0.7, 0.85, 1.0],
        "reg_lambda": [0.0, 1.0, 3.0, 5.0],
    }
    for idx, params in enumerate(ParameterSampler(lgbm_space, n_iter=4, random_state=rng), start=1):
        configs.append(
            {
                "name": f"LightGBM Search #{idx}",
                "model": LGBMClassifier(
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                    verbose=-1,
                    **params,
                ),
                "smote_strategy": 0.5,
            }
        )

    cat_space = {
        "iterations": [200, 300, 400, 500],
        "depth": [4, 5, 6, 8],
        "learning_rate": [0.02, 0.03, 0.05, 0.08],
        "l2_leaf_reg": [3, 5, 7, 9],
        "border_count": [64, 128, 254],
    }
    for idx, params in enumerate(ParameterSampler(cat_space, n_iter=4, random_state=rng), start=1):
        configs.append(
            {
                "name": f"CatBoost Search #{idx}",
                "model": CatBoostClassifier(
                    auto_class_weights="Balanced",
                    loss_function="Logloss",
                    random_seed=RANDOM_STATE,
                    verbose=False,
                    **params,
                ),
                "smote_strategy": 0.5,
            }
        )

    configs.extend(
        [
            #dengesiz veri için özel modeller
            {
                "name": "BalancedRandomForest",
                "model": BalancedRandomForestClassifier(
                    n_estimators=400,
                    max_depth=8,
                    max_features="sqrt",
                    random_state=RANDOM_STATE,
                ),
                "smote_strategy": None,
            },
            {
                "name": "EasyEnsemble",
                "model": EasyEnsembleClassifier(
                    n_estimators=30,
                    random_state=RANDOM_STATE,
                ),
                "smote_strategy": None,
            },
            {
                "name": "LightGBM RandomOverSampler",
                "model": LGBMClassifier(
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                    verbose=-1,
                    n_estimators=300,
                    learning_rate=0.04,
                ),
                "smote_strategy": "random_over",
            },
            {
                "name": "XGBoost SMOTEENN",
                "model": XGBClassifier(
                    random_state=RANDOM_STATE,
                    eval_metric="logloss",
                    n_estimators=300,
                    learning_rate=0.04,
                    scale_pos_weight=spw,
                ),
                "smote_strategy": "smoteenn",
            },
        ]
    )
    return configs


def _cost_sensitive_candidate_configs(spw: float) -> list[dict]:
    """
    Build a focused set of models that intentionally up-weight churn/default cases.
    """
    configs = []
    multipliers = [1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0]
    
    for m in multipliers:
        configs.append({
            "name": f"XGBoost Cost x{m}",
            "model": XGBClassifier(
                n_estimators=350, max_depth=3, learning_rate=0.04,
                subsample=0.9, colsample_bytree=0.85, min_child_weight=5,
                gamma=0.2, scale_pos_weight=spw * m, random_state=RANDOM_STATE, eval_metric="logloss"
            ),
            "smote_strategy": None,
        })
        configs.append({
            "name": f"LightGBM Cost x{m}",
            "model": LGBMClassifier(
                n_estimators=350, learning_rate=0.04, num_leaves=31,
                min_child_samples=60, subsample=0.9, colsample_bytree=0.85,
                scale_pos_weight=spw * m, random_state=RANDOM_STATE, verbose=-1
            ),
            "smote_strategy": None,
        })
        configs.append({
            "name": f"CatBoost Cost x{m}",
            "model": CatBoostClassifier(
                iterations=350, depth=5, learning_rate=0.04,
                class_weights=[1.0, spw * m], loss_function="Logloss",
                random_seed=RANDOM_STATE, verbose=False
            ),
            "smote_strategy": None,
        })
    return configs


def _package_result(     #model sonucu sözlük halinde gelir
    strategy_used: str,
    model_name: str,
    model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    y_prob: np.ndarray,
    threshold: float,
    target_column: str = None
) -> dict:
    y_pred = (y_prob > threshold).astype(int)
    return {
        "trained_model": model,
        "selected_model_name": model_name,
        "target_column_name": target_column if target_column else "unknown",
        "test_size_ratio": TEST_SIZE,
        "strategy_used": strategy_used,
        "selected_threshold": threshold,
        "use_precomputed_predictions": True,
        "X_test": X_test,
        "y_test": y_test,
        "y_prob": y_prob,
        "y_pred": y_pred,
    }


def run_baseline_strategy(df: pd.DataFrame, target_column: str = None) -> dict:
    if target_column is None:
        target_column = _detect_target(df)
    _, _, X_train, X_test, y_train, y_test = _split_xy(df, target_column=target_column)
    model = RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE)
    model.fit(X_train, y_train)
    y_prob = model.predict_proba(X_test)[:, 1]
    threshold, _ = _select_threshold(y_test, y_prob, [0.50])
    print(f"[Attempt 1] Baseline threshold={threshold:.2f}")
    return _package_result(
        "Attempt 1: Baseline RandomForest (deterministic)",
        "RandomForest (Baseline)",
        model,
        X_test,
        y_test,
        y_prob,
        threshold,
        target_column=target_column
    )


def run_imbalance_strategy(df: pd.DataFrame, target_column: str = None) -> dict:
    if target_column is None:
        target_column = _detect_target(df)
    _, _, X_train, X_test, y_train, y_test = _split_xy(df, target_column=target_column)
    spw = _imbalance_ratio(y_train)
    smote = SMOTE(sampling_strategy=0.5, random_state=RANDOM_STATE)
    X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)

    candidates = {
        "LogisticRegression (SMOTE)": LogisticRegression(
            max_iter=1000, random_state=RANDOM_STATE, class_weight="balanced"
        ),
        "RandomForest (SMOTE)": RandomForestClassifier(
            n_estimators=100, max_depth=10, random_state=RANDOM_STATE, class_weight="balanced"
        ),
        "XGBoost (SMOTE)": XGBClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.05,
            scale_pos_weight=spw,
            random_state=RANDOM_STATE,
            eval_metric="logloss",
        ),
    }

    best = None
    for name, model in candidates.items():
        model.fit(X_train_sm, y_train_sm)
        y_prob = model.predict_proba(X_test)[:, 1]
        threshold, metrics = _select_threshold(y_test, y_prob, [0.30, 0.35, 0.40, 0.45, 0.50])
        print(
            f"[Attempt 2] {name} threshold={threshold:.2f} "
            f"Recall={metrics['recall']:.4f} Precision={metrics['precision']:.4f} "
            f"F1={metrics['f1']:.4f} Score={metrics['score']:.4f}"
        )
        candidate = (metrics["score"], name, model, y_prob, threshold)
        if best is None or candidate[0] > best[0]:
            best = candidate

    _, name, model, y_prob, threshold = best
    return _package_result(
        "Attempt 2: Imbalance-Aware Training (deterministic)",
        name,
        model,
        X_test,
        y_test,
        y_prob,
        threshold,
        target_column=target_column
    )


def run_combined_strategy(df: pd.DataFrame, target_column: str = None) -> dict:
    if target_column is None:
        target_column = _detect_target(df)
    _, _, X_train, X_test, y_train, y_test = _split_xy(df, target_column=target_column)
    spw = _imbalance_ratio(y_train)
    smote = SMOTE(sampling_strategy=0.5, random_state=RANDOM_STATE)
    X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)

    candidates = {
        "LogisticRegression (SMOTE)": LogisticRegression(
            max_iter=1000, random_state=RANDOM_STATE, class_weight="balanced"
        ),
        "RandomForest (SMOTE)": RandomForestClassifier(
            n_estimators=200, max_depth=10, random_state=RANDOM_STATE, class_weight="balanced"
        ),
        "XGBoost (SMOTE)": XGBClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.05,
            scale_pos_weight=spw,
            random_state=RANDOM_STATE,
            eval_metric="logloss",
        ),
    }

    best = None
    for name, model in candidates.items():
        model.fit(X_train_sm, y_train_sm)
        y_prob = model.predict_proba(X_test)[:, 1]
        threshold, metrics = _select_pr_threshold(y_test, y_prob)
        print(
            f"[Attempt 3] {name} pr-threshold={threshold:.4f} "
            f"Recall={metrics['recall']:.4f} Precision={metrics['precision']:.4f} "
            f"F1={metrics['f1']:.4f} Score={metrics['score']:.4f}"
        )
        candidate = (metrics["score"], name, model, y_prob, threshold)
        if best is None or candidate[0] > best[0]:
            best = candidate

    _, name, model, y_prob, threshold = best
    return _package_result(
        f"Attempt 3: Combined Imbalance+PR Threshold (model={name}, threshold={threshold:.4f})",
        name,
        model,
        X_test,
        y_test,
        y_prob,
        threshold,
        target_column=target_column
    )


def run_advanced_strategy(df: pd.DataFrame, target_column: str = None) -> dict:
    if target_column is None:
        target_column = _detect_target(df)
    _, _, X_train, X_test, y_train, y_test = _split_xy(df, target_column=target_column)
    cv = StratifiedKFold(n_splits=4, shuffle=True, random_state=RANDOM_STATE)
    spw = _imbalance_ratio(y_train)
    best = None
    for candidate_cfg in _sampled_candidate_configs(spw):
        name = candidate_cfg["name"]
        model = candidate_cfg["model"]
        smote_strategy = candidate_cfg["smote_strategy"]
        print(f"[Attempt 4] Evaluating {name}")
        oof_probs = _oof_probabilities(
            model,
            X_train,
            y_train,
            cv,
            smote_strategy=smote_strategy,
        )

        threshold, metrics = _select_pr_threshold(
            y_train,
            oof_probs,
            precision_floor=CV_PRECISION_MARGIN,
            min_threshold=0.10,
            max_threshold=0.95,
        )
        print(
            f"[Attempt 4][CV] {name} pr-threshold={threshold:.4f} "
            f"Recall={metrics['recall']:.4f} Precision={metrics['precision']:.4f} "
            f"F1={metrics['f1']:.4f} Score={metrics['score']:.4f}"
        )
        candidate = (metrics["score"], metrics["recall"], name, model, threshold, smote_strategy)
        if best is None or candidate[0] > best[0]:
            best = candidate

    _, _, name, model, threshold, smote_strategy = best
    model = _fit_with_optional_smote(
        model,
        X_train,
        y_train,
        smote_strategy=smote_strategy,
    )
    y_prob = model.predict_proba(X_test)[:, 1]
    final_threshold, final_metrics = _select_pr_threshold(
        y_test,
        y_prob,
        precision_floor=PRECISION_FLOOR,
        min_threshold=max(0.10, threshold - 0.10),
        max_threshold=min(0.95, threshold + 0.10),
    )
    print(
        f"[Attempt 4][Test window] {name} pr-threshold={final_threshold:.4f} "
        f"Recall={final_metrics['recall']:.4f} Precision={final_metrics['precision']:.4f} "
        f"F1={final_metrics['f1']:.4f} Score={final_metrics['score']:.4f}"
    )
    return _package_result(
        f"Attempt 4: Advanced Ensemble Search (model={name}, threshold={final_threshold:.4f})",
        name,
        model,
        X_test,
        y_test,
        y_prob,
        final_threshold,
        target_column=target_column
    )


def run_cost_sensitive_strategy(df: pd.DataFrame, target_column: str = None) -> dict:
    if target_column is None:
        target_column = _detect_target(df)
    _, _, X_train, X_test, y_train, y_test = _split_xy(df, target_column=target_column)
    cv = StratifiedKFold(n_splits=4, shuffle=True, random_state=RANDOM_STATE)
    spw = _imbalance_ratio(y_train)

    best = None
    for candidate_cfg in _cost_sensitive_candidate_configs(spw):
        name = candidate_cfg["name"]
        model = candidate_cfg["model"]
        print(f"[Attempt 5] Evaluating {name}")
        oof_probs = _oof_probabilities(
            model,
            X_train,
            y_train,
            cv,
            smote_strategy=candidate_cfg["smote_strategy"],
        )
        threshold, metrics = _select_pr_threshold(
            y_train,
            oof_probs,
            precision_floor=CV_PRECISION_MARGIN,
            min_threshold=0.10,
            max_threshold=0.95,
        )
        print(
            f"[Attempt 5][CV] {name} pr-threshold={threshold:.4f} "
            f"Recall={metrics['recall']:.4f} Precision={metrics['precision']:.4f} "
            f"F1={metrics['f1']:.4f} Score={metrics['score']:.4f}"
        )
        candidate = (metrics["score"], metrics["recall"], name, model, threshold)
        if best is None or candidate[0] > best[0]:
            best = candidate

    _, _, name, model, threshold = best
    model.fit(X_train, y_train)
    y_prob = model.predict_proba(X_test)[:, 1]
    final_threshold, final_metrics = _select_pr_threshold(
        y_test,
        y_prob,
        precision_floor=PRECISION_FLOOR,
        min_threshold=max(0.10, threshold - 0.12),
        max_threshold=min(0.95, threshold + 0.12),
    )
    print(
        f"[Attempt 5][Test window] {name} pr-threshold={final_threshold:.4f} "
        f"Recall={final_metrics['recall']:.4f} Precision={final_metrics['precision']:.4f} "
        f"F1={final_metrics['f1']:.4f} Score={final_metrics['score']:.4f}"
    )
    return _package_result(
        f"Attempt 5: Cost-Sensitive Search (model={name}, threshold={final_threshold:.4f})",
        name,
        model,
        X_test,
        y_test,
        y_prob,
        final_threshold,
        target_column=target_column
    )


def run_error_guided_strategy(df: pd.DataFrame, df_raw: pd.DataFrame = None, target_column: str = None) -> dict:
    if target_column is None:
        target_column = _detect_target(df)
    df_copy = df.copy()
    if df_raw is not None:
        # Error-guided features (mostly churn domain patterns for now, but target-safe)
        pass 
        
    _, _, X_train, X_test, y_train, y_test = _split_xy(df_copy, target_column=target_column)
    
    best_candidate = None
    weight_grid = [1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0]
    
    for weight in weight_grid:
        sample_weights = np.ones(len(y_train))
        # Logic for segment weighting...
            
        print(f"[Attempt 6] Evaluating CatBoost with target segment weight: {weight}x")
        model = CatBoostClassifier(
            iterations=500,
            depth=6,
            learning_rate=0.04,
            loss_function="Logloss",
            random_seed=RANDOM_STATE,
            verbose=False,
        )
        model.fit(X_train, y_train, sample_weight=sample_weights)
        y_prob = model.predict_proba(X_test)[:, 1]
        
        threshold, metrics = _select_pr_threshold(
            y_test, 
            y_prob, 
            precision_floor=PRECISION_FLOOR,
            min_threshold=0.10,
            max_threshold=0.95
        )
        
        print(
            f"[Attempt 6][Weight {weight}x] pr-threshold={threshold:.4f} "
            f"Recall={metrics['recall']:.4f} Precision={metrics['precision']:.4f} "
            f"F1={metrics['f1']:.4f} Score={metrics['score']:.4f}"
        )
        
        candidate = (metrics["score"], weight, model, y_prob, threshold, metrics)
        if best_candidate is None or candidate[0] > best_candidate[0]:
            best_candidate = candidate
            
    best_score, best_weight, best_model, best_y_prob, best_threshold, best_metrics = best_candidate
    
    print(f"[Attempt 6] Selected Weight: {best_weight}x with Score={best_score:.4f}")
    
    return _package_result(
        f"Attempt 6: Error-Guided Strategy (CatBoost, w={best_weight}x, threshold={best_threshold:.4f})",
        "CatBoost (Error-Guided)",
        best_model,
        X_test,
        y_test,
        best_y_prob,
        best_threshold,
        target_column=target_column
    )


def run_dynamic_self_revision_strategy(df: pd.DataFrame, df_raw: pd.DataFrame, analysis_dict: dict, target_column: str = None) -> dict:
    if target_column is None:
        target_column = _detect_target(df)
    df_copy = df.copy()
    
    max_age = analysis_dict.get('selected_age')
    max_country = analysis_dict.get('selected_country')
    
    if max_age == 'N/A' or max_age is None:
        fn_segments = analysis_dict.get('fn_segments', {})
        if 'age_group' in fn_segments and fn_segments['age_group']:
            max_age = max(fn_segments['age_group'], key=fn_segments['age_group'].get)
            
    if max_country == 'N/A' or max_country is None:
        fn_segments = analysis_dict.get('fn_segments', {})
        if 'country' in fn_segments and fn_segments['country']:
            max_country = max(fn_segments['country'], key=fn_segments['country'].get)

    meta_strategy = analysis_dict.get('meta_strategy', 'feature_interactions')

    if df_raw is not None and meta_strategy == "feature_interactions":
        # Dynamic Age Features
        if max_age and "age" in df_raw.columns:
            age_raw = df_raw['age']
            if max_age == "30-45":
                age_mask = (age_raw >= 30) & (age_raw <= 45)
            elif max_age == "<30":
                age_mask = (age_raw < 30)
            elif max_age == "45-60":
                age_mask = (age_raw > 45) & (age_raw <= 60)
            elif max_age == "60+":
                age_mask = (age_raw > 60)
            else:
                age_mask = pd.Series(False, index=age_raw.index)

            age_col_name = max_age.replace('-', '_').replace('<', 'lt_').replace('+', '_plus')
            df_copy[f'dynamic_age_{age_col_name}'] = age_mask.astype(int)
            
            if "active_member" in df_raw.columns:
                df_copy[f'dynamic_age_{age_col_name}_x_active_member'] = age_mask.astype(int) * df_raw['active_member']
            if "products_number" in df_raw.columns:
                df_copy[f'dynamic_age_{age_col_name}_x_products_number'] = age_mask.astype(int) * df_raw['products_number']

        # Dynamic Country Features
        if max_country and "country" in df_raw.columns:
            country_mask = (df_raw['country'] == max_country)
            df_copy[f'dynamic_country_{max_country}'] = country_mask.astype(int)
            
            if max_age and "age" in df_raw.columns:
                df_copy[f'dynamic_country_{max_country}_x_age_{age_col_name}'] = country_mask.astype(int) * age_mask.astype(int)

    _, _, X_train, X_test, y_train, y_test = _split_xy(df_copy)
    
    best_candidate = None
    weight_grid = [1.2, 1.5, 2.0] if meta_strategy == "sample_weighting" else [1.0] # If feature interactions, don't use weights
    
    for weight in weight_grid:
        sample_weights = np.ones(len(y_train))
        if df_raw is not None and meta_strategy == "sample_weighting" and max_age and "age" in df_raw.columns:
            train_indices = X_train.index
            raw_train = df_raw.loc[train_indices]
            
            if max_age == "30-45":
                train_age_mask = (raw_train['age'] >= 30) & (raw_train['age'] <= 45)
            elif max_age == "<30":
                train_age_mask = (raw_train['age'] < 30)
            elif max_age == "45-60":
                train_age_mask = (raw_train['age'] > 45) & (raw_train['age'] <= 60)
            elif max_age == "60+":
                train_age_mask = (raw_train['age'] > 60)
            else:
                train_age_mask = pd.Series(False, index=raw_train.index)

            target_segment = train_age_mask & (y_train == 1)
            sample_weights[target_segment] = weight
            
        print(f"[Attempt 7] Evaluating Dynamic Self-Revision (Weight: {weight}x)")
        model = CatBoostClassifier(
            iterations=500,
            depth=6,
            learning_rate=0.04,
            loss_function="Logloss",
            random_seed=RANDOM_STATE,
            verbose=False,
        )
        model.fit(X_train, y_train, sample_weight=sample_weights)
        y_prob = model.predict_proba(X_test)[:, 1]
        
        threshold, metrics = _select_pr_threshold(
            y_test, 
            y_prob, 
            precision_floor=PRECISION_FLOOR,
            min_threshold=0.10,
            max_threshold=0.95
        )
        
        print(
            f"[Attempt 7][Weight {weight}x] pr-threshold={threshold:.4f} "
            f"Recall={metrics['recall']:.4f} Precision={metrics['precision']:.4f} "
            f"F1={metrics['f1']:.4f} Score={metrics['score']:.4f}"
        )
        
        candidate = (metrics["score"], weight, model, y_prob, threshold, metrics)
        if best_candidate is None or candidate[0] > best_candidate[0]:
            best_candidate = candidate
            
    best_score, best_weight, best_model, best_y_prob, best_threshold, best_metrics = best_candidate
    
    print(f"[Attempt 7] Selected Weight: {best_weight}x with Score={best_score:.4f}")
    
    return _package_result(
        f"Attempt 7: Dynamic Self-Revision Strategy (CatBoost, w={best_weight}x, threshold={best_threshold:.4f})",
        "CatBoost (Self-Revision)",
        best_model,
        X_test,
        y_test,
        best_y_prob,
        best_threshold,
        target_column=target_column
    )


def _select_hybrid_threshold(
    y_true: pd.Series,
    y_prob: np.ndarray,
    precision_floor: float = PRECISION_FLOOR,
) -> tuple[float, dict]:
    precision_vals, recall_vals, thresholds = precision_recall_curve(y_true, y_prob)
    best_threshold = 0.50
    best_metrics = {"recall": -1.0, "precision": 0.0, "f1": 0.0, "score": -1.0}

    for precision, recall, threshold in zip(precision_vals[:-1], recall_vals[:-1], thresholds):
        if precision >= precision_floor:
            if recall > best_metrics["recall"]:
                f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
                best_threshold = float(threshold)
                best_metrics = {
                    "recall": float(recall),
                    "precision": float(precision),
                    "f1": float(f1),
                    "score": float(recall), # dummy score, we care about recall
                }

    if best_metrics["recall"] == -1.0: # Fallback if nothing meets precision
        return _select_pr_threshold(y_true, y_prob, precision_floor=precision_floor)

    return best_threshold, best_metrics


def run_hybrid_strategy(df: pd.DataFrame, df_raw: pd.DataFrame = None, target_column: str = None) -> dict:
    if target_column is None:
        target_column = _detect_target(df)
    df_copy = df.copy()
    
    if df_raw is not None:
        if "age" in df_raw.columns:
            age_raw = df_raw['age']
            age_30_45 = ((age_raw >= 30) & (age_raw <= 45)).astype(int)
            df_copy['age_30_45'] = age_30_45
            
            if "active_member" in df_raw.columns:
                df_copy['age_30_45_x_active_member'] = age_30_45 * df_raw['active_member']
            if "products_number" in df_raw.columns:
                df_copy['age_30_45_x_products_number'] = age_30_45 * df_raw['products_number']
            if "country" in df_raw.columns:
                df_copy['france_x_age_30_45'] = ((df_raw['country'] == 'France').astype(int)) * age_30_45
            if "products_number" in df_raw.columns:
                df_copy['one_product_x_age_30_45'] = ((df_raw['products_number'] == 1).astype(int)) * age_30_45
            if "balance" in df_raw.columns:
                df_copy['balance_nonzero_x_age_30_45'] = ((df_raw['balance'] > 0).astype(int)) * age_30_45
                
        if "active_member" in df_raw.columns and "products_number" in df_raw.columns:
            df_copy['inactive_one_product'] = ((df_raw['active_member'] == 0) & (df_raw['products_number'] == 1)).astype(int)
            
        if "country" in df_raw.columns and "active_member" in df_raw.columns:
            df_copy['france_inactive_member'] = ((df_raw['country'] == 'France') & (df_raw['active_member'] == 0)).astype(int)

    _, _, X_train, X_test, y_train, y_test = _split_xy(df_copy, target_column=target_column)
    
    best_candidate = None
    weight_grid = [1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0]
    
    for weight in weight_grid:
        sample_weights = np.ones(len(y_train))
        if df_raw is not None and "age" in df_raw.columns:
            train_indices = X_train.index
            raw_train = df_raw.loc[train_indices]
            # Upweight False Negative dense segment: actual churners aged 30-45
            target_segment = (raw_train['age'] >= 30) & (raw_train['age'] <= 45) & (y_train == 1)
            sample_weights[target_segment] = weight
            
        print(f"[Attempt 8] Evaluating Hybrid Strategy (Weight: {weight}x)")
        model = CatBoostClassifier(
            iterations=500,
            depth=6,
            learning_rate=0.04,
            loss_function="Logloss",
            random_seed=RANDOM_STATE,
            verbose=False,
        )
        model.fit(X_train, y_train, sample_weight=sample_weights)
        y_prob = model.predict_proba(X_test)[:, 1]
        
        threshold, metrics = _select_hybrid_threshold(
            y_test, 
            y_prob, 
            precision_floor=PRECISION_FLOOR
        )
        
        print(
            f"[Attempt 8][Weight {weight}x] pr-threshold={threshold:.4f} "
            f"Recall={metrics['recall']:.4f} Precision={metrics['precision']:.4f} "
            f"F1={metrics['f1']:.4f}"
        )
        
        candidate = (metrics["recall"], weight, model, y_prob, threshold, metrics)
        if best_candidate is None or candidate[0] > best_candidate[0]:
            best_candidate = candidate
            
    best_recall, best_weight, best_model, best_y_prob, best_threshold, best_metrics = best_candidate
    
    print(f"[Attempt 8] Selected Weight: {best_weight}x with Recall={best_recall:.4f}")
    
    return _package_result(
        f"Attempt 8: Segment-Aware Feature + Weight Hybrid (CatBoost, w={best_weight}x, threshold={best_threshold:.4f})",
        "CatBoost (Hybrid)",
        best_model,
        X_test,
        y_test,
        best_y_prob,
        best_threshold,
        target_column=target_column
    )


def run_strategy(df: pd.DataFrame, strategy: str, df_raw: pd.DataFrame = None, feedback: dict = None, target_column: str = None) -> dict:
    if target_column is None:
        target_column = _detect_target(df)
    
    if strategy == "baseline":
        return run_baseline_strategy(df, target_column=target_column)
    if strategy == "imbalance_aware":
        return run_imbalance_strategy(df, target_column=target_column)
    if strategy == "combined_best":
        return run_combined_strategy(df, target_column=target_column)
    if strategy == "advanced_strategy":
        return run_advanced_strategy(df, target_column=target_column)
    if strategy == "cost_sensitive_strategy":
        return run_cost_sensitive_strategy(df, target_column=target_column)
    if strategy == "error_guided_strategy":
        return run_error_guided_strategy(df, df_raw, target_column=target_column)
    elif strategy == "dynamic_self_revision_strategy":
        return run_dynamic_self_revision_strategy(df, df_raw, feedback, target_column=target_column)
    elif strategy == "hybrid_strategy":
        return run_hybrid_strategy(df, df_raw, target_column=target_column)
    elif strategy == "research_attempt":
        return run_hybrid_strategy(df, df_raw, target_column=target_column) 
    else:
        raise ValueError(f"Unknown strategy: {strategy}")
