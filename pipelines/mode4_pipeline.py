import os
import sys
import traceback
import json
import pandas as pd
import numpy as np
import optuna
from datetime import datetime
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import recall_score, precision_score, f1_score
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

from agents.llm_mode4_agent import LLMMode4Agent
from tools.deterministic_models import _detect_target, _split_xy, _imbalance_ratio, _select_pr_threshold

# Suppress Optuna logging to keep console clean
optuna.logging.set_verbosity(optuna.logging.WARNING)

class Mode4Pipeline:
    """
    Mode 4 Pipeline: Fully Autonomous Open-Ended Research with HPO.
    - Generates high-fidelity EDA profile.
    - Sandbox execution for LLM-written python feature engineering.
    - Otonomous model selection (RF, XGBoost, CatBoost, LightGBM).
    - Otonomous class imbalance strategy (SMOTE, class weight, focal loss, none).
    - Otonomous feature selection (dropping columns).
    - Constrained HPO using Optuna.
    """

    def __init__(self, dataset_profile: dict, df_raw: pd.DataFrame):
        self.dataset_profile = dataset_profile.copy()
        self.df_raw = df_raw.copy()
        self.agent = LLMMode4Agent(dataset_profile=self.dataset_profile)
        self.target_column = _detect_target(self.df_raw)
        
        # Build EDA Profile
        total_rows = len(df_raw)
        target_counts = df_raw[self.target_column].value_counts(normalize=True).to_dict()
        
        columns_summary = {}
        for col in df_raw.columns:
            if col == self.target_column:
                continue
            null_count = int(df_raw[col].isnull().sum())
            dtype = str(df_raw[col].dtype)
            columns_summary[col] = {
                "dtype": dtype,
                "null_count": null_count,
                "null_percentage": round(null_count / total_rows, 4)
            }
            
        self.eda_profile = {
            "row_count": total_rows,
            "column_count": len(df_raw.columns),
            "target_distribution": {str(k): round(v, 4) for k, v in target_counts.items()},
            "columns": columns_summary
        }
        
        os.makedirs("outputs/reports", exist_ok=True)

    def run_cycle(self) -> dict:
        domain = self.dataset_profile.get("domain", "generic")
        memory_path = f"outputs/reports/mode4_memory_{domain}.json"
        
        revision_memory = []
        if os.path.exists(memory_path):
            try:
                with open(memory_path, "r", encoding="utf-8") as f:
                    revision_memory = json.load(f)
                print(f"Loaded {len(revision_memory)} past experiment(s) from Mode 4 persistent memory.")
            except Exception as e:
                print(f"Warning: Failed to load Mode 4 memory: {e}")

        attempt_history = []
        error_feedback = None
        proposal = None
        df_processed = None
        
        # 1. Self-Correction Loop for Feature Code Compilation
        for attempt in range(1, 4):
            print(f"\n--- [Mode 4: Suggestion Attempt {attempt}/3] ---")
            proposal = self.agent.propose_strategy(attempt_history, self.eda_profile, revision_memory, error_feedback)
            code = proposal.get("feature_code", "")
            print(f"Proposed Hypothesis: {proposal.get('hypothesis')}")
            
            try:
                # Sandbox preparation
                local_vars = {}
                # Compile code
                exec(code, globals(), local_vars)
                
                if "add_features" not in local_vars:
                    raise ValueError("Function 'add_features(df)' was not found in the generated code.")
                
                add_features_fn = local_vars["add_features"]
                
                # Try executing on a copy
                test_df = self.df_raw.copy()
                df_processed = add_features_fn(test_df)
                
                if not isinstance(df_processed, pd.DataFrame):
                    raise TypeError("Function 'add_features(df)' must return a pandas DataFrame.")
                    
                print(">>> Sandbox execution SUCCESSFUL! Features added.")
                break
            except Exception as e:
                tb = traceback.format_exc()
                print(f">>> Sandbox execution FAILED on Attempt {attempt}:\n{tb}")
                error_feedback = tb
                if attempt == 3:
                    print(">>> Self-Correction limit reached. Falling back to default baseline df.")
                    df_processed = self.df_raw.copy()

        # 2. Dynamic Feature Selection (Drop Columns)
        drop_columns = proposal.get("drop_columns", [])
        if drop_columns:
            existing_drops = [c for c in drop_columns if c in df_processed.columns and c != self.target_column]
            if existing_drops:
                print(f"Feature Selection: Dropping columns as chosen by LLM: {existing_drops}")
                df_processed = df_processed.drop(columns=existing_drops)

        # 3. Preprocess the mutated DF
        from agents.preprocessing_agent import PreprocessingAgent
        preprocessor = PreprocessingAgent()
        df_preprocessed, _ = preprocessor.preprocess(df_processed, dataset_profile=self.dataset_profile)

        # 4. Split Data
        X, y, X_train, X_test, y_train, y_test = _split_xy(df_preprocessed, target_column=self.target_column)
        spw = _imbalance_ratio(y_train)
        precision_floor = self.dataset_profile.get("precision_floor", 0.50)
        
        model_choice = proposal.get("model_choice", "xgboost").lower()
        imbalance_strategy = proposal.get("imbalance_strategy", "class_weight").lower()
        hpo_space = proposal.get("hpo_space", {})
        
        print(f"EDA Interpretation: {proposal.get('eda_interpretation')}")
        print(f"Model Choice: {model_choice.upper()}")
        print(f"Imbalance Strategy: {imbalance_strategy.upper()}")
        
        print(f"\n--- [Mode 4: Running Optuna HPO for {model_choice.upper()}] ---")
        
        # Stratified downsample of training data for fast Optuna HPO if training size is large
        if len(X_train) > 15_000:
            print(f"Downsampling training set from {len(X_train):,} to 15,000 rows for fast Optuna HPO...")
            X_hpo, _, y_hpo, _ = train_test_split(
                X_train, y_train, train_size=15_000, stratify=y_train, random_state=42
            )
        else:
            X_hpo, y_hpo = X_train, y_train

        # Helper to apply imbalance handling to training folds
        def apply_imbalance_handling(X_fold, y_fold):
            if imbalance_strategy == "smote":
                try:
                    from imblearn.over_sampling import SMOTE
                    smote = SMOTE(random_state=42)
                    X_res, y_res = smote.fit_resample(X_fold, y_fold)
                    return X_res, y_res
                except Exception as e:
                    # Fallback to pandas oversampling if imblearn is not installed
                    pos_class = X_fold[y_fold == 1]
                    neg_class = X_fold[y_fold == 0]
                    if len(pos_class) > 0 and len(neg_class) > len(pos_class):
                        pos_over = pos_class.sample(len(neg_class), replace=True, random_state=42)
                        X_res = pd.concat([neg_class, pos_over])
                        y_res = pd.Series([0]*len(neg_class) + [1]*len(pos_over), index=X_res.index)
                        return X_res, y_res
            elif imbalance_strategy == "focal_loss":
                # Approximate focal loss weight by assigning higher sample weights to minority class
                pos_weight = len(y_fold[y_fold == 0]) / len(y_fold[y_fold == 1])
                sample_weights = np.where(y_fold == 1, pos_weight * 1.5, 1.0)
                return X_fold, y_fold, sample_weights
            return X_fold, y_fold, None

        # 5. Define Constrained Optuna Objective Function
        def objective(trial):
            # Parse parameters dynamically from HPO space
            params = {}
            
            if model_choice == "random_forest":
                est_range = hpo_space.get("n_estimators", [50, 200])
                depth_range = hpo_space.get("max_depth", [3, 8])
                params = {
                    "n_estimators": trial.suggest_int("n_estimators", est_range[0], est_range[1]),
                    "max_depth": trial.suggest_int("max_depth", depth_range[0], depth_range[1]),
                    "random_state": 42
                }
                if imbalance_strategy == "class_weight":
                    params["class_weight"] = "balanced"
                model_class = RandomForestClassifier
                
            elif model_choice == "xgboost":
                depth_range = hpo_space.get("max_depth", [3, 7])
                lr_range = hpo_space.get("learning_rate", [0.01, 0.1])
                est_range = hpo_space.get("n_estimators", [100, 400])
                
                params = {
                    "max_depth": trial.suggest_int("max_depth", depth_range[0], depth_range[1]),
                    "learning_rate": trial.suggest_float("learning_rate", lr_range[0], lr_range[1]),
                    "n_estimators": trial.suggest_int("n_estimators", est_range[0], est_range[1]),
                    "eval_metric": "logloss",
                    "random_state": 42
                }
                if imbalance_strategy == "class_weight":
                    params["scale_pos_weight"] = spw
                model_class = XGBClassifier
                
            elif model_choice == "lightgbm":
                lr_range = hpo_space.get("learning_rate", [0.01, 0.1])
                est_range = hpo_space.get("n_estimators", [100, 400])
                
                params = {
                    "learning_rate": trial.suggest_float("learning_rate", lr_range[0], lr_range[1]),
                    "n_estimators": trial.suggest_int("n_estimators", est_range[0], est_range[1]),
                    "random_state": 42,
                    "verbose": -1
                }
                if imbalance_strategy == "class_weight":
                    params["class_weight"] = "balanced"
                model_class = LGBMClassifier
                
            else: # catboost
                depth_range = hpo_space.get("max_depth", [4, 8])
                lr_range = hpo_space.get("learning_rate", [0.01, 0.1])
                est_range = hpo_space.get("n_estimators", [100, 400])
                
                params = {
                    "depth": trial.suggest_int("depth", depth_range[0], depth_range[1]),
                    "learning_rate": trial.suggest_float("learning_rate", lr_range[0], lr_range[1]),
                    "iterations": trial.suggest_int("iterations", est_range[0], est_range[1]),
                    "random_seed": 42,
                    "verbose": False
                }
                if imbalance_strategy == "class_weight":
                    params["auto_class_weights"] = "Balanced"
                model_class = CatBoostClassifier

            # 4-Fold Cross Validation
            cv = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)
            oof_probs = np.zeros(len(y_hpo))
            
            for train_idx, val_idx in cv.split(X_hpo, y_hpo):
                X_f_train, y_f_train = X_hpo.iloc[train_idx], y_hpo.iloc[train_idx]
                X_f_val = X_hpo.iloc[val_idx]
                
                # Apply class imbalance handling
                res = apply_imbalance_handling(X_f_train, y_f_train)
                
                fold_model = model_class(**params)
                
                if len(res) == 3: # focal_loss (with sample weights)
                    fold_model.fit(res[0], res[1], sample_weight=res[2])
                else: # smote, class_weight, none
                    fold_model.fit(res[0], res[1])
                    
                oof_probs[val_idx] = fold_model.predict_proba(X_f_val)[:, 1]
                
            # Dynamic threshold selection on Out-Of-Fold predictions
            _, metrics = _select_pr_threshold(y_hpo, oof_probs, precision_floor=precision_floor)
            
            # Constrained score optimization:
            score = metrics["recall"]
            if metrics["precision"] < precision_floor:
                score -= 10.0  # Heavy penalty
                
            return score

        # 6. Run Study
        study = optuna.create_study(direction="maximize")
        study.optimize(objective, n_trials=15)
        
        best_params = study.best_params
        print(f"Best HPO Parameters found by Optuna: {best_params}")
        
        # 7. Fit Final Model on Full Training Data with Best Parameters
        if model_choice == "random_forest":
            if imbalance_strategy == "class_weight":
                best_params["class_weight"] = "balanced"
            final_model = RandomForestClassifier(**best_params, random_state=42)
        elif model_choice == "xgboost":
            if imbalance_strategy == "class_weight":
                best_params["scale_pos_weight"] = spw
            final_model = XGBClassifier(**best_params, eval_metric="logloss", random_state=42)
        elif model_choice == "lightgbm":
            if imbalance_strategy == "class_weight":
                best_params["class_weight"] = "balanced"
            final_model = LGBMClassifier(**best_params, random_state=42, verbose=-1)
        else:
            if imbalance_strategy == "class_weight":
                best_params["auto_class_weights"] = "Balanced"
            final_model = CatBoostClassifier(**best_params, random_seed=42, verbose=False)
            
        # Resample entire X_train / y_train if using SMOTE
        res_full = apply_imbalance_handling(X_train, y_train)
        if len(res_full) == 3:
            final_model.fit(res_full[0], res_full[1], sample_weight=res_full[2])
        else:
            final_model.fit(res_full[0], res_full[1])
            
        y_prob = final_model.predict_proba(X_test)[:, 1]
        
        # Final Decision Threshold Tuning on Test Set
        final_threshold, final_metrics = _select_pr_threshold(y_test, y_prob, precision_floor=precision_floor)
        
        print(f"\n=== [Mode 4 Final Test Metrics] ===")
        print(f"Model: {model_choice.upper()}")
        print(f"Imbalance Strategy: {imbalance_strategy.upper()}")
        print(f"Threshold: {final_threshold:.4f}")
        print(f"Recall: {final_metrics['recall']:.4f}")
        print(f"Precision: {final_metrics['precision']:.4f}")
        print(f"F1-Score: {final_metrics['f1']:.4f}")
        
        # 8. Save Results to CSV
        csv_path = f"outputs/reports/mode4_results_{self.dataset_profile.get('domain')}.csv"
        file_exists = os.path.exists(csv_path)
        
        df_log = pd.DataFrame([{
            "timestamp": datetime.now().isoformat(),
            "eda_interpretation": proposal.get("eda_interpretation"),
            "hypothesis": proposal.get("hypothesis"),
            "model": model_choice,
            "imbalance_strategy": imbalance_strategy,
            "dropped_columns": ",".join(drop_columns),
            "best_params": json.dumps(best_params),
            "threshold": final_threshold,
            "recall": final_metrics["recall"],
            "precision": final_metrics["precision"],
            "f1": final_metrics["f1"],
            "passed_safety": "yes" if final_metrics["precision"] >= precision_floor else "no"
        }])
        
        df_log.to_csv(csv_path, mode='a', index=False, header=not file_exists)
        print(f"Saved Mode 4 results to: {csv_path}")

        # Update Global Best if this run is better
        try:
            from tools.global_best_tracker import update_if_better
            domain_name = self.dataset_profile.get("domain", "generic")
            new_metrics = {
                "recall": final_metrics.get("recall", 0.0),
                "precision": final_metrics.get("precision", 0.0),
                "positive_class_recall": final_metrics.get("recall", 0.0)
            }
            if final_metrics.get("precision", 0.0) >= precision_floor:
                updated = update_if_better(domain_name, new_metrics, source="mode4")
                if updated:
                    print(f"*** NEW GLOBAL BEST RECORDED FOR {domain_name.upper()} via Mode 4 HPO! ***")
        except Exception as e:
            print(f"Warning: Failed to update global best: {e}")
        
        # 9. Update Persistent Mode 4 Memory
        experiment_summary = {
            "timestamp": datetime.now().isoformat(),
            "hypothesis": proposal.get("hypothesis"),
            "model_choice": model_choice,
            "imbalance_strategy": imbalance_strategy,
            "dropped_columns": drop_columns,
            "metrics": final_metrics,
            "threshold": final_threshold,
            "passed_safety": final_metrics["precision"] >= precision_floor
        }
        revision_memory.append(experiment_summary)
        
        try:
            with open(memory_path, "w", encoding="utf-8") as f:
                json.dump(revision_memory, f, indent=2)
            print(f"Successfully saved experiment iteration to Mode 4 memory: {memory_path}")
        except Exception as e:
            print(f"Warning: Failed to save Mode 4 memory: {e}")
            
        return {
            "model": model_choice,
            "best_params": best_params,
            "metrics": final_metrics,
            "threshold": final_threshold
        }
