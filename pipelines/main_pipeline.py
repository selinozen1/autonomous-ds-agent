import os
import json
from datetime import datetime
from tools.data_loader import load_csv
from agents.eda_agent import EDAAgent
from agents.preprocessing_agent import PreprocessingAgent
from agents.feature_agent import FeatureAgent
from agents.model_agent import ModelAgent
from agents.evaluation_agent import EvaluationAgent
from agents.critic_agent import CriticAgent
from agents.error_analysis_agent import ErrorAnalysisAgent
from agents.strategy_revision_agent import StrategyRevisionAgent
from tools.deterministic_validator import DeterministicValidator

STRATEGIES = {
    0: "baseline",
    1: "imbalance_aware",
    2: "combined_best",
    3: "advanced_strategy",
    4: "cost_sensitive_strategy",
    5: "error_guided_strategy",
    6: "dynamic_self_revision_strategy",
    7: "hybrid_strategy",
}

class MainPipeline:                       #kaÃ§ farklÄ± deneme
    def __init__(self, dataset_path: str, max_retries: int = 7, target_metric: float = 0.80,
                 dataset_profile: dict = None, model: str = None):
        self.dataset_path = dataset_path
        self.max_retries = max_retries
        self.target_metric = target_metric
        self.dataset_profile = dataset_profile or {}

        # Read dynamic config from profile
        self.target_column = self.dataset_profile.get("target_column", "churn")
        self.domain = self.dataset_profile.get("domain", "churn")
        self.precision_floor = self.dataset_profile.get("precision_floor", 0.55)
        self.recall_target = self.dataset_profile.get("recall_target", target_metric)
        self.report_path = self.dataset_profile.get("report_path", "outputs/reports/final_report.txt")

        # Dataset-aware deterministic validator
        self.validator = DeterministicValidator(self.dataset_profile)

        self.eda_agent = EDAAgent()
        self.preprocessing_agent = PreprocessingAgent()
        self.feature_agent = FeatureAgent()
        self.model_agent = ModelAgent()
        self.evaluation_agent = EvaluationAgent()
        self.critic_agent = CriticAgent(dataset_profile=self.dataset_profile)
        self.error_analysis_agent = ErrorAnalysisAgent()
        self.strategy_revision_agent = StrategyRevisionAgent()
        self.feedback_motifs = []  # Track recurring feedback patterns across attempts
        self.df_raw = None # To keep original features for error analysis
        self.attempt_state = {}     #geÃ§ici bilgiler tutulur  y_pred,y_prob,threshold,confusion matrix
        self.pipeline_meta = {}

#eski modelden kalan verileri siler
    def _reset_attempt_state(self):
        """
        Clear model/evaluation artifacts that should never leak across retries.
        Keeps dataset-level state (such as df) intact while removing stale predictions.
        """
        #yenilenmesi gerekenler
        stale_keys = [
            'evaluation_metrics',
            'main_metric',
            'selected_model_name',
            'strategy_used',
            'selected_threshold',
            'trained_model',
            'X_train',
            'X_test',
            'y_train',
            'y_test',
            'y_pred',
            'y_prob',
            'y_prob_final',
            'class_distribution',
            'target_column_name',
            'test_size_ratio',
            'use_precomputed_predictions',
        ]
        #eski bilgileri siler
        self.attempt_state = {key: value for key, value in self.attempt_state.items() if key not in stale_keys}

#sayÄ±sal metriklerden karar veriyor
    def _extract_feedback_motifs(self, metrics: dict, attempt: int) -> list[str]:
        """
        Metric-based feedback motif extractor.
        Derives motifs from actual recall/precision values â€” NOT from LLM text keywords.
        Does NOT change strategy â€” only logs for traceability.
        """
        motifs = []
        # Use positive_class_recall generically; churn_recall is kept for backward compat
        churn_recall = metrics.get('positive_class_recall') or metrics.get('churn_recall', 0.0) or 0.0
        precision    = metrics.get('precision', 0.0) or 0.0
        f1           = metrics.get('f1_score', 0.0) or 0.0

        if churn_recall < 0.70:
            motifs.append("low_recall")
        if precision < self.precision_floor:
            motifs.append("low_precision")
        if churn_recall < 0.70 and precision < self.precision_floor:
            motifs.append("both_metrics_failing")
        if precision >= self.precision_floor and churn_recall < self.recall_target:
            motifs.append("precision_ok_recall_low")
        if churn_recall >= self.recall_target and precision < self.precision_floor:
            motifs.append("recall_ok_precision_low")

        print(f"  [FEEDBACK AUDIT] Attempt {attempt}: "
              f"Recall={churn_recall:.4f}, Precision={precision:.4f}, F1={f1:.4f}")
        if motifs:
            print(f"  [FEEDBACK AUDIT] Attempt {attempt} motifs: {', '.join(motifs)}")
        self.feedback_motifs.extend(motifs)
        return motifs

#en iyi modeli secer (validator-aware)
    def _rank_attempt_by_business_rules(self, metrics: dict, global_best_metrics: dict = None):
        """
        Rank attempts using DeterministicValidator adaptive floor.
        """
        gbm = global_best_metrics or {}
        best_precision = float(gbm.get('precision', 0.0) or 0.0)
        active_floor = self.validator.compute_active_floor(best_precision)
        return self.validator.rank(metrics, self.recall_target, active_floor)

#neden o model secildi
    def _build_selection_rationale(self, best_attempt_data: dict, attempt_log: list[dict]) -> str | None:
        """
        Build a short human-readable explanation for why the final fallback was selected.
        References the adaptive precision floor used by the validator, not the fixed config floor.
        """
        if not best_attempt_data or not attempt_log:
            return None

        best_strategy = best_attempt_data.get("strategy_used")
        best_policy = best_attempt_data.get("selection_policy")
        best_metrics = best_attempt_data.get("metrics", {})
        best_recall = best_metrics.get("positive_class_recall") or best_metrics.get("churn_recall")
        best_precision = best_metrics.get("precision")

        # Use the active adaptive floor that was actually applied by the validator.
        # Falls back to self.precision_floor (config) if not recorded.
        active_floor = best_attempt_data.get("active_precision_floor", self.precision_floor)

        if best_policy != "precision_safe_fallback":
            return None

        higher_recall_attempts = []
        for entry in attempt_log:
            recall = entry.get("recall") or entry.get("churn_recall")
            precision = entry.get("precision")
            strategy = entry.get("strategy")
            if (
                isinstance(recall, float)
                and isinstance(precision, float)
                and strategy != best_strategy
                and recall > (best_recall or 0.0)
                and precision < active_floor
            ):
                higher_recall_attempts.append((strategy, recall, precision))

        if higher_recall_attempts:
            top_strategy, top_recall, top_precision = max(higher_recall_attempts, key=lambda item: item[1])
            return (
                f"{top_strategy} achieved slightly higher recall ({top_recall:.4f}) but failed the "
                f"adaptive precision safety floor (precision={top_precision:.4f} < floor={active_floor:.4f}). Therefore, "
                f"{best_strategy} was selected as the best business-safe fallback because it met the "
                f"adaptive precision floor ({active_floor:.4f}) while delivering recall={best_recall:.4f}."
            )

        if best_recall is not None and best_precision is not None:
            return (
                f"{best_strategy} was selected as the best business-safe fallback because it met the "
                f"adaptive precision safety floor (precision={best_precision:.4f} >= floor={active_floor:.4f}) "
                f"and delivered the highest recall among valid candidates (recall={best_recall:.4f})."
            )

        return None

    def run(self):
        print("=== Starting Autonomous Data Science Pipeline ===")
        print(f"Dataset: {self.dataset_path}")
        
        os.makedirs("outputs/reports", exist_ok=True)
        with open("outputs/reports/final_report.txt", "w", encoding="utf-8") as f:
            f.write("")
        
        try:
            df = load_csv(self.dataset_path)
            self.df_raw = df.copy() # Store raw version
            self.df = df
            self.attempt_state = {}
            self.pipeline_meta = {}
            self.feedback_motifs = []
            print("Dataset loaded successfully.")
        except Exception as e:
            print(f"Failed to load dataset: {e}")
            return
    
        print("\n--- Running EDA Agent ---")
        try:
            self.eda_agent.analyze(self.df)
        except Exception as e:
            print(f"EDA Failed: {e}. Aborting pipeline.")
            context_data = {'execution_error': True, 'error_msg': str(e)}
            self.save_report(context_data, "Pipeline failed during EDA Agent.")
            return "Pipeline stopped due to execution error"

        print("\n--- Running Preprocessing Agent ---")
        try:
            self.df, preprocessing_meta = self.preprocessing_agent.preprocess(
                self.df, dataset_profile=self.dataset_profile
            )
            self.pipeline_meta = {"preprocessing": preprocessing_meta}
        except Exception as e:
            print(f"Preprocessing failed: {e}. Aborting pipeline.")
            context_data = {'execution_error': True, 'error_msg': str(e)}
            self.save_report(context_data, "Pipeline failed during Preprocessing Agent.")
            return "Pipeline stopped due to execution error"

        print("\n--- Running Feature Agent ---")
        try:
            self.df, feature_meta = self.feature_agent.select_features(
                self.df, dataset_profile=self.dataset_profile
            )
            self.pipeline_meta["feature_selection"] = feature_meta
        except Exception as e:
            print(f"Feature Selection failed: {e}. Aborting pipeline.")
            context_data = {'execution_error': True, 'error_msg': str(e)}
            self.save_report(context_data, "Pipeline failed during Feature Agent.")
            return "Pipeline stopped due to execution error"

        retries = 0   #kaÃ§ attempt
        last_critic_feedback = None
        last_was_execution_error = False
        last_error_msg = None
        attempt_log = []  #her denemenin geÃ§miÅŸi tutulur

        best_attempt_data = None
        best_rank = (-1.0, -1.0, -1.0)

        while retries <= self.max_retries:
            strategy = STRATEGIES.get(retries, "imbalance_aware")
            print(f"\n--- Running Model Agent (Attempt {retries + 1} | Strategy: {strategy}) ---")

            #eski attempt temizleniyo
            self._reset_attempt_state()

            if strategy == "dynamic_self_revision_strategy" and best_attempt_data and self.domain == "churn":
                print("\n--- Running Error Analysis Agent for Self-Revision ---")
                import numpy as np
                from sklearn.model_selection import train_test_split
                indices = np.arange(len(self.df_raw))
                _, test_indices = train_test_split(
                    indices, test_size=0.2, random_state=42, stratify=self.df_raw[self.target_column], shuffle=True
                )
                analysis_dict, _ = self.error_analysis_agent.analyze_errors(
                    self.df_raw, test_indices, best_attempt_data['y_test'],
                    best_attempt_data['y_pred'], best_attempt_data['y_prob'],
                    best_attempt_data['selected_threshold']
                )
                last_critic_feedback = analysis_dict # pass it down as feedback
                revision_analysis = analysis_dict

                # --- Revision Memory & Adaptive Planning Logic ---
                memory_file_path = f"outputs/memory/revision_memory_{self.domain}.json"
                os.makedirs("outputs/memory", exist_ok=True)
                
                memory_log = []
                if os.path.exists(memory_file_path):
                    try:
                        with open(memory_file_path, "r", encoding="utf-8") as f:
                            memory_log = json.load(f)
                    except Exception as e:
                        print(f"Failed to read revision memory: {e}")

                # Deduplication logic: Check if this diagnosis + strategy was already logged
                new_entry_key = {
                    "diagnosis": analysis_dict.get('fn_segments', {}),
                    "meta_strategy": analysis_dict.get('meta_strategy', 'Unknown'),
                    "domain": self.domain
                }
                
                def is_duplicate(entry, key):
                    return (entry.get('diagnosis') == key['diagnosis'] and 
                            entry.get('meta_strategy') == key['meta_strategy'] and
                            entry.get('domain') == key['domain'])

                fn_segments = analysis_dict.get('fn_segments', {})
                age_counts = fn_segments.get('age_group', {})
                country_counts = fn_segments.get('country', {})
                
                # Sort segments by count
                sorted_ages = sorted(age_counts.items(), key=lambda x: x[1], reverse=True) if age_counts else [('N/A', 0)]
                sorted_countries = sorted(country_counts.items(), key=lambda x: x[1], reverse=True) if country_counts else [('N/A', 0)]
                
                selected_age = 'N/A'
                selected_country = 'N/A'
                is_adapted = False
                original_max_age = sorted_ages[0][0] if sorted_ages else 'N/A'
                original_max_country = sorted_countries[0][0] if sorted_countries else 'N/A'
                
                for age_kv in sorted_ages:
                    for country_kv in sorted_countries:
                        age = age_kv[0]
                        country = country_kv[0]
                        
                        # Check memory
                        is_rejected = False
                        for record in memory_log:
                            diag = record.get("diagnosis", {})
                            if diag.get("age_group") == age and diag.get("country") == country and record.get("decision") == "Rejected":
                                is_rejected = True
                                break
                        
                        if not is_rejected:
                            selected_age = age
                            selected_country = country
                            break # Found a valid combo!
                    if selected_age != 'N/A':
                        break

                skip_attempt_7 = False
                if selected_age == 'N/A' and selected_country == 'N/A':
                    skip_attempt_7 = True
                else:
                    if selected_age != original_max_age or selected_country != original_max_country:
                        is_adapted = True
                        print(f"\n--- Adaptive Planning Triggered ---")
                        print(f"Primary segment Age '{original_max_age}' and Country '{original_max_country}' was previously rejected.")
                        print(f"Adapted Target -> Age: '{selected_age}' and Country: '{selected_country}'.")
                
                # --- Meta-Strategy Planner ---
                import math
                strategy_memory_path = f"outputs/memory/strategy_memory_{self.domain}.json"
                strategy_mem = {
                    "feature_interactions": { "trials": 0, "successes": 0 },
                    "sample_weighting": { "trials": 0, "successes": 0 }
                }
                if os.path.exists(strategy_memory_path):
                    try:
                        with open(strategy_memory_path, "r", encoding="utf-8") as f:
                            strategy_mem_loaded = json.load(f)
                            for k, v in strategy_mem_loaded.items():
                                if k in strategy_mem:
                                    strategy_mem[k] = v
                    except Exception as e:
                        print(f"Failed to read strategy memory: {e}")
                
                best_meta_strategy = "feature_interactions"
                best_ucb = -1.0
                total_trials = sum([s["trials"] for s in strategy_mem.values()])
                
                rates = {}
                for strat, data in strategy_mem.items():
                    trials = data["trials"]
                    succ = data["successes"]
                    rate = succ / trials if trials > 0 else 0.0
                    rates[strat] = rate
                    
                    if trials == 0:
                        ucb = 999.0
                    else:
                        ucb = rate + math.sqrt(2 * math.log(total_trials + 1) / trials)
                        
                    if ucb > best_ucb:
                        best_ucb = ucb
                        best_meta_strategy = strat
                        
                print(f"\n--- Meta-Strategy Planner ---")
                print(f"Historical Rates: {rates}")
                print(f"Selected Meta-Strategy: {best_meta_strategy}")

                # Pass selections down via analysis_dict
                analysis_dict['selected_age'] = selected_age
                analysis_dict['selected_country'] = selected_country
                analysis_dict['is_adapted'] = is_adapted
                analysis_dict['original_max_age'] = original_max_age
                analysis_dict['original_max_country'] = original_max_country
                analysis_dict['meta_strategy'] = best_meta_strategy
                analysis_dict['meta_strategy_rates'] = rates

                if skip_attempt_7:
                    print("\n--- Revision Memory: Skip Triggered ---")
                    print(f"All available segments have been previously tried and rejected. Skipping Attempt 7.")
                    self.attempt_state['revision_analysis'] = analysis_dict
                    self.attempt_state['self_revision_skipped'] = True
                    best_attempt_data['attempt_7_status'] = {
                        'decision': 'Skipped',
                        'reason': f"Self-Revision skipped. The system's memory indicates that ALL diagnosed feature combinations were previously tried and rejected. The system avoided repeating ineffective mutations.",
                        'analysis_dict': analysis_dict
                    }
                    retries += 1
                    continue

            try:
                new_state = self.model_agent.train_model(
                    self.df,
                    strategy=strategy,
                    feedback=last_critic_feedback,
                    df_raw=self.df_raw,
                )
                self.attempt_state.update(new_state)
                if strategy == "dynamic_self_revision_strategy":
                    self.attempt_state['revision_analysis'] = revision_analysis
            except Exception as e:
                print("Model execution failed:\n", e)
                attempt_log.append({
                    'attempt': retries + 1,
                    'strategy': strategy,
                    'result': 'EXECUTION ERROR',
                    'error': str(e),
                })
                context_data = {'execution_error': True, 'error_msg': str(e)}
                is_approved, explanation = self.critic_agent.review(context_data, self.target_metric)
                last_critic_feedback = explanation
                last_was_execution_error = True
                last_error_msg = str(e)
                retries += 1
                continue

            print("\n--- Running Evaluation Agent ---")
            try:
                metrics, evaluation_meta = self.evaluation_agent.evaluate_model(
                    self.attempt_state["y_test"],
                    self.attempt_state["y_pred"],
                )
                self.attempt_state["evaluation_metrics"] = metrics
                self.attempt_state["main_metric"] = evaluation_meta["main_metric"]
                self.attempt_state["class_distribution"] = evaluation_meta["class_distribution"]
            except Exception as e:
                print("Evaluation execution failed:\n", e)
                attempt_log.append({
                    'attempt': retries + 1,
                    'strategy': strategy,
                    'result': 'EVAL ERROR',
                    'error': str(e),
                })
                context_data = {'execution_error': True, 'error_msg': str(e)}
                is_approved, explanation = self.critic_agent.review(context_data, self.target_metric)
                last_critic_feedback = explanation
                last_was_execution_error = True
                last_error_msg = str(e)
                retries += 1
                continue

            print("\n--- Running Critic Agent ---")
            metrics = self.attempt_state.get('evaluation_metrics', {})
            main_metric = self.attempt_state.get('main_metric', 0.0)
            if not metrics:
                metrics['main_metric'] = main_metric

            strategy_used_label = self.attempt_state.get(
                'strategy_used', f"Attempt {retries + 1}: {strategy}"
            )
            selected_threshold = self.attempt_state.get('selected_threshold', None)

            #hangi model daha guvenli - validator-aware ranking
            global_best_metrics_for_rank = best_attempt_data.get('metrics', {}) if best_attempt_data else {}
            rank_tuple, selection_policy = self._rank_attempt_by_business_rules(metrics, global_best_metrics_for_rank)

            # Run 4-state validator for logging/reporting
            candidate_for_validator = {
                'recall': metrics.get('positive_class_recall') or metrics.get('recall', 0.0) or 0.0,
                'precision': metrics.get('precision', 0.0) or 0.0,
                'f1_score': metrics.get('f1_score', 0.0) or 0.0,
            }
            global_best_for_validator = {
                'recall': global_best_metrics_for_rank.get('positive_class_recall') or global_best_metrics_for_rank.get('recall', 0.0) or 0.0,
                'precision': global_best_metrics_for_rank.get('precision', 0.0) or 0.0,
                'f1_score': global_best_metrics_for_rank.get('f1_score', 0.0) or 0.0,
            }
            validation_result = self.validator.validate(candidate_for_validator, global_best_for_validator)
            self.attempt_state['validator_decision'] = validation_result['decision']
            self.attempt_state['active_precision_floor'] = validation_result['active_floor']
            self.attempt_state['validator_reason'] = validation_result['reason']
            print(f"  [VALIDATOR] Decision: {validation_result['decision']} | Active floor: {validation_result['active_floor']:.4f} | {validation_result['reason']}")

            context_data = {
                'metrics': metrics,
                'model_name': self.attempt_state.get('selected_model_name', 'Unknown'),
                'target_column': self.target_column,
                'test_size': self.attempt_state.get('test_size_ratio', 'Unknown'),
                'class_distribution': self.attempt_state.get('class_distribution', 'Unknown'),
                'strategy_used': strategy_used_label,
                'selected_threshold': selected_threshold,
                'y_test': self.attempt_state.get('y_test'),
                'y_pred': self.attempt_state.get('y_pred'),
                'y_prob': self.attempt_state.get('y_prob'),
                'validator_decision': self.attempt_state.get('validator_decision', 'N/A'),
                'active_precision_floor': self.attempt_state.get('active_precision_floor', self.precision_floor),
                'validator_reason': self.attempt_state.get('validator_reason', ''),
            }

            attempt_log.append({
                'attempt': retries + 1,
                'strategy': strategy_used_label,
                'f1': metrics.get('f1_score', 'N/A'),
                'recall': metrics.get('positive_class_recall') or metrics.get('recall') or metrics.get('churn_recall', 'N/A'),
                'precision': metrics.get('precision', 'N/A'),
                'threshold': selected_threshold,
                'metrics': metrics,
                'validator_decision': self.attempt_state.get('validator_decision', 'N/A'),
                'validator_reason': self.attempt_state.get('validator_reason', ''),
                'active_precision_floor': self.attempt_state.get('active_precision_floor', self.precision_floor)
            })

            is_approved, explanation = self.critic_agent.review(context_data, self.target_metric)
            print(f"Critic Output: {explanation}")

            self._extract_feedback_motifs(metrics, retries + 1)
            if self.feedback_motifs:
                from collections import Counter
                motif_counts = Counter(self.feedback_motifs)
                recurring = [m for m, c in motif_counts.items() if c > 1]
                if recurring:
                    print(f"  [FEEDBACK AUDIT] Recurring motifs: {recurring}")

            if strategy in ["dynamic_self_revision_strategy", "hybrid_strategy"] and best_attempt_data and not self.attempt_state.get('self_revision_skipped'):
                curr_recall = metrics.get('positive_class_recall') or metrics.get('churn_recall', 0.0)
                curr_precision = metrics.get('precision', 0.0)
                best_recall = best_attempt_data.get('metrics', {}).get('positive_class_recall') or best_attempt_data.get('metrics', {}).get('churn_recall', 0.0)

                if curr_precision >= self.attempt_state.get('active_precision_floor', self.precision_floor) and curr_recall >= best_recall + 0.005:
                    rank_tuple = (4.0, curr_recall, curr_precision) # force accept
                    selection_policy = "self_revision_accepted"
                    self.attempt_state['self_revision_decision'] = "Accepted"
                    self.attempt_state['self_revision_reason'] = f"Precision >= {self.attempt_state.get('active_precision_floor', self.precision_floor):.4f} and Recall improved by >= 0.005 (from {best_recall:.4f} to {curr_recall:.4f})"
                else:
                    rank_tuple = (-2.0, curr_recall, curr_precision) # force reject
                    selection_policy = "self_revision_rejected"
                    self.attempt_state['self_revision_decision'] = "Rejected"
                    self.attempt_state['self_revision_reason'] = f"Did not meet acceptance rule: precision >= {self.precision_floor} and recall >= best_recall + 0.005 (best_recall={best_recall:.4f}, curr_recall={curr_recall:.4f})"
                
                if strategy == "dynamic_self_revision_strategy":
                    best_attempt_data['attempt_7_status'] = {
                        'decision': self.attempt_state['self_revision_decision'],
                        'reason': self.attempt_state['self_revision_reason'],
                        'recall': curr_recall,
                        'precision': curr_precision,
                        'analysis_dict': self.attempt_state.get('revision_analysis', {})
                    }
                elif strategy == "hybrid_strategy":
                    best_attempt_data['attempt_8_status'] = {
                        'decision': self.attempt_state['self_revision_decision'],
                        'reason': self.attempt_state['self_revision_reason'],
                        'recall': curr_recall,
                        'precision': curr_precision,
                    }
                
                # Write to Revision Memory
                # Only write to Revision/Strategy Memory if Attempt 7
                if strategy == "dynamic_self_revision_strategy":
                    memory_file_path = "outputs/memory/revision_memory.json"
                    memory_log = []
                    if os.path.exists(memory_file_path):
                        try:
                            with open(memory_file_path, "r", encoding="utf-8") as f:
                                memory_log = json.load(f)
                        except Exception:
                            memory_log = []
                            
                    analysis = self.attempt_state.get('revision_analysis', {})
                    max_age = analysis.get('selected_age', 'N/A')
                    max_country = analysis.get('selected_country', 'N/A')
                    
                    age_col = max_age.replace('-', '_').replace('<', 'lt_').replace('+', '_plus')
                    record = {
                    "timestamp": datetime.now().isoformat(),
                    "domain": self.domain,
                    "dataset_name": self.dataset_profile.get("domain", "generic"),
                    "diagnosis": {
                        "age_group": max_age,
                        "country": max_country
                    },
                    "meta_strategy": analysis.get('meta_strategy', 'Unknown'),
                    "generated_features": [
                        f"dynamic_age_{age_col}",
                        f"dynamic_age_{age_col}_x_active_member",
                        f"dynamic_age_{age_col}_x_products_number",
                        f"dynamic_country_{max_country}",
                        f"dynamic_country_{max_country}_x_age_{age_col}"
                    ],
                    "baseline_model": best_attempt_data.get('model_name', 'Unknown'),
                    "baseline_recall": best_recall,
                    "baseline_precision": best_attempt_data.get('metrics', {}).get('precision', 0.0),
                    "revision_recall": curr_recall,
                    "revision_precision": curr_precision,
                    "decision": self.attempt_state['self_revision_decision'],
                    "reason": self.attempt_state['self_revision_reason']
                }
                
                # Deduplication check before append
                if not any(is_duplicate(e, record) for e in memory_log):
                    memory_log.append(record)
                    try:
                        with open(memory_file_path, "w", encoding="utf-8") as f:
                            json.dump(memory_log, f, indent=2)
                    except Exception as e:
                        print(f"Failed to write revision memory: {e}")
                else:
                    print(f"Skipping duplicate memory entry for strategy: {record['meta_strategy']}")
                    
                # Update Strategy Memory
                strat_used = analysis.get('meta_strategy')
                if strat_used and strat_used in strategy_mem:
                    strategy_mem[strat_used]["trials"] += 1
                    if self.attempt_state['self_revision_decision'] == "Accepted":
                        strategy_mem[strat_used]["successes"] += 1
                    try:
                        with open(strategy_memory_path, "w", encoding="utf-8") as f:
                            json.dump(strategy_mem, f, indent=2)
                    except Exception as e:
                        print(f"Failed to write strategy memory: {e}")

            if rank_tuple > best_rank:
                previous_best_data = best_attempt_data
                best_rank = rank_tuple
                best_attempt_data = dict(context_data)
                best_attempt_data['critic_explanation'] = explanation
                best_attempt_data['selection_policy'] = selection_policy
                if previous_best_data:
                    best_attempt_data['previous_best_metrics'] = previous_best_data.get('metrics', {})
                    best_attempt_data['previous_strategy'] = previous_best_data.get('strategy_used')

            context_data['attempt_log'] = attempt_log

            if is_approved:
                print("\n=== Pipeline Completed Successfully (Validated by Deterministic Core) ===")
                self.save_report(context_data, explanation)
                return context_data
            else:
                last_critic_feedback = explanation
                last_was_execution_error = False
                retries += 1

        print("\n=== Pipeline Finished (Max Retries Reached) ===")
        print(f"Best business-aligned fallback rank across all attempts: {best_rank}")

        # If we reached max retries, NO model was officially APPROVED by the critic.
        failure_text = "\n\nFinal Decision:\nNo model met both recall and precision thresholds.\nSystem recommends further optimization."

        # Use best attempt data instead of just the last attempt
        if best_attempt_data:
            if self.domain == "churn":
                print("\n--- Running Error Analysis Agent ---")
                import numpy as np
                indices = np.arange(len(self.df_raw))
                from sklearn.model_selection import train_test_split
                _, test_indices = train_test_split(
                    indices, test_size=0.2, random_state=42, stratify=self.df_raw[self.target_column],
                    shuffle=True
                )
                analysis_dict, analysis_text = self.error_analysis_agent.analyze_errors(
                    self.df_raw,
                    test_indices,
                    best_attempt_data['y_test'],
                    best_attempt_data['y_pred'],
                    best_attempt_data['y_prob'],
                    best_attempt_data['selected_threshold']
                )
                best_attempt_data['error_analysis'] = analysis_text
                print("\n--- Running Strategy Revision Agent ---")
                revision_text = self.strategy_revision_agent.revise_strategy(
                    best_attempt_data['metrics'],
                    attempt_log,
                    analysis_dict
                )
                best_attempt_data['strategy_revision'] = revision_text
            else:
                best_recall = (best_attempt_data.get('metrics', {}).get('positive_class_recall')
                               or best_attempt_data.get('metrics', {}).get('churn_recall', 0.0) or 0.0)
                best_attempt_data['error_analysis'] = (
                    f"--- Error Analysis ---\n"
                    f"Domain: {self.domain} (generic path)\n"
                    f"Best model achieved positive class recall: {best_recall:.4f}\n"
                    f"Advanced segment-level error analysis is available for churn domain only.\n"
                )
                best_attempt_data['strategy_revision'] = (
                    "--- Strategy Revision Recommendation ---\n"
                    f"- STRATEGY: THRESHOLD TUNING. Best recall={best_recall:.4f}. "
                    f"Consider a finer PR-curve threshold search to push toward the {self.recall_target:.2f} target.\n"
                    "- STRATEGY: COST-SENSITIVE LEARNING. For imbalanced datasets, higher scale_pos_weight may improve minority class detection.\n"
                )
            
            attempt_6_status = ""
            if len(attempt_log) >= 6:
                a6_entry = next((e for e in attempt_log if e.get("attempt") == 6), None)
                if a6_entry:
                    if best_attempt_data.get('strategy_used', '').startswith("Attempt 6"):
                        attempt_6_status = "Attempt 6 was generated from error analysis and successfully improved the metrics, so it was selected."
                    else:
                        best_recall = best_attempt_data.get('metrics', {}).get('positive_class_recall') or best_attempt_data.get('metrics', {}).get('churn_recall', 0)
                        a6_recall = a6_entry.get('churn_recall', 0)
                        attempt_6_status = f"Attempt 6 was generated from error analysis, but it achieved recall={a6_recall:.4f} compared to the fallback's recall={best_recall:.4f}, so the pipeline kept the fallback model."
            best_attempt_data['attempt_6_status'] = attempt_6_status

            best_attempt_data['attempt_log'] = attempt_log
            best_attempt_data['selection_rationale'] = self._build_selection_rationale(best_attempt_data, attempt_log)  #neden bu model seÃ§ildi aÃ§Ä±klÄ±yo
            
            prev_metrics = best_attempt_data.get('previous_best_metrics')
            if prev_metrics:
                curr_metrics = best_attempt_data.get('metrics', {})
                curr_cm = curr_metrics.get('confusion_matrix')
                prev_cm = prev_metrics.get('confusion_matrix')
                if curr_cm and prev_cm and len(curr_cm) == 2 and len(prev_cm) == 2:
                    curr_fn = curr_cm[1][0] if isinstance(curr_cm[1], list) else None
                    prev_fn = prev_cm[1][0] if isinstance(prev_cm[1], list) else None
                    curr_recall = curr_metrics.get('positive_class_recall') or curr_metrics.get('churn_recall', 0.0)
                    prev_recall = prev_metrics.get('positive_class_recall') or prev_metrics.get('churn_recall', 0.0)
                    
                    if curr_fn is not None and prev_fn is not None and curr_fn < prev_fn and curr_recall > prev_recall:
                        model_name = best_attempt_data.get('model_name', 'The selected model')
                        active_floor_note = best_attempt_data.get('active_precision_floor', self.precision_floor)
                        best_attempt_data['improvement_note'] = f"Improvement Note:\n{model_name} reduced false negatives from {prev_fn} to {curr_fn} and improved recall from {prev_recall:.4f} to {curr_recall:.4f} while maintaining precision above the adaptive floor ({active_floor_note:.4f})."

            final_explanation = best_attempt_data.get('critic_explanation', last_critic_feedback or "Max retries reached.")
            final_explanation += failure_text
            self.save_report(best_attempt_data, final_explanation)
            return best_attempt_data
        else:
            # Fallback if NO attempt met the precision threshold at all
            metrics = self.attempt_state.get('evaluation_metrics', {})
            context_data = {
                'metrics': metrics,
                'model_name': self.attempt_state.get('selected_model_name', 'Unknown'),
                'target_column': self.attempt_state.get('target_column_name', 'Unknown'),
                'test_size': self.attempt_state.get('test_size_ratio', 'Unknown'),
                'class_distribution': self.attempt_state.get('class_distribution', 'Unknown'),
                'execution_error': last_was_execution_error,
                'error_msg': last_error_msg,
                'strategy_used': self.attempt_state.get('strategy_used', 'Unknown'),
                'selected_threshold': self.attempt_state.get('selected_threshold', None),
                'attempt_log': attempt_log,
            }
            final_explanation = "Max retries reached." + failure_text
            self.save_report(context_data, final_explanation)
            return final_explanation
                          #pipeline sonuÃ§larÄ±, critic aÃ§Ä±klamasÄ±
    def save_report(self, context_data: dict, explanation: str):
        os.makedirs(os.path.dirname(self.report_path), exist_ok=True)
        report_path = self.report_path
        report = []
        with open(report_path, "w", encoding="utf-8") as f:
            report.append("=== Autonomous DS Agent Report ===\n\n")

            if context_data.get('execution_error'):
                report.append(f"Critic Explanation & Suggestion:\n{explanation}\n\n")
                report.append(f"Execution Error Details:\n{context_data.get('error_msg')}\n")
            else:                         
                report.append(f"Model Selected: {context_data.get('model_name')}\n")
                report.append(f"Strategy Used: {context_data.get('strategy_used', 'N/A')}\n")
                if context_data.get('selection_policy'):
                    report.append(f"Selection Policy: {context_data.get('selection_policy')}\n")
                if context_data.get('selection_rationale'):
                    report.append(f"Selection Rationale: {context_data.get('selection_rationale')}\n")
                if context_data.get('improvement_note'):
                    report.append(f"\n{context_data.get('improvement_note')}\n\n")
                if context_data.get('attempt_6_status'):
                    report.append(f"Attempt 6 Status: {context_data.get('attempt_6_status')}\n")
                if context_data.get('selected_threshold') is not None:
                    report.append(f"Selected Threshold: {context_data.get('selected_threshold')}\n")
                if context_data.get('active_precision_floor') is not None:
                    report.append(f"Active Precision Floor: {context_data.get('active_precision_floor'):.4f}\n")
                if context_data.get('validator_decision'):
                    report.append(f"Validator Decision: {context_data.get('validator_decision')}\n")
                if context_data.get('validator_reason'):
                    report.append(f"Validator Reason: {context_data.get('validator_reason')}\n")
                report.append(f"Target Column: {context_data.get('target_column')}\n")
                report.append(f"Train/Test Split: Test Size {context_data.get('test_size')}\n")
                report.append(f"Class Distribution: {context_data.get('class_distribution')}\n\n")

                if context_data.get('attempt_7_status'):
                    a7 = context_data['attempt_7_status']
                    analysis = a7.get('analysis_dict', {})
                    max_age = analysis.get('selected_age', 'N/A')
                    max_country = analysis.get('selected_country', 'N/A')
                    is_adapted = analysis.get('is_adapted', False)
                    original_max_age = analysis.get('original_max_age', 'N/A')
                    original_max_country = analysis.get('original_max_country', 'N/A')
                    meta_strategy = analysis.get('meta_strategy', 'N/A')
                    rates = analysis.get('meta_strategy_rates', {})

                    report.append("--- Meta-Strategy Learning ---\n")
                    report.append("Meta-Planner Decision:\n")
                    report.append("Historical Success Rates:\n")
                    for s_name, s_rate in rates.items():
                        report.append(f"  - {s_name}: {s_rate*100:.1f}%\n")
                    report.append(f"\nSelected Strategy Family: {meta_strategy}\n\n")

                    report.append("Diagnosis:\n")
                    if is_adapted:
                        report.append(f"Primary segment Age: {original_max_age} and Country: {original_max_country} was previously rejected.\n")
                        report.append(f"Adapted Target: Age: {max_age} and Country: {max_country}.\n\n")
                    else:
                        report.append(f"False negatives concentrated in age group {max_age} and country {max_country}.\n\n")
                    
                    if meta_strategy == "feature_interactions":
                        report.append("Applied Strategy: Feature Engineering (No Sample Weighting)\n")
                        report.append("Generated Features:\n")
                        report.append(f"- dynamic_age_{max_age.replace('-', '_').replace('<', 'lt_').replace('+', '_plus')}\n")
                        report.append(f"- dynamic_age_{max_age.replace('-', '_').replace('<', 'lt_').replace('+', '_plus')}_x_active_member\n")
                        report.append(f"- dynamic_age_{max_age.replace('-', '_').replace('<', 'lt_').replace('+', '_plus')}_x_products_number\n")
                        report.append(f"- dynamic_country_{max_country}\n")
                        report.append(f"- dynamic_country_{max_country}_x_age_{max_age.replace('-', '_').replace('<', 'lt_').replace('+', '_plus')}\n\n")
                    elif meta_strategy == "sample_weighting":
                        report.append("Applied Strategy: Sample Weighting (No Feature Engineering)\n")
                        report.append(f"Targeting: Age {max_age} or Country {max_country} with varying weight intensities.\n\n")
                    
                    if a7.get('decision') == 'Skipped':
                        report.append("Revision Result:\nAttempt 7 Skipped\n\n")
                        report.append("Decision:\nSkipped\n")
                        report.append("Reason:\n")
                        report.append(f"{a7['reason']}\n\n")
                        report.append("--- Revision Memory ---\n")
                        report.append("Self-Revision skipped. The system's memory indicates that the diagnosed feature set was previously tried and rejected. The system avoided repeating an ineffective mutation.\n\n")
                    else:
                        report.append("Revision Result:\n")
                        report.append(f"Attempt 7 recall = {a7['recall']:.4f}\n")
                        report.append(f"Attempt 7 precision = {a7['precision']:.4f}\n\n")
                        report.append("Decision:\n")
                        report.append(f"{a7['decision']}\n")
                        report.append("Reason:\n")
                        report.append(f"{a7['reason']}\n\n")
                        report.append("--- Revision Memory ---\n")
                        if a7['decision'] == 'Rejected':
                            report.append("This revision was stored as rejected because it reduced or failed to improve recall.\nFuture revision loops will automatically avoid repeating this exact feature template combination.\n\n")
                        else:
                            report.append("This revision was stored as accepted. The new features successfully improved the model's performance.\n\n")

                if context_data.get('attempt_8_status'):
                    a8 = context_data['attempt_8_status']
                    report.append("--- Attempt 8: Hybrid Strategy ---\n")
                    report.append("Applied Strategy: Segment-Aware Feature + Weight Hybrid\n")
                    report.append("Targeting: Wide Segment (age 30-45) with both specific feature engineering and heavy upweighting.\n")
                    report.append("Revision Result:\n")
                    report.append(f"Attempt 8 recall = {a8['recall']:.4f}\n")
                    report.append(f"Attempt 8 precision = {a8['precision']:.4f}\n\n")
                    report.append("Decision:\n")
                    report.append(f"{a8['decision']}\n")
                    report.append("Reason:\n")
                    report.append(f"{a8['reason']}\n\n")

                # Attempt log
                attempt_log = context_data.get('attempt_log', [])
                if attempt_log:
                    report.append("--- Attempt History ---\n")
                    for entry in attempt_log:
                        report.append(f"  Attempt {entry.get('attempt')}: {entry.get('strategy')}\n")
                        if 'f1' in entry and entry['f1'] != 'N/A':
                            prec_val = entry.get('precision', 'N/A')
                            prec_str = f"{prec_val:.4f}" if isinstance(prec_val, float) else str(prec_val)
                            report.append(f"    F1={entry['f1']:.4f} | Recall={entry.get('recall', 'N/A'):.4f} | Precision={prec_str}")
                            if entry.get('threshold'):
                                report.append(f" | Threshold={entry['threshold']:.2f}")
                            report.append("\n")
                        elif 'error' in entry:
                            report.append(f"    Error: {entry.get('result')}\n")
                    report.append("\n")

                report.append("Final Metrics:\n")
                metrics = context_data.get('metrics', {})
                for k, v in metrics.items():
                    if k == 'confusion_matrix':
                        report.append("confusion_matrix:\n")
                        for row in v:
                            report.append(f"  {row}\n")
                    elif k == 'churn_recall':
                        continue # Skip legacy name
                    else:
                        report.append(f"{k}: {v}\n")

                #FN
                cm = metrics.get('confusion_matrix')
                if cm and len(cm) == 2:
                    fn = cm[1][0] if isinstance(cm[1], list) else None
                    if fn is not None:
                        report.append(f"false_negatives: {fn}\n")

                report.append("\n" + (context_data.get('error_analysis', 'No error analysis available.')) + "\n")
                report.append("\n" + (context_data.get('strategy_revision', 'No strategy revision available.')) + "\n")

            report.append("\nCritic Explanation & Suggestion:\n")
            report.append(f"{explanation}\n")
            f.writelines(report)
        print(f"Report saved to {report_path}")
        
        # Also generate CSV
        try:
            self.save_csv_report(context_data)
        except Exception as e:
            print(f"Failed to generate CSV report: {e}")

    def save_csv_report(self, context_data: dict):
        import pandas as pd
        import datetime
        import os

        # Determine if this is churn or loan or generic
        domain = getattr(self, 'domain', 'generic')
        csv_path = os.path.join(os.path.dirname(self.report_path), f"mode1_results_{domain}.csv")
        
        attempt_log = context_data.get('attempt_log', [])
        winning_attempt_str = context_data.get('strategy_used', '')
        winning_attempt_id = None
        if "Attempt" in winning_attempt_str:
            try:
                winning_attempt_id = int(winning_attempt_str.split("Attempt")[1].split(":")[0].strip())
            except:
                pass
                
        rows = []
        timestamp = datetime.datetime.now().isoformat()
        exp_date = datetime.datetime.now().strftime('%Y-%m-%d_%H%M')

        final_metrics = context_data.get('metrics', {}) or {}
        final_cm = final_metrics.get('confusion_matrix', []) or []
        final_tn = final_fp = final_fn = final_tp = "N/A"
        if len(final_cm) == 2:
            final_tn = final_cm[0][0]
            final_fp = final_cm[0][1]
            final_fn = final_cm[1][0]
            final_tp = final_cm[1][1]

        def format_float(val):
            if isinstance(val, float):
                return f"{val:.4f}"
            try:
                return f"{float(val):.4f}"
            except:
                return val
        
        current_best_recall = 0.0
        
        for entry in attempt_log:
            attempt_id = entry.get('attempt')
            metrics = entry.get('metrics', {})
            cm = metrics.get('confusion_matrix', [])
            
            tn = fp = fn = tp = "N/A"
            if len(cm) == 2:
                tn = cm[0][0]
                fp = cm[0][1]
                fn = cm[1][0]
                tp = cm[1][1]
                
            val_decision = entry.get('validator_decision', '').lower()
            accepted_str = "yes" if val_decision == 'accept' else "no"
            
            recall_val = entry.get('recall', 0.0)
            if isinstance(recall_val, str):
                try: recall_val = float(recall_val)
                except: recall_val = 0.0
                
            if attempt_id == 1:
                improvement_val = 0.0
            else:
                improvement_val = recall_val - current_best_recall
                
            global_best_after = "no"
            if accepted_str == "yes":
                global_best_after = "yes"
                current_best_recall = max(current_best_recall, recall_val)
                
            val_reason = entry.get('validator_reason', '')
            if not val_reason:
                val_reason = "Accepted: recall improved and precision floor passed." if accepted_str == "yes" else "Failed precision or recall criteria"
                
            test_size_num = (tn + fp + fn + tp) if tn != "N/A" else "Unknown"
            train_size_num = (test_size_num * 4) if test_size_num != "Unknown" else "Unknown"
            data_size_num = (test_size_num * 5) if test_size_num != "Unknown" else "Unknown"
            
            decision_type = "rejected"
            if accepted_str == "yes":
                if attempt_id == 1:
                    decision_type = "baseline"
                else:
                    decision_type = "sequential_improvement"
                    
            try:
                is_winner = (winning_attempt_id is not None and attempt_id is not None and int(attempt_id) == int(winning_attempt_id))
            except:
                is_winner = False
                
            row = {
                "run_id": f"{domain}_m1_{exp_date}",
                "experiment_id": f"{domain.upper()}_M1_{int(attempt_id):03d}" if isinstance(attempt_id, int) else f"{domain.upper()}_M1",
                "timestamp": timestamp,
                "dataset": "Loan Default" if domain == "loan" else getattr(self, 'dataset_name', domain),
                "domain": "loan_default" if domain == "loan" else domain,
                "mode": "Mode 1",
                "target_col": context_data.get('target_column', 'Unknown'),
                "data_size": data_size_num,
                "train_size": train_size_num,
                "test_size": test_size_num,
                "preprocessing": getattr(self, 'feature_policy', 'generic'),
                "categorical_cols": getattr(self, 'categorical_count', 'Unknown'),
                "numeric_cols": getattr(self, 'numeric_count', 'Unknown'),
                "imbalance_strategy": "SMOTE/Weights" if attempt_id and attempt_id > 1 else "None",
                "model": entry.get('strategy', 'Unknown'),
                "threshold": format_float(entry.get('threshold', 'N/A')),
                "threshold_strategy": "PR-Curve" if attempt_id and attempt_id > 2 else "Fixed",
                "precision_floor": format_float(entry.get('active_precision_floor', 'N/A')),
                "accuracy": format_float(metrics.get('accuracy', 'N/A')),
                "precision": format_float(entry.get('precision', 'N/A')),
                "recall": format_float(entry.get('recall', 'N/A')),
                "f1_score": format_float(entry.get('f1', 'N/A')),
                "true_negative": tn,
                "false_positive": fp,
                "false_negative": fn,
                "true_positive": tp,
                "accepted": accepted_str,
                "decision_type": decision_type,
                "improvement": format_float(improvement_val) if improvement_val != "N/A" else "N/A",
                "global_best_after": global_best_after,
                "selected_final": "yes" if is_winner else "no",
                "reason": val_reason,
                "notes": f"Attempt {attempt_id}"
            }
            rows.append(row)
            
        if rows:
            df = pd.DataFrame(rows)
            df.to_csv(csv_path, index=False)
            print(f"CSV report exported to {csv_path}")
