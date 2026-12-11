import os
import sys
import json
import pandas as pd
import threading
import traceback
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Global dict to track status of background running pipelines
active_tasks = {}

def get_dataset_config_and_df(domain: str):
    """Generic helper to load dataset config and dataframe based on domain name."""
    from tools.dataset_adapter import load_dataset_config, adapt_dataset
    from tools.data_loader import load_csv
    
    if domain == "loan":
        config_path = "config/datasets/loan_config.json"
        prec_floor = 0.4007
    elif domain == "churn":
        config_path = "config/datasets/churn_config.json"
        prec_floor = 0.55
    elif domain == "fraud":
        config_path = "config/datasets/creditcard_config.json"
        prec_floor = 0.50
    else:
        raise ValueError(f"Unknown domain: {domain}")
        
    config = load_dataset_config(config_path)
    dataset_path = config.get("dataset_path")
    raw_df = load_csv(dataset_path)
    profile = adapt_dataset(raw_df, config)
    profile["precision_floor"] = prec_floor
    return profile, raw_df

def _run_autoresearch_thread(domain: str, steps: int, baseline: float):
    """Background target for tree search execution."""
    from pipelines.autoresearch_pipeline import AutoResearchPipeline
    try:
        active_tasks[domain] = "running"
        profile, df_raw = get_dataset_config_and_df(domain)
        pipeline = AutoResearchPipeline(dataset_profile=profile, df_raw=df_raw)
        pipeline.run_tree_search(steps=steps, starting_best_recall=baseline)
        active_tasks[domain] = "completed"
    except Exception as e:
        active_tasks[domain] = f"failed: {str(e)}"

def _run_mode2_thread(domain: str, baseline_best: dict):
    """Background target for Mode 2 execution."""
    from pipelines.research_pipeline import ResearchPipeline
    try:
        active_tasks[f"{domain}_mode2"] = "running"
        profile, df_raw = get_dataset_config_and_df(domain)
        research_pipeline = ResearchPipeline(
            dataset_profile=profile,
            baseline_best=baseline_best,
            df_raw=df_raw
        )
        
        attempt_history = []
        revision_memory = []
        strategy_memory = {
            "loan": {
                "loan_failure_context": "Previous attempts hit a ceiling around 0.1632.",
                "explicit_instructions_from_user": "Use composite features: credit_risk_score, payment_pressure, risk_bucket_interactions."
            },
            "churn": {
                "churn_failure_context": "Previous attempts hit a ceiling around 0.7346.",
                "explicit_instructions": "Build new hypothesis using age_30_45_flag, balance_salary_ratio, tenure_by_age, or age_30_45_x_active_member."
            },
            "fraud": {
                "fraud_failure_context": "Previous attempts hit a ceiling around 0.8788.",
                "explicit_instructions": "Build new hypothesis using amount_log, time_hour, or custom PCA interactions."
            }
        }[domain]
        
        research_pipeline.run_research_cycle(
            attempt_history=attempt_history,
            revision_memory=revision_memory,
            strategy_memory=strategy_memory
        )
        active_tasks[f"{domain}_mode2"] = "completed"
    except Exception as e:
        active_tasks[f"{domain}_mode2"] = f"failed: {str(e)}"

def run_autoresearch(domain: str, steps: int = 1) -> str:
    baselines = {
        "loan": 0.1697,
        "churn": 0.7346,
        "fraud": 0.9394
    }
    if domain not in baselines:
        return "Error: Domain must be 'loan', 'churn', or 'fraud'."
        
    current_status = active_tasks.get(domain)
    if current_status == "running":
        return f"A search pipeline is already running for domain: {domain}."
        
    thread = threading.Thread(
        target=_run_autoresearch_thread,
        args=(domain, steps, baselines[domain]),
        daemon=True
    )
    thread.start()
    
    return f"Successfully started AutoResearch Tree Search for {domain} (steps={steps}) in the background. Please use 'get_pipeline_status' to monitor progress."

def run_mode2(domain: str) -> str:
    baselines = {
        "loan": {
            "strategy": "Attempt 5: Cost-Sensitive Search (model=XGBoost Cost x2.0, threshold=0.8823)",
            "metrics": {"recall": 0.1624, "precision": 0.5007, "f1_score": 0.2452, "positive_class_recall": 0.1624}
        },
        "churn": {
            "strategy": "Attempt 1: Churn Baseline (model=RandomForest, threshold=0.50)",
            "metrics": {"recall": 0.7346, "precision": 0.5517, "f1_score": 0.6301, "positive_class_recall": 0.7346}
        },
        "fraud": {
            "strategy": "Attempt 2: Fraud Baseline (model=RandomForest Cost Weighted, threshold=0.50)",
            "metrics": {"recall": 0.8788, "precision": 0.6591, "f1_score": 0.7532, "positive_class_recall": 0.8788}
        }
    }
    
    if domain not in baselines:
        return "Error: Domain must be 'loan', 'churn', or 'fraud'."
        
    task_key = f"{domain}_mode2"
    current_status = active_tasks.get(task_key)
    if current_status == "running":
        return f"A Mode 2 pipeline is already running for domain: {domain}."
        
    thread = threading.Thread(
        target=_run_mode2_thread,
        args=(domain, baselines[domain]),
        daemon=True
    )
    thread.start()
    
    return f"Successfully started Mode 2 tournament for {domain} in the background. Please use 'get_pipeline_status' to monitor progress."

def get_pipeline_status(domain: str, mode: str = "autoresearch") -> str:
    task_key = domain if mode == "autoresearch" else f"{domain}_mode2"
    status = active_tasks.get(task_key, "idle")
    
    if status == "running":
        return f"Status for {domain} ({mode}): STILL RUNNING in the background..."
    elif status == "completed":
        if mode == "autoresearch":
            report_map = {
                "loan": "outputs/reports/autoresearch_loan_report.txt",
                "churn": "outputs/reports/autoresearch_churn_report.txt",
                "fraud": "outputs/reports/autoresearch_fraud_report.txt"
            }
            report_path = report_map.get(domain)
            if report_path and os.path.exists(report_path):
                with open(report_path, "r", encoding="utf-8") as f:
                    return f"Status: COMPLETED.\n\n=== Report Contents ===\n" + f.read()
            return "Status: COMPLETED. Report file was not found."
        else:
            csv_path = f"outputs/reports/mode2_results_{domain}_v2.csv"
            if os.path.exists(csv_path):
                df_res = pd.read_csv(csv_path)
                return f"Status: COMPLETED.\n\n=== Mode 2 Results ===\n" + df_res.tail(3)[['candidate_id', 'hypothesis', 'recall', 'precision', 'validator_decision', 'validation_reason']].to_string()
            return "Status: COMPLETED. Result CSV was not found."
    elif status.startswith("failed"):
        return f"Status: FAILED. Reason: {status}"
    else:
        return f"Status: IDLE. No active pipeline run detected for {domain} ({mode})."

def get_global_best_metrics(domain: str) -> str:
    path = f"outputs/memory/global_best/{domain}.json"
    if os.path.exists(path):
        with open(path, "r") as f:
            return json.dumps(json.load(f), indent=2)
    return f"No global best file found for domain: {domain}"

def get_revision_history() -> str:
    path = "outputs/memory/revision_memory.json"
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
            return json.dumps(data[-15:], indent=2)
    return "[]"

def execute_tool(name: str, args: dict) -> str:
    domain = args.get("domain")
    if name == "run_autoresearch":
        steps = int(args.get("steps", 1))
        return run_autoresearch(domain, steps)
    elif name == "run_mode2":
        return run_mode2(domain)
    elif name == "get_pipeline_status":
        mode = args.get("mode", "autoresearch")
        return get_pipeline_status(domain, mode)
    elif name == "get_global_best_metrics":
        return get_global_best_metrics(domain)
    elif name == "get_revision_history":
        return get_revision_history()
    else:
        raise ValueError(f"Unknown tool: {name}")

def main():
    # Configure stdin/stdout for raw communication
    sys.stdout.reconfigure(encoding='utf-8', newline='\n', write_through=True)
    sys.stdin.reconfigure(encoding='utf-8', newline='\n')
    sys.stderr.write("AutoResearch DS Agent MCP Server starting...\n")
    sys.stderr.flush()
    
    while True:
        try:
            line = sys.stdin.readline()
            if not line:
                break
            
            request = json.loads(line)
            method = request.get("method")
            req_id = request.get("id")
            
            if method == "initialize":
                response = {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "protocolVersion": "2024-11-05",
                        "capabilities": {
                            "tools": {}
                        },
                        "serverInfo": {
                            "name": "AutoResearch DS Agent",
                            "version": "1.0.0"
                        }
                    }
                }
            elif method == "tools/list":
                response = {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "tools": [
                            {
                                "name": "run_autoresearch",
                                "description": "Triggers the autonomous Tree-based search in the background for a given domain (loan, churn, fraud). Check status using get_pipeline_status.",
                                "inputSchema": {
                                    "type": "object",
                                    "properties": {
                                        "domain": {"type": "string", "enum": ["loan", "churn", "fraud"]},
                                        "steps": {"type": "integer", "default": 1}
                                    },
                                    "required": ["domain"]
                                }
                            },
                            {
                                "name": "run_mode2",
                                "description": "Triggers the Mode 2 (Semi-Agentic Tournament) pipeline in the background for a given domain. Check status using get_pipeline_status.",
                                "inputSchema": {
                                    "type": "object",
                                    "properties": {
                                        "domain": {"type": "string", "enum": ["loan", "churn", "fraud"]}
                                    },
                                    "required": ["domain"]
                                }
                            },
                            {
                                "name": "get_pipeline_status",
                                "description": "Check the running status of a background pipeline (mode: 'autoresearch' or 'mode2').",
                                "inputSchema": {
                                    "type": "object",
                                    "properties": {
                                        "domain": {"type": "string", "enum": ["loan", "churn", "fraud"]},
                                        "mode": {"type": "string", "enum": ["autoresearch", "mode2"], "default": "autoresearch"}
                                    },
                                    "required": ["domain"]
                                }
                            },
                            {
                                "name": "get_global_best_metrics",
                                "description": "Returns the current globally best metrics recorded for the specified domain.",
                                "inputSchema": {
                                    "type": "object",
                                    "properties": {
                                        "domain": {"type": "string", "enum": ["loan", "churn", "fraud"]}
                                    },
                                    "required": ["domain"]
                                }
                            },
                            {
                                "name": "get_revision_history",
                                "description": "Accesses the history of all past model revision attempts across sessions.",
                                "inputSchema": {
                                    "type": "object",
                                    "properties": {}
                                }
                            }
                        ]
                    }
                }
            elif method == "tools/call":
                params = request.get("params", {})
                tool_name = params.get("name")
                arguments = params.get("arguments", {})
                
                try:
                    result_text = execute_tool(tool_name, arguments)
                    response = {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "content": [
                                {
                                    "type": "text",
                                    "text": result_text
                                }
                            ],
                            "isError": False
                        }
                    }
                except Exception as e:
                    response = {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "content": [
                                {
                                    "type": "text",
                                    "text": f"Error executing tool {tool_name}: {str(e)}"
                                }
                            ],
                            "isError": True
                        }
                    }
            elif method == "notifications/initialized" or method == "initialized":
                continue
            else:
                response = {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {
                        "code": -32601,
                        "message": f"Method not found: {method}"
                    }
                }
            
            sys.stdout.write(json.dumps(response) + "\n")
            sys.stdout.flush()
            
        except Exception as e:
            sys.stderr.write(f"Error in main loop: {traceback.format_exc()}\n")
            sys.stderr.flush()

if __name__ == "__main__":
    main()
