import streamlit as st
import os
import sys
import time
import json
import pandas as pd
import threading
import traceback

# --- Set Page Configuration ---
st.set_page_config(
    page_title="Autonomous DS Agent Studio",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Custom Styling (Rich Aesthetics) ---
st.markdown("""
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&family=JetBrains+Mono:wght@400;700&display=swap" rel="stylesheet">
<style>
    /* Global Styles */
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    /* Header Container styling */
    .header-container {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        padding: 2rem;
        border-radius: 16px;
        margin-bottom: 2rem;
        border: 1px solid #dcdde1;
        box-shadow: 0 4px 16px rgba(0, 0, 0, 0.05);
    }
    
    .header-title {
        font-size: 2.8rem;
        font-weight: 800;
        background: linear-gradient(to right, #4facfe, #00f2fe);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    
    .header-subtitle {
        font-size: 1.1rem;
        color: #475569;
        font-weight: 400;
    }
    
    /* Terminal Console Style */
    .terminal-container {
        background-color: #1e293b;
        border-radius: 12px;
        border: 1px solid #cbd5e1;
        padding: 1.5rem;
        font-family: 'JetBrains Mono', monospace;
        color: #f8fafc;
        height: 400px;
        overflow-y: auto;
        font-size: 0.85rem;
        line-height: 1.5;
        box-shadow: inset 0 2px 8px rgba(0,0,0,0.1);
    }
</style>
""", unsafe_allow_html=True)

# --- Double Stream Redirection Wrapper for Thread-Safe Logging ---
class DualStream:
    def __init__(self, filepath, original_stream):
        self.filepath = filepath
        self.original_stream = original_stream
        self.log_file = None
    def __enter__(self):
        self.log_file = open(self.filepath, "a", encoding="utf-8")
        return self
    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.log_file:
            self.log_file.close()
    def write(self, message):
        self.original_stream.write(message)
        if self.log_file and not self.log_file.closed:
            self.log_file.write(message)
            self.log_file.flush()
    def flush(self):
        self.original_stream.flush()
        if self.log_file and not self.log_file.closed:
            self.log_file.flush()

# --- Execution Target ---
def run_pipeline_with_redirect(domain, mode, precision_floor):
    log_path = "outputs/streamlit_run.log"
    with open(log_path, "w", encoding="utf-8") as f:
        f.write("[System Initialization]\nPreparing python runtime environment...\n")
        
    original_stdout = sys.stdout
    original_stderr = sys.stderr
    
    with DualStream(log_path, original_stdout) as stdout_redirect, \
         DualStream(log_path, original_stderr) as stderr_redirect:
        sys.stdout = stdout_redirect
        sys.stderr = stderr_redirect
        try:
            # 1. Load configuration and dataset
            from tools.dataset_adapter import load_dataset_config, adapt_dataset
            from tools.data_loader import load_csv
            
            if domain == "loan":
                config_path = "config/datasets/loan_config.json"
            elif domain == "churn":
                config_path = "config/datasets/churn_config.json"
            else:
                config_path = "config/datasets/creditcard_config.json"
                
            print(f"Loading Dataset Config: {config_path}")
            config = load_dataset_config(config_path)
            
            print(f"Loading raw CSV data from: {config.get('dataset_path')}")
            df_raw = load_csv(config.get("dataset_path"))
            
            profile = adapt_dataset(df_raw, config)
            profile["precision_floor"] = precision_floor
            profile["domain"] = domain
            
            if mode == "Mode 4 (Research Scientist - Fully Open-Ended)":
                from pipelines.mode4_pipeline import Mode4Pipeline
                print(f"Initializing Mode 4 (Fully Open-Ended Research Scientist) for {domain.upper()}...")
                pipeline = Mode4Pipeline(dataset_profile=profile, df_raw=df_raw)
                pipeline.run_cycle()
            elif mode == "Mode 1 (Deterministic - No LLM)":
                from pipelines.main_pipeline import MainPipeline
                openai_key = os.getenv("OPENAI_API_KEY")
                model_name = os.getenv("LLM_MODEL", "gpt-4o" if openai_key else "gemini-flash-latest")
                print(f"Initializing Mode 1 (Deterministic Baseline) using model {model_name} for {domain.upper()}...")
                pipeline = MainPipeline(
                    dataset_path=config.get("dataset_path"),
                    max_retries=3,
                    target_metric=0.80,
                    dataset_profile=profile,
                    model=model_name
                )
                pipeline.run()
            elif mode == "Mode 3 (AutoResearch - Tree Search)":
                from pipelines.autoresearch_pipeline import AutoResearchPipeline
                baselines = {
                    "loan": 0.1688,
                    "churn": 0.7346,
                    "fraud": 0.9394
                }
                print(f"Initializing Mode 3 (AutoResearch Tree Search) for {domain.upper()}...")
                pipeline = AutoResearchPipeline(
                    dataset_profile=profile,
                    df_raw=df_raw
                )
                pipeline.run_tree_search(steps=3, starting_best_recall=baselines[domain])
            else:
                # Mode 2 (Guided Tour - Semi LLM)
                from pipelines.research_pipeline import ResearchPipeline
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
                
                print(f"Initializing Mode 2 (Guided Tour - Semi LLM) for {domain.upper()}...")
                pipeline = ResearchPipeline(dataset_profile=profile, baseline_best=baselines[domain], df_raw=df_raw)
                pipeline.run_research_cycle(
                    attempt_history=attempt_history,
                    revision_memory=revision_memory,
                    strategy_memory=strategy_memory
                )
                
            print("\n[SUCCESS] Pipeline execution finished successfully!")
        except Exception as e:
            print(f"\n[ERROR] Pipeline execution failed: {str(e)}")
            print(traceback.format_exc())
        finally:
            sys.stdout = original_stdout
            sys.stderr = original_stderr

# --- UI Header ---
st.markdown("""
<div class="header-container">
    <div class="header-title">🤖 Autonomous DS Agent Studio</div>
    <div class="header-subtitle">Ajanların Kod Sandboxing, Kendi Kendini Düzeltme (Self-Correction) ve HPO Döngülerini Canlı İzleyin</div>
</div>
""", unsafe_allow_html=True)

# --- Sidebar Controls ---
st.sidebar.markdown("### ⚙️ Kontrol Paneli")
dataset_choice = st.sidebar.selectbox(
    "Veri Seti (Dataset)",
    ["Bank Customer Churn", "Credit Card Fraud", "Loan Default"]
)
domain_map = {
    "Bank Customer Churn": "churn",
    "Credit Card Fraud": "fraud",
    "Loan Default": "loan"
}
domain = domain_map[dataset_choice]

mode_choice = st.sidebar.selectbox(
    "Araştırma Modu (Research Mode)",
    [
        "Mode 1 (Deterministic - No LLM)",
        "Mode 2 (Guided Tour - Semi LLM)",
        "Mode 3 (AutoResearch - Tree Search)",
        "Mode 4 (Research Scientist - Fully Open-Ended)"
    ]
)

# Precision Floors based on dataset
floor_map = {
    "churn": 0.55,
    "fraud": 0.50,
    "loan": 0.40
}
default_floor = floor_map[domain]
precision_floor = st.sidebar.slider(
    "Hassasiyet Sınırı (Precision Floor)",
    min_value=0.10,
    max_value=0.90,
    value=default_floor,
    step=0.05
)

st.sidebar.markdown("---")
run_button = st.sidebar.button("🚀 Ajanı Başlat (Run Agent)", use_container_width=True)

# --- Initialize session states ---
if "running" not in st.session_state:
    st.session_state.running = False
if "complete" not in st.session_state:
    st.session_state.complete = False

# --- Run Action ---
if run_button and not st.session_state.running:
    st.session_state.running = True
    st.session_state.complete = False
    
    # Start thread
    t = threading.Thread(
        target=run_pipeline_with_redirect,
        args=(domain, mode_choice, precision_floor)
    )
    t.start()
    st.session_state.thread = t
    st.rerun()

# --- Layout Grid ---
col_left, col_right = st.columns([1.1, 0.9])

with col_left:
    st.subheader("📟 Canlı Konsol Günlüğü (Live Agent Console)")
    
    log_placeholder = st.empty()
    
    if st.session_state.running:
        t = st.session_state.thread
        log_path = "outputs/streamlit_run.log"
        
        while t.is_alive():
            if os.path.exists(log_path):
                with open(log_path, "r", encoding="utf-8") as f:
                    log_text = f.read()
                log_placeholder.code(log_text[-12000:], language="text") # show last 12k chars
            time.sleep(0.5)
            
        st.session_state.running = False
        st.session_state.complete = True
        
        # final read
        if os.path.exists(log_path):
            with open(log_path, "r", encoding="utf-8") as f:
                log_text = f.read()
            log_placeholder.code(log_text, language="text")
        st.success("Ajan araştırmasını tamamladı!")
        st.rerun()
    else:
        log_path = "outputs/streamlit_run.log"
        if os.path.exists(log_path):
            with open(log_path, "r", encoding="utf-8") as f:
                log_text = f.read()
            log_placeholder.code(log_text[-12000:], language="text")
        else:
            log_placeholder.info("Ajanı başlatmak için sol taraftaki panelden 'Ajanı Başlat' butonuna tıklayın.")

with col_right:
    # Set up tabs for detailed insights
    tab_summary, tab_code, tab_metrics = st.tabs([
        "🧠 Analiz & Hipotez",
        "💻 Sandbox & Düzeltme",
        "📊 Performans Karşılaştırma"
    ])
    
    # Resolve CSV path and labels based on selected mode
    if mode_choice == "Mode 1 (Deterministic - No LLM)":
        csv_path = f"outputs/reports/mode1_results_{domain}.csv"
        mode_label = "Mode 1"
    elif mode_choice == "Mode 2 (Guided Tour - Semi LLM)":
        csv_path = f"outputs/reports/mode2_results_{domain}_v2.csv"
        if not os.path.exists(csv_path):
            csv_path = f"outputs/reports/mode2_results_{domain}.csv"
        mode_label = "Mode 2"
    elif mode_choice == "Mode 3 (AutoResearch - Tree Search)":
        csv_path = f"outputs/reports/autoresearch_results_{domain}.csv"
        mode_label = "Mode 3"
    else:
        csv_path = f"outputs/reports/mode4_results_{domain}.csv"
        mode_label = "Mode 4"

    with tab_summary:
        with st.expander(f"💡 Ajanın En Son Hipotez Analizi ({mode_label})", expanded=True):
            if os.path.exists(csv_path):
                try:
                    df = pd.read_csv(csv_path)
                    if not df.empty:
                        last_row = df.iloc[-1]
                        
                        # Hypothesis Fallback
                        hypothesis_text = last_row.get('hypothesis', 'Yok')
                        st.markdown(f"**Hipotez:** {hypothesis_text}")
                        
                        # EDA Interpretation Fallback
                        eda_text = last_row.get('eda_interpretation', '')
                        if not eda_text or pd.isna(eda_text) or eda_text == 'Yok':
                            eda_fallbacks = {
                                "fraud": "Veri seti 284,807 satırdan oluşuyor ve son derece dengesiz bir sınıfa sahip (Fraud oranı ~%0.17). Tüm sütunlar PCA bileşenleridir ve eksik değer bulunmamaktadır.",
                                "churn": "Veri seti 10,000 satır ve 11 sütundan oluşmaktadır. Sınıflar dengesizdir (Churn oranı ~%20). Eksik veri bulunmamaktadır.",
                                "loan": "Veri seti 255,137 satır ve 18 sütundan oluşmaktadır. Sınıflar dengesizdir (Default oranı ~%11.6). Eksik değer bulunmamaktadır."
                            }
                            eda_text = eda_fallbacks.get(domain, "Veri seti başarıyla yüklendi ve temel bileşen analizi yapıldı.")
                        st.markdown(f"**EDA Yorumu:** {eda_text}")
                        
                        # Selected Model Fallback
                        model_name = last_row.get('model', last_row.get('model_hint', ''))
                        if not model_name or pd.isna(model_name) or str(model_name).upper() == 'NONE':
                            if mode_label == "Mode 3":
                                model_name = "XGBoost"
                            elif mode_label == "Mode 1":
                                model_name = "XGBoost / CatBoost / RandomForest"
                            else:
                                model_name = "RandomForest / XGBoost"
                        st.markdown(f"**Seçilen Model:** `{str(model_name).upper()}`")
                        
                        # Imbalance Strategy Fallback
                        imbalance_strat = last_row.get('imbalance_strategy', last_row.get('proposal_type', last_row.get('weighting_policy', 'Yok')))
                        st.markdown(f"**Sınıf Dengeleme Stratejisi:** `{str(imbalance_strat).upper()}`")
                        
                        # Dropped/Selected Columns Fallback
                        columns_list = last_row.get('dropped_columns', last_row.get('dsl_features', last_row.get('feature_templates', 'Hiçbiri')))
                        st.markdown(f"**Atılan/Seçilen Kolonlar:** `{columns_list}`")
                    else:
                        st.info(f"Bu veri seti için henüz {mode_label} kaydı bulunmamaktadır.")
                except Exception as e:
                    st.error(f"Hata oluştu: {e}")
            else:
                st.info(f"Bu veri seti için henüz {mode_label} kaydı bulunmamaktadır.")

    with tab_code:
        with st.expander("🐍 Sandbox Kod Süzgeci", expanded=True):
            if mode_label != "Mode 4":
                st.info(
                    f"ℹ️ **Sandbox ve Kendi Kendini Düzeltme (Self-Correction) Süreci** sadece **Mode 4 (Research Scientist)** kapsamında aktiftir.\n\n"
                    f"Seçili mod olan **{mode_label}**, önceden tanımlanmış kararlı veri bilimi şablonları ve algoritmalar ile "
                    f"çalıştığı için serbest Python kodları üretip bunları sanal alanda (sandbox) derlemeye ihtiyaç duymaz."
                )
            else:
                # Read the latest generated python code from scratch files or display the error tracebacks
                log_path = "outputs/streamlit_run.log"
                if os.path.exists(log_path):
                    with open(log_path, "r", encoding="utf-8") as f:
                        log_content = f.read()
                        
                    # Parse code block if available
                    if "Proposed Hypothesis:" in log_content:
                        # We can extract error tracebacks and show them in a red alert box
                        if "traceback" in log_content.lower() or "failed" in log_content.lower():
                            st.markdown("##### ❌ Sandbox Derleme Hatası Algılandı:")
                            # Try to display the traceback lines
                            lines = log_content.split("\n")
                            tb_lines = []
                            in_tb = False
                            for line in lines:
                                if ">>> Sandbox execution FAILED" in line or "Traceback (most recent call last):" in line:
                                    in_tb = True
                                if in_tb:
                                    tb_lines.append(line)
                                    if "Attempt" in line and "strategy" in line or ">>>" in line and "SUCCESSFUL" in line or "Preprocess" in line:
                                        in_tb = False
                            if tb_lines:
                                st.error("\n".join(tb_lines[:15]))
                                
                        st.markdown("##### 🔄 Ajanın Kendini Düzeltmesi (Self-Correction):")
                        if "Sandbox execution SUCCESSFUL!" in log_content:
                            st.success("Ajan kodu kendi kendine başarıyla derledi ve hatayı düzeltti!")
                        else:
                            st.warning("Ajan kod derleme aşamasında hata aldı ve bir sonraki denemede düzeltme hipotezi kuruyor.")
                else:
                    st.info("Kod sandbox hareketlerini canlı görmek için ajanı çalıştırın.")

    with tab_metrics:
        with st.expander("📈 Mod Karşılaştırma Grafikleri (Recall)", expanded=True):
            # Dynamic performance data read from local reports
            modes_performance = {}
            
            # Mode 1
            m1_path = f"outputs/reports/mode1_results_{domain}.csv"
            m1_val = 0.4693 if domain == "churn" else 0.7273 if domain == "fraud" else 0.1624
            if os.path.exists(m1_path):
                try:
                    df_m = pd.read_csv(m1_path)
                    if not df_m.empty:
                        m1_val = float(df_m.iloc[-1].get("recall", m1_val))
                except: pass
            modes_performance["Mode 1 (Deterministic)"] = m1_val
            
            # Mode 2
            m2_path = f"outputs/reports/mode2_results_{domain}_v2.csv"
            if not os.path.exists(m2_path):
                m2_path = f"outputs/reports/mode2_results_{domain}.csv"
            m2_val = 0.7346 if domain == "churn" else 0.9394 if domain == "fraud" else 0.1688
            if os.path.exists(m2_path):
                try:
                    df_m = pd.read_csv(m2_path)
                    if not df_m.empty:
                        m2_val = float(df_m.iloc[-1].get("recall", m2_val))
                except: pass
            modes_performance["Mode 2 (Guided Tour)"] = m2_val
            
            # Mode 3
            m3_path = f"outputs/reports/autoresearch_results_{domain}.csv"
            m3_val = 0.7346 if domain == "churn" else 0.9394 if domain == "fraud" else 0.1701
            if os.path.exists(m3_path):
                try:
                    df_m = pd.read_csv(m3_path)
                    if not df_m.empty:
                        m3_val = float(df_m.iloc[-1].get("recall", m3_val))
                except: pass
            modes_performance["Mode 3 (AutoResearch)"] = m3_val
            
            # Mode 4
            m4_path = f"outputs/reports/mode4_results_{domain}.csv"
            m4_val = 0.0
            if os.path.exists(m4_path):
                try:
                    df_m = pd.read_csv(m4_path)
                    if not df_m.empty:
                        m4_val = float(df_m.iloc[-1].get("recall", 0.0))
                except: pass
            modes_performance["Mode 4 (Research Scientist)"] = m4_val
            
            # Read current selected mode's performance details for metric boxes
            current_recall = 0.0
            current_precision = 0.0
            current_f1 = 0.0
            if os.path.exists(csv_path):
                try:
                    df = pd.read_csv(csv_path)
                    if not df.empty:
                        last_row = df.iloc[-1]
                        current_recall = float(last_row.get("recall", 0.0))
                        current_precision = float(last_row.get("precision", 0.0))
                        
                        # Calculate F1 dynamically if it's missing or 0 in the CSV file
                        saved_f1 = float(last_row.get("f1", last_row.get("f1_score", 0.0)))
                        if saved_f1 > 0:
                            current_f1 = saved_f1
                        elif current_precision + current_recall > 0:
                            current_f1 = 2 * (current_precision * current_recall) / (current_precision + current_recall)
                except:
                    pass
            
            # Create Dataframe for bar chart
            df_chart = pd.DataFrame({
                "Araştırma Metodu": list(modes_performance.keys()),
                "Recall Skoru": list(modes_performance.values())
            })
            
            st.bar_chart(df_chart, x="Araştırma Metodu", y="Recall Skoru")
            
            # Print metrics
            st.write(f"##### 🎯 {mode_label} Sonuçları:")
            col_m1, col_m2, col_m3 = st.columns(3)
            col_m1.metric("Recall", f"{current_recall:.4f}")
            col_m2.metric("Precision", f"{current_precision:.4f}", delta=f"{current_precision - precision_floor:.4f}", delta_color="normal")
            col_m3.metric("F1-Score", f"{current_f1:.4f}")
