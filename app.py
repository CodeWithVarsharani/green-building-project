import os
import sqlite3
from pathlib import Path
from datetime import datetime
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
import plotly.express as px
from groq import Groq
from dotenv import load_dotenv

# Load GROQ_API_KEY from .env (overrides any old cached environment variable)
load_dotenv(override=True)

# ==========================================
# 1. PAGE CONFIG & MIDNIGHT OCEAN + CYAN/AMBER CSS
# ==========================================
st.set_page_config(
    page_title="EcoBuild Studio | AI Green Building Twin",
    page_icon="🏙️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .stApp {
        background: radial-gradient(circle at top right, #0f2942 0%, #09131f 55%, #060d15 100%);
        color: #f1f5f9;
    }
    section[data-testid="stSidebar"] {
        background-color: #0b192c;
        border-right: 1px solid rgba(56, 189, 248, 0.2);
    }
    .hero-banner {
        background: linear-gradient(135deg, rgba(14, 116, 144, 0.45), rgba(30, 58, 138, 0.55));
        border: 1px solid rgba(56, 189, 248, 0.35);
        border-radius: 18px;
        padding: 24px 30px;
        margin-bottom: 22px;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.4);
    }
    .hero-banner h1 {
        color: #ffffff;
        font-size: 1.95rem;
        margin: 0;
        font-weight: 800;
    }
    .hero-banner p {
        color: #bae6fd;
        margin: 6px 0 0 0;
        font-size: 0.98rem;
    }
    .kpi-card {
        background: rgba(15, 23, 42, 0.72);
        backdrop-filter: blur(12px);
        border: 1px solid rgba(56, 189, 248, 0.22);
        border-top: 4px solid #38bdf8;
        border-radius: 14px;
        padding: 18px 16px;
        text-align: center;
        box-shadow: 0 6px 22px rgba(0, 0, 0, 0.3);
    }
    .kpi-card.amber {
        border-top-color: #f59e0b;
    }
    .kpi-label {
        color: #7dd3fc;
        font-size: 0.8rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.8px;
    }
    .kpi-val {
        color: #ffffff;
        font-size: 1.95rem;
        font-weight: 800;
        margin: 6px 0 2px 0;
    }
    .kpi-sub {
        color: #94a3b8;
        font-size: 0.8rem;
    }
    .status-pill-eco {
        background: linear-gradient(135deg, #065f46, #0d9488);
        border: 1px solid #2dd4bf;
        color: #ecfdf5;
        padding: 16px;
        border-radius: 14px;
        text-align: center;
        font-weight: 700;
        font-size: 1.05rem;
    }
    .status-pill-high {
        background: linear-gradient(135deg, #7c2d12, #b45309);
        border: 1px solid #fbbf24;
        color: #fffbeb;
        padding: 16px;
        border-radius: 14px;
        text-align: center;
        font-weight: 700;
        font-size: 1.05rem;
    }
    div[data-testid="stPopover"] {
        position: fixed;
        bottom: 26px;
        right: 28px;
        z-index: 9999;
        width: auto !important;
    }
    div[data-testid="stPopover"] > button {
        background: linear-gradient(135deg, #0284c7, #0d9488) !important;
        color: #ffffff !important;
        border: 2px solid #7dd3fc !important;
        border-radius: 999px !important;
        padding: 12px 22px !important;
        font-size: 1.02rem !important;
        font-weight: 700 !important;
        box-shadow: 0 8px 25px rgba(2, 132, 199, 0.55) !important;
    }
    div[data-testid="stPopoverBody"] {
        width: 390px !important;
        max-width: 92vw !important;
        background-color: #0b192c !important;
        border: 1px solid rgba(56, 189, 248, 0.45) !important;
        border-radius: 16px !important;
    }
</style>
""", unsafe_allow_html=True)

# ==========================================
# 2. CLEAN FOLDER PATHS & SQLITE DATABASE SETUP
# ==========================================
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"
DB_DIR = BASE_DIR / "database"
DB_DIR.mkdir(exist_ok=True)
DB_PATH = DB_DIR / "predictions.db"

def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            compactness REAL,
            height REAL,
            glazing REAL,
            heating_load REAL,
            cooling_load REAL,
            total_load REAL,
            green_score INTEGER,
            rating TEXT
        )
    """)
    conn.commit()
    conn.close()

init_db()

# ==========================================
# 3. GROQ CLIENT & AUTO MODEL DETECTOR
# ==========================================
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "").strip()
groq_client = Groq(api_key=GROQ_API_KEY) if GROQ_API_KEY else None

@st.cache_data(ttl=3600)
def get_working_groq_model():
    if not groq_client:
        return "openai/gpt-oss-20b"
    preferred = [
        "openai/gpt-oss-20b",
        "openai/gpt-oss-120b",
        "qwen/qwen3-32b",
        "moonshotai/kimi-k2-instruct",
        "llama-3.1-8b-instant",
        "llama-3.3-70b-versatile",
    ]
    try:
        all_models = [m.id for m in groq_client.models.list().data]
        for candidate in preferred:
            if candidate in all_models:
                return candidate
        blocked = ["whisper", "guard", "tts", "vision", "embed", "orpheus", "playai", "canopylabs", "compound"]
        chat_models = [m for m in all_models if not any(tag in m.lower() for tag in blocked)]
        if chat_models:
            return chat_models[0]
    except Exception:
        pass
    return "openai/gpt-oss-20b"

# ==========================================
# 4. LOAD ML MODEL & METADATA (FROM model/ OR ROOT)
# ==========================================
@st.cache_resource
def load_assets():
    model_path = MODEL_DIR / "building_energy_model.pkl"
    meta_path = MODEL_DIR / "building_metadata.pkl"
    if not model_path.exists():
        model_path = BASE_DIR / "building_energy_model.pkl"
        meta_path = BASE_DIR / "building_metadata.pkl"
    return joblib.load(model_path), joblib.load(meta_path)

model, meta = load_assets()

# ==========================================
# 5. HERO HEADER & SIDEBAR PRESETS
# ==========================================
st.markdown("""
<div class="hero-banner">
    <h1>🏙️ EcoBuild Studio — AI Green Building Digital Twin</h1>
    <p>Real-time HVAC thermal load prediction, SQLite database logging, Net-Zero scoring & Groq AI advisor.</p>
</div>
""", unsafe_allow_html=True)

if "preset_vals" not in st.session_state:
    st.session_state.preset_vals = None

st.sidebar.header("⚡ Quick Architecture Presets")
p1, p2, p3 = st.sidebar.columns(3)
if p1.button("🌿 Eco Villa", width="stretch"):
    st.session_state.preset_vals = {
        "Relative Compactness": 0.74, "Surface Area": 686.0, "Wall Area": 245.0,
        "Roof Area": 220.5, "Overall Height": 3.5, "Orientation": 2.0,
        "Glazing Area": 0.0, "Glazing Area Distribution": 0.0
    }
if p2.button("🏢 Standard", width="stretch"):
    st.session_state.preset_vals = {
        "Relative Compactness": 0.79, "Surface Area": 637.0, "Wall Area": 318.5,
        "Roof Area": 147.0, "Overall Height": 7.0, "Orientation": 3.0,
        "Glazing Area": 0.10, "Glazing Area Distribution": 1.0
    }
if p3.button("🔥 Glass Tower", width="stretch"):
    st.session_state.preset_vals = {
        "Relative Compactness": 0.98, "Surface Area": 514.5, "Wall Area": 294.0,
        "Roof Area": 110.25, "Overall Height": 7.0, "Orientation": 4.0,
        "Glazing Area": 0.40, "Glazing Area Distribution": 3.0
    }

st.sidebar.divider()
st.sidebar.header("📐 Building Geometry & Envelope")

user_inputs = {}
ori_labels = {2.0: "2 — North", 3.0: "3 — East", 4.0: "4 — South", 5.0: "5 — West"}
ga_labels = {0.0: "0% (No Glazing)", 0.10: "10% Glazing", 0.25: "25% Glazing", 0.40: "40% Glazing"}
gad_labels = {0.0: "0 — None", 1.0: "1 — Uniform", 2.0: "2 — North", 3.0: "3 — East", 4.0: "4 — South", 5.0: "5 — West"}

for col in meta["feature_cols"]:
    stats = meta["stats"][col]
    default_v = (
        st.session_state.preset_vals[col]
        if st.session_state.preset_vals and col in st.session_state.preset_vals
        else float(stats["median"])
    )

    if col == "Orientation":
        opts = [2.0, 3.0, 4.0, 5.0]
        idx = opts.index(default_v) if default_v in opts else 0
        user_inputs[col] = st.sidebar.selectbox("Building Orientation", opts, index=idx, format_func=lambda x: ori_labels[x])
    elif col == "Overall Height":
        opts = [3.5, 7.0]
        idx = opts.index(default_v) if default_v in opts else 0
        user_inputs[col] = st.sidebar.selectbox("Overall Height (m)", opts, index=idx, format_func=lambda x: f"{x} m ({'1 Story' if x == 3.5 else '2 Stories'})")
    elif col == "Glazing Area":
        opts = [0.0, 0.10, 0.25, 0.40]
        closest = min(opts, key=lambda x: abs(x - default_v))
        user_inputs[col] = st.sidebar.selectbox("Glazing Area Ratio", opts, index=opts.index(closest), format_func=lambda x: ga_labels[x])
    elif col == "Glazing Area Distribution":
        opts = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
        closest = min(opts, key=lambda x: abs(x - default_v))
        user_inputs[col] = st.sidebar.selectbox("Glazing Distribution", opts, index=opts.index(closest), format_func=lambda x: gad_labels[x])
    else:
        clamped_default = float(np.clip(default_v, float(stats["min"]), float(stats["max"])))
        user_inputs[col] = st.sidebar.slider(col, float(stats["min"]), float(stats["max"]), clamped_default)

# ==========================================
# 6. REAL-TIME ML INFERENCE & GREEN SCORE
# ==========================================
input_df = pd.DataFrame([{c: user_inputs[c] for c in meta["feature_cols"]}])
preds = model.predict(input_df)[0]
heating_load, cooling_load = float(preds[0]), float(preds[1])
total_load = heating_load + cooling_load
is_eco_efficient = total_load <= meta["median_total"]

min_bound = min(16.5, meta["median_total"] * 0.4)
max_bound = max(91.0, meta["median_total"] * 2.2)
green_score = int(np.clip(round(((max_bound - total_load) / (max_bound - min_bound)) * 100), 0, 100))
rating_text = "Eco-Efficient" if is_eco_efficient else "High-Consumption"

# ==========================================
# 7. KPI CARDS ROW
# ==========================================
k1, k2, k3, k4 = st.columns([1, 1, 1, 1.25])

with k1:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">🔥 Heating Load</div>
        <div class="kpi-val">{heating_load:.1f}</div>
        <div class="kpi-sub">kWh/m² (Median: {meta['median_heating']:.1f})</div>
    </div>
    """, unsafe_allow_html=True)

with k2:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">❄️ Cooling Load</div>
        <div class="kpi-val">{cooling_load:.1f}</div>
        <div class="kpi-sub">kWh/m² (Median: {meta['median_cooling']:.1f})</div>
    </div>
    """, unsafe_allow_html=True)

with k3:
    delta_val = total_load - meta["median_total"]
    card_cls = "kpi-card" if is_eco_efficient else "kpi-card amber"
    st.markdown(f"""
    <div class="{card_cls}">
        <div class="kpi-label">⚡ Total Thermal Load</div>
        <div class="kpi-val">{total_load:.1f}</div>
        <div class="kpi-sub">{delta_val:+.1f} kWh/m² vs Benchmark</div>
    </div>
    """, unsafe_allow_html=True)

with k4:
    if is_eco_efficient:
        st.markdown(f"""
        <div class="status-pill-eco">
            🌿 ECO-EFFICIENT DESIGN<br>
            <span style="font-size:1.35rem;">Green Score: {green_score}/100</span>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="status-pill-high">
            ⚠️ HIGH-CONSUMPTION<br>
            <span style="font-size:1.35rem;">Green Score: {green_score}/100</span>
        </div>
        """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ==========================================
# 8. MULTI-TAB INTERACTIVE ANALYTICS & DATABASE LOG
# ==========================================
tab1, tab2, tab3 = st.tabs([
    "📊 Thermal & Sustainability Analytics",
    "🔬 What-If Glazing Simulator",
    "🗄️ SQLite Database Log"
])

with tab1:
    c_gauge, c_bar = st.columns([1, 1.35])

    with c_gauge:
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=green_score,
            delta={'reference': 50, 'increasing': {'color': "#2dd4bf"}, 'decreasing': {'color': "#f59e0b"}},
            number={'suffix': "/100", 'font': {'size': 38, 'color': "#ffffff"}},
            title={'text': "Net-Zero Efficiency Score", 'font': {'size': 16, 'color': "#bae6fd"}},
            gauge={
                'axis': {'range': [0, 100], 'tickcolor': "#7dd3fc"},
                'bar': {'color': "#2dd4bf" if is_eco_efficient else "#f59e0b"},
                'bgcolor': "rgba(255,255,255,0.05)",
                'steps': [
                    {'range': [0, 45], 'color': "rgba(245, 158, 11, 0.25)"},
                    {'range': [45, 70], 'color': "rgba(56, 189, 248, 0.22)"},
                    {'range': [70, 100], 'color': "rgba(45, 212, 191, 0.28)"}
                ],
            }
        ))
        fig_gauge.update_layout(
            height=330,
            margin=dict(l=20, r=20, t=45, b=15),
            paper_bgcolor="rgba(0,0,0,0)",
            font={'color': "#f1f5f9"}
        )
        st.plotly_chart(fig_gauge, width="stretch")

    with c_bar:
        comp_df = pd.DataFrame({
            "Metric": ["Heating Load", "Cooling Load", "Total Thermal Load",
                       "Heating Load", "Cooling Load", "Total Thermal Load"],
            "kWh/m²": [
                heating_load, cooling_load, total_load,
                meta["median_heating"], meta["median_cooling"], meta["median_total"]
            ],
            "Source": ["Your Building"] * 3 + ["Benchmark Median"] * 3
        })
        fig_bar = px.bar(
            comp_df, x="Metric", y="kWh/m²", color="Source", barmode="group",
            text_auto=".1f",
            color_discrete_map={
                "Your Building": "#2dd4bf" if is_eco_efficient else "#f59e0b",
                "Benchmark Median": "#38bdf8"
            },
            title="Thermal Demand vs. UCI Dataset Median"
        )
        fig_bar.update_layout(
            height=330,
            margin=dict(l=15, r=15, t=45, b=15),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font={'color': "#f1f5f9"},
            xaxis_title="",
            yaxis_title="Energy Load (kWh/m²)",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        fig_bar.update_yaxes(gridcolor="rgba(255,255,255,0.08)")
        st.plotly_chart(fig_bar, width="stretch")

with tab2:
    st.markdown("See how changing **Glazing Area (0% → 40%)** affects your exact building design in real time:")
    glazing_levels = [0.0, 0.10, 0.25, 0.40]
    sim_rows = []
    for g in glazing_levels:
        temp_inputs = user_inputs.copy()
        temp_inputs["Glazing Area"] = g
        temp_df = pd.DataFrame([{c: temp_inputs[c] for c in meta["feature_cols"]}])
        p = model.predict(temp_df)[0]
        sim_rows.append({
            "Glazing Ratio": f"{int(g*100)}%",
            "Heating Load": round(float(p[0]), 2),
            "Cooling Load": round(float(p[1]), 2),
            "Total Load": round(float(p[0] + p[1]), 2)
        })
    sim_df = pd.DataFrame(sim_rows)
    fig_sim = px.line(
        sim_df, x="Glazing Ratio", y=["Heating Load", "Cooling Load", "Total Load"],
        markers=True,
        color_discrete_sequence=["#f59e0b", "#38bdf8", "#2dd4bf"],
        title="Sensitivity Curve: Impact of Window Area on Your Building"
    )
    fig_sim.update_layout(
        height=320,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={'color': "#f1f5f9"},
        yaxis_title="kWh/m²"
    )
    fig_sim.update_yaxes(gridcolor="rgba(255,255,255,0.08)")
    st.plotly_chart(fig_sim, width="stretch")

with tab3:
    db_c1, db_c2 = st.columns([1.3, 4])
    if db_c1.button("💾 Save to SQLite Database"):
        conn = sqlite3.connect(DB_PATH)
        conn.execute(
            """INSERT INTO predictions
               (timestamp, compactness, height, glazing, heating_load, cooling_load, total_load, green_score, rating)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                round(user_inputs["Relative Compactness"], 2),
                user_inputs["Overall Height"],
                user_inputs["Glazing Area"],
                round(heating_load, 2),
                round(cooling_load, 2),
                round(total_load, 2),
                green_score,
                rating_text
            )
        )
        conn.commit()
        conn.close()
        st.toast("Saved prediction to database/predictions.db!")

    conn = sqlite3.connect(DB_PATH)
    history_df = pd.read_sql_query("SELECT * FROM predictions ORDER BY id DESC LIMIT 20", conn)
    conn.close()

    if not history_df.empty:
        st.dataframe(history_df, width="stretch")
        if db_c2.button("🗑️ Clear Database Records"):
            conn = sqlite3.connect(DB_PATH)
            conn.execute("DELETE FROM predictions")
            conn.commit()
            conn.close()
            st.rerun()
    else:
        st.info("Click **💾 Save to SQLite Database** to record your current building simulation into `database/predictions.db`.")

# ==========================================
# 9. FLOATING CHATBOT ICON -> COMPACT POPUP WINDOW
# ==========================================
if "chat_history" not in st.session_state:
    st.session_state.chat_history = [
        {
            "role": "assistant",
            "content": "Hi! I'm **EcoBot**. Click a quick prompt below or ask me how to optimize your building's energy load."
        }
    ]

def ask_ecobot(prompt_text):
    st.session_state.chat_history.append({"role": "user", "content": prompt_text})
    if not groq_client:
        st.session_state.chat_history.append({
            "role": "assistant",
            "content": "⚠️ GROQ_API_KEY not found in `.env`. Add your key to `.env` and restart Streamlit."
        })
        return

    specs_text = "\n".join([f"- {k}: {v}" for k, v in user_inputs.items()])
    system_prompt = (
        "You are EcoBot, a concise, expert green-building architectural advisor embedded in EcoBuild Studio "
        "(trained on the UCI Energy Efficiency Dataset using a Random Forest Regressor). Use the live parameters "
        "and predictions below to provide actionable advice in 3–4 short bullet points.\n\n"
        f"Live Building Parameters:\n{specs_text}\n\n"
        f"Live Predictions:\n"
        f"- Heating Load: {heating_load:.2f} kWh/m² (Median: {meta['median_heating']:.2f})\n"
        f"- Cooling Load: {cooling_load:.2f} kWh/m² (Median: {meta['median_cooling']:.2f})\n"
        f"- Total Thermal Load: {total_load:.2f} kWh/m² (Median: {meta['median_total']:.2f})\n"
        f"- Green Score: {green_score}/100 ({rating_text})"
    )
    try:
        active_model = get_working_groq_model()
        response = groq_client.chat.completions.create(
            model=active_model,
            messages=[
                {"role": "system", "content": system_prompt},
                *[
                    {"role": m["role"], "content": m["content"]}
                    for m in st.session_state.chat_history[-6:]
                ]
            ],
            temperature=0.5,
            max_tokens=260,
        )
        bot_reply = response.choices[0].message.content.strip()
    except Exception as e:
        bot_reply = f"⚠️ Groq API error: {str(e)}"
    st.session_state.chat_history.append({"role": "assistant", "content": bot_reply})

with st.popover("💬 EcoBot"):
    st.markdown("#### 🤖 EcoBot AI Advisor")
    st.caption("Connected to your live building parameters")

    qb1, qb2 = st.columns(2)
    if qb1.button("🔍 Audit Results", width="stretch"):
        ask_ecobot("Audit my current heating load, cooling load, and Green Score.")
    if qb2.button("⚡ Lower Load", width="stretch"):
        ask_ecobot("What are the top 2 changes to reduce my building's total thermal load?")

    chat_box = st.container(height=270)
    with chat_box:
        for msg in st.session_state.chat_history:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

    with st.form("popup_chat_form", clear_on_submit=True):
        c_in, c_btn = st.columns([4, 1.3])
        typed_q = c_in.text_input("Ask EcoBot...", label_visibility="collapsed", placeholder="Ask about your building...")
        submitted = c_btn.form_submit_button("Send", width="stretch")
        if submitted and typed_q.strip():
            ask_ecobot(typed_q.strip())
            st.rerun()