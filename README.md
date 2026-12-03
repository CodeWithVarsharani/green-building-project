# 🏙️ EcoBuild Studio — AI Green Building Digital Twin

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://codewithvarsharani-green-building-project-app-9cp3vq.streamlit.app)
![Python](https://img.shields.io/badge/Python-3.12%2B-blue)
![Scikit-Learn](https://img.shields.io/badge/ML-Random%20Forest-orange)
![Groq AI](https://img.shields.io/badge/AI%20Advisor-Groq%20LLM-teal)

**EcoBuild Studio** is an interactive AI-powered digital twin and sustainability scoring dashboard that predicts building **Heating Load** and **Cooling Load (kWh/m²)** from architectural geometry, rates Net-Zero efficiency, logs simulations to SQLite, and provides live optimization advice via **EcoBot** (powered by Groq).

🔗 **Live Deployed App:** [EcoBuild Studio on Streamlit Cloud](https://codewithvarsharani-green-building-project-app-9cp3vq.streamlit.app)

---

## ✨ Key Features

- **⚡ Real-Time Thermal Load Prediction:** Multi-output `RandomForestRegressor` trained on the UCI Energy Efficiency Dataset (768 building configurations) predicts Heating and Cooling loads simultaneously.
- **🌿 0–100 Green Efficiency Score:** Benchmarks every design against the dataset median to classify buildings as **Eco-Efficient** or **High-Consumption**.
- **🎛️ One-Click Architectural Presets:** Instantly test and compare **🌿 Eco Villa**, **🏢 Standard**, and **🔥 Glass Tower** designs.
- **🔬 What-If Glazing Simulator:** Interactive Plotly sensitivity curve illustrating how window glazing ratio (`0% → 40%`) impacts thermal demand.
- **🗄️ Persistent SQLite Simulation Log:** Save, review, and manage building test records inside `database/predictions.db`.
- **💬 Floating EcoBot AI Advisor:** Context-aware Groq LLM assistant that reads live slider values and recommends actionable architectural improvements.

---

## 🛠️ Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **Frontend & UI** | Streamlit, Custom Glassmorphic CSS, Plotly (`graph_objects`, `express`) |
| **Machine Learning** | Scikit-Learn (Multi-Output Random Forest), Pandas, NumPy, Joblib |
| **Database** | SQLite3 (`database/predictions.db`) |
| **Generative AI** | Groq Cloud API (`groq`), `python-dotenv` |

---

## 📁 Project Structure

```text
green-building-project/
├── model/
│   ├── building_energy_model.pkl   # Trained Multi-Output Random Forest model
│   └── building_metadata.pkl       # Dataset medians, feature stats & bounds
├── database/
│   └── predictions.db              # Auto-generated SQLite simulation history
├── app.py                          # Main Streamlit dashboard & EcoBot integration
├── requirements.txt                # Python dependencies for deployment
├── .gitignore                      # Excludes .env, .venv, and local cache files
└── README.md                       # Project documentation
