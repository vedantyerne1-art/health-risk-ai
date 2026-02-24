# streamlit_app.py
# ✅ Local-only Streamlit App (Colorful + Premium)
# ✅ Two dashboards: User + Admin (strict privacy)
# ✅ User-friendly: Top Navbar, Sidebar icons, 3-step wizard, review screen
# ✅ Results: Interactive visuals (donut, gauges, trend lines, scenario compare)
# ✅ “Future Risk” projection (5-year simulation) + saved properly in DB
# ✅ History: pick any saved run and replay all charts
# ✅ Live Monitoring: auto-refresh (works if streamlit_autorefresh installed; otherwise manual refresh)

import os
import json
import time
import sqlite3
import hashlib
from io import BytesIO
from typing import Optional, Dict, Tuple, List

import joblib
import numpy as np
import pandas as pd
import streamlit as st

import matplotlib.pyplot as plt
import shap

from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

# ---------------------------------------------------------
# 0) PAGE CONFIG
# ---------------------------------------------------------
st.set_page_config(page_title="Health Risk Intelligence", page_icon="🧠", layout="wide")

# ---------------------------------------------------------
# 1) PATHS (LOCAL SAFE)
# ---------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
os.makedirs(DATA_DIR, exist_ok=True)
DB_PATH = os.path.join(DATA_DIR, "risk_history.db")


def pick_path(*candidates: str) -> str:
    for p in candidates:
        if os.path.exists(p):
            return p
    return candidates[0]


DIABETES_MODEL_PATH = pick_path(
    os.path.join(BASE_DIR, "models", "diabetes_model.pkl"),
    os.path.join(BASE_DIR, "diabetes_model.pkl"),
)
HEART_MODEL_PATH = pick_path(
    os.path.join(BASE_DIR, "models", "heart_model.pkl"),
    os.path.join(BASE_DIR, "heart_model.pkl"),
)
HYPER_MODEL_PATH = pick_path(
    os.path.join(BASE_DIR, "models", "hypertension_model.pkl"),
    os.path.join(BASE_DIR, "hypertension_model.pkl"),
)

DIABETES_META_PATH = pick_path(
    os.path.join(BASE_DIR, "models", "diabetes_model_meta.json"),
    os.path.join(BASE_DIR, "diabetes_model_meta.json"),
)
HEART_META_PATH = pick_path(
    os.path.join(BASE_DIR, "models", "heart_model_meta.json"),
    os.path.join(BASE_DIR, "heart_model_meta.json"),
)
HYPER_META_PATH = pick_path(
    os.path.join(BASE_DIR, "models", "hypertension_model_meta.json"),
    os.path.join(BASE_DIR, "hypertension_model_meta.json"),
)

# ---------------------------------------------------------
# 2) COLORFUL PREMIUM THEME (CSS + NAVBAR)
# ---------------------------------------------------------
st.markdown(
    """
<style>
.block-container { padding-top: 0.9rem; padding-bottom: 2.2rem; }
html, body, [class*="css"] { font-family: Inter, system-ui, -apple-system, Segoe UI, Roboto, Arial; }

@keyframes fadeUp { from { opacity: 0; transform: translateY(10px);} to { opacity: 1; transform: translateY(0);} }
.fadeUp { animation: fadeUp 0.6s ease-out; }

.topnav {
  position: sticky; top: 0; z-index: 999;
  display:flex; justify-content:space-between; align-items:center;
  padding: 14px 16px;
  border-radius: 18px;
  border: 1px solid rgba(255,255,255,0.12);
  background: rgba(10, 14, 26, 0.75);
  backdrop-filter: blur(10px);
  box-shadow: 0 10px 28px rgba(0,0,0,0.32);
}
.topnav .left { display:flex; gap:12px; align-items:center; }
.topnav .logo {
  width: 42px; height:42px;
  display:flex; align-items:center; justify-content:center;
  border-radius: 14px;
  background: linear-gradient(135deg, rgba(124,58,237,0.95), rgba(59,130,246,0.95));
  border: 1px solid rgba(255,255,255,0.16);
}
.topnav .t { font-weight: 900; font-size: 1.05rem; line-height: 1.1; }
.topnav .s { opacity: 0.78; font-size: 0.92rem; margin-top: 2px; }
.topnav .tag {
  padding: 6px 10px;
  border-radius: 999px;
  border: 1px solid rgba(255,255,255,0.14);
  background: rgba(255,255,255,0.06);
  font-size: 0.88rem;
}

@keyframes gradientMove {
  0% { background-position: 0% 50%; }
  50% { background-position: 100% 50%; }
  100% { background-position: 0% 50%; }
}
.hero {
  border-radius: 22px;
  padding: 18px 18px 14px 18px;
  border: 1px solid rgba(255,255,255,0.14);
  background: linear-gradient(120deg,
      rgba(124, 58, 237, 0.35),
      rgba(59, 130, 246, 0.28),
      rgba(16, 185, 129, 0.22),
      rgba(244, 63, 94, 0.20)
  );
  background-size: 220% 220%;
  animation: gradientMove 8s ease infinite;
  box-shadow: 0 10px 30px rgba(0,0,0,0.35);
}

.section-title { font-size: 1.1rem; font-weight: 900; letter-spacing: 0.2px; margin: 4px 0 10px 0; }
.small-muted { opacity: 0.82; font-size: 0.95rem; }

.hr {
  height: 1px; border:0;
  background: linear-gradient(90deg, transparent, rgba(124,58,237,0.8), rgba(59,130,246,0.7), transparent);
  margin: 10px 0 16px 0;
}

.card {
  background: rgba(255,255,255,0.05);
  border: 1px solid rgba(255,255,255,0.12);
  border-radius: 18px;
  padding: 16px;
  box-shadow: 0 8px 20px rgba(0,0,0,0.25);
}
.pill {
  display:inline-block; padding: 6px 10px; border-radius: 999px;
  font-size: 0.85rem;
  border: 1px solid rgba(255,255,255,0.15);
  background: rgba(255,255,255,0.06);
}

[data-testid="stMetric"] {
  background: rgba(255,255,255,0.05);
  border: 1px solid rgba(255,255,255,0.12);
  padding: 14px 14px 10px 14px;
  border-radius: 16px;
  box-shadow: 0 10px 18px rgba(0,0,0,0.25);
}

div.stButton > button {
  border-radius: 14px !important;
  padding: 0.62rem 1.05rem !important;
  border: 1px solid rgba(255,255,255,0.15) !important;
  background: linear-gradient(135deg, rgba(124,58,237,1), rgba(59,130,246,1)) !important;
  color: white !important;
  box-shadow: 0 12px 22px rgba(0,0,0,0.28);
  transition: all 0.2s ease;
}
div.stButton > button:hover { transform: translateY(-1px); filter: brightness(1.05); }
div.stButton > button:active { transform: translateY(0px); }
button[kind="secondary"] { background: rgba(255,255,255,0.06) !important; }

section[data-testid="stSidebar"] {
  border-right: 1px solid rgba(255,255,255,0.08);
  background: linear-gradient(180deg, rgba(10, 15, 28, 0.98), rgba(7, 10, 18, 0.98));
}

div[data-baseweb="input"], div[data-baseweb="select"] { border-radius: 14px; }
textarea { border-radius: 14px !important; }

[data-testid="stDataFrame"] {
  border-radius: 16px; overflow:hidden;
  border: 1px solid rgba(255,255,255,0.10);
}

.login-wrap { max-width: 680px; margin: 0 auto; }
</style>
""",
    unsafe_allow_html=True,
)


def top_navbar(title: str, subtitle: str, right_tag: str):
    st.markdown(
        f"""
    <div class="topnav fadeUp">
      <div class="left">
        <div class="logo">🧠</div>
        <div class="txt">
          <div class="t">{title}</div>
          <div class="s">{subtitle}</div>
        </div>
      </div>
      <div class="right">
        <span class="tag">{right_tag}</span>
      </div>
    </div>
    <div style="height:14px;"></div>
    """,
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------
# 3) DATABASE (Proper saving + migrations)
# ---------------------------------------------------------
def get_conn():
    return sqlite3.connect(DB_PATH, check_same_thread=False)


def table_columns(cur, table: str):
    cur.execute(f"PRAGMA table_info({table})")
    return [r[1] for r in cur.fetchall()]


def init_db_and_migrate():
    conn = get_conn()
    cur = conn.cursor()

    # users
    cur.execute(
        """
    CREATE TABLE IF NOT EXISTS users (
        username TEXT PRIMARY KEY,
        full_name TEXT NOT NULL,
        password_hash TEXT NOT NULL,
        role TEXT NOT NULL DEFAULT 'user',
        created_at TEXT DEFAULT (datetime('now'))
    )
    """
    )

    # assessments (store everything needed to replay visuals)
    cur.execute(
        """
    CREATE TABLE IF NOT EXISTS assessments (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        created_at TEXT DEFAULT (datetime('now')),
        username TEXT NOT NULL,
        inputs_json TEXT NOT NULL,
        p_diabetes REAL NOT NULL,
        p_heart REAL NOT NULL,
        p_hyper REAL NOT NULL,
        risk_score REAL NOT NULL,
        risk_band TEXT NOT NULL,
        evolution_json TEXT NOT NULL,
        recs_json TEXT NOT NULL
    )
    """
    )

    # migrations
    cols_users = table_columns(cur, "users")
    if "role" not in cols_users:
        cur.execute("ALTER TABLE users ADD COLUMN role TEXT")
        cur.execute("UPDATE users SET role='user' WHERE role IS NULL")
        conn.commit()

    cols_users = table_columns(cur, "users")
    if "full_name" not in cols_users:
        cur.execute("ALTER TABLE users ADD COLUMN full_name TEXT")
        cur.execute("UPDATE users SET full_name=username WHERE full_name IS NULL")
        conn.commit()

    cols_assess = table_columns(cur, "assessments")
    if "evolution_json" not in cols_assess:
        cur.execute("ALTER TABLE assessments ADD COLUMN evolution_json TEXT")
        cur.execute("UPDATE assessments SET evolution_json='[]' WHERE evolution_json IS NULL")
        conn.commit()

    cols_assess = table_columns(cur, "assessments")
    if "recs_json" not in cols_assess:
        cur.execute("ALTER TABLE assessments ADD COLUMN recs_json TEXT")
        cur.execute("UPDATE assessments SET recs_json='[]' WHERE recs_json IS NULL")
        conn.commit()

    conn.commit()
    conn.close()


def hash_password(pw: str) -> str:
    return hashlib.sha256(pw.encode("utf-8")).hexdigest()


def ensure_default_admin():
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("SELECT username FROM users WHERE username=?", ("admin",))
    row = cur.fetchone()
    if row:
        cur.execute(
            "UPDATE users SET full_name=?, password_hash=?, role=? WHERE username=?",
            ("Administrator", hash_password("admin123"), "admin", "admin"),
        )
    else:
        cur.execute(
            "INSERT INTO users (username, full_name, password_hash, role) VALUES (?, ?, ?, ?)",
            ("admin", "Administrator", hash_password("admin123"), "admin"),
        )
    conn.commit()
    conn.close()


def create_user(username: str, full_name: str, password: str) -> bool:
    username = username.strip()
    full_name = full_name.strip()
    if len(username) < 3 or len(full_name) < 2 or len(password) < 6:
        return False
    if username.lower() == "admin":
        return False

    conn = get_conn()
    cur = conn.cursor()
    cur.execute("SELECT username FROM users WHERE username=?", (username,))
    if cur.fetchone():
        conn.close()
        return False

    cur.execute(
        "INSERT INTO users (username, full_name, password_hash, role) VALUES (?, ?, ?, ?)",
        (username, full_name, hash_password(password), "user"),
    )
    conn.commit()
    conn.close()
    return True


def verify_user(username: str, password: str) -> Optional[Dict[str, str]]:
    username = username.strip()
    conn = get_conn()
    cur = conn.cursor()
    cur.execute(
        "SELECT username, full_name, password_hash, role FROM users WHERE username=?",
        (username,),
    )
    row = cur.fetchone()
    conn.close()
    if not row:
        return None
    if row[2] != hash_password(password):
        return None
    return {"username": row[0], "full_name": row[1], "role": row[3]}


def insert_assessment(username: str, inputs: dict,
                      p_diabetes: float, p_heart: float, p_hyper: float,
                      risk_score: float, band: str,
                      evolution: List[dict], recommendations: List[str]):
    conn = get_conn()
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO assessments
        (username, inputs_json, p_diabetes, p_heart, p_hyper, risk_score, risk_band, evolution_json, recs_json)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """,
        (
            username,
            json.dumps(inputs, ensure_ascii=False),
            float(p_diabetes),
            float(p_heart),
            float(p_hyper),
            float(risk_score),
            str(band),
            json.dumps(evolution, ensure_ascii=False),
            json.dumps(recommendations, ensure_ascii=False),
        ),
    )
    conn.commit()
    conn.close()


def fetch_user_history(username: str, limit=50) -> List[dict]:
    conn = get_conn()
    cur = conn.cursor()
    cur.execute(
        """
        SELECT id, created_at, inputs_json, p_diabetes, p_heart, p_hyper, risk_score, risk_band, evolution_json, recs_json
        FROM assessments
        WHERE username=?
        ORDER BY id DESC
        LIMIT ?
    """,
        (username, limit),
    )
    rows = cur.fetchall()
    conn.close()

    out = []
    for r in rows:
        out.append(
            {
                "id": r[0],
                "created_at": r[1],
                "inputs": json.loads(r[2]),
                "p_diabetes": float(r[3]),
                "p_heart": float(r[4]),
                "p_hyper": float(r[5]),
                "risk_score": float(r[6]),
                "risk_band": r[7],
                "evolution": json.loads(r[8]) if r[8] else [],
                "recs": json.loads(r[9]) if r[9] else [],
            }
        )
    return out


# ---------------------------------------------------------
# 4) ML HELPERS
# ---------------------------------------------------------
def clamp(x, lo=0.0, hi=1.0):
    return max(lo, min(hi, x))


def risk_band(score_0_100: float) -> str:
    if score_0_100 < 34:
        return "Low"
    if score_0_100 < 67:
        return "Medium"
    return "High"


def unified_score(p_diabetes: float, p_heart: float, p_hyper: float) -> float:
    # Weighted multi-risk score
    score = 100.0 * (0.35 * p_diabetes + 0.40 * p_heart + 0.25 * p_hyper)
    return float(max(0.0, min(100.0, score)))


def progression_step(p: float, bmi: float, glucose: float, ap_hi: float, ap_lo: float) -> float:
    bmi_factor = 1.0 + max(0.0, (bmi - 25.0) / 50.0)
    glu_factor = 1.0 + max(0.0, (glucose - 110.0) / 200.0)
    bp_factor = 1.0 + max(0.0, ((ap_hi - 120.0) / 200.0) + ((ap_lo - 80.0) / 150.0))
    base = 0.06 * p * (1.0 - p)
    growth = base * (0.4 * bmi_factor + 0.35 * glu_factor + 0.25 * bp_factor)
    return clamp(p + growth, 0.0, 1.0)


def simulate_evolution(score_0_100: float, bmi: float, glucose: float, ap_hi: float, ap_lo: float, years: int = 5):
    p = clamp(score_0_100 / 100.0)
    out = []
    for yr in range(1, years + 1):
        p = progression_step(p, bmi, glucose, ap_hi, ap_lo)
        out.append({"year": yr, "score": float(100.0 * p)})
    return out


def load_meta(path: str):
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


@st.cache_resource
def load_models():
    required = [DIABETES_MODEL_PATH, HEART_MODEL_PATH, HYPER_MODEL_PATH]
    missing = [p for p in required if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(
            "Missing model files:\n"
            + "\n".join(missing)
            + f"\n\nPut your .pkl files in:\n  {os.path.join(BASE_DIR, 'models')}\nOR in repo root:\n  {BASE_DIR}"
        )
    return joblib.load(DIABETES_MODEL_PATH), joblib.load(HEART_MODEL_PATH), joblib.load(HYPER_MODEL_PATH)


def predict_proba(model, features: dict) -> float:
    X = pd.DataFrame([features])
    return float(model.predict_proba(X)[:, 1][0])


def build_feature_dict_exact(expected_cols, mapping, default_value=0):
    if not expected_cols:
        return mapping
    return {c: mapping.get(c, default_value) for c in expected_cols}


def build_features_for_models(user: dict, diabetes_cols: list, heart_cols: list, hyper_cols: list):
    # Hypertension model expects cardio-like columns
    hyper_map = {
        "age_in_years": user["age"],
        "gender": user["gender"],
        "bmi": user["bmi"],
        "ap_hi": user["systolic"],
        "ap_lo": user["diastolic"],
        "cholesterol": user["cholesterol_cat"],
        "gluc": user["glucose_cat"],
        "smoke": user["smoke"],
        "alco": user["alco"],
        "active": user["active"],
    }
    hyper_features = build_feature_dict_exact(hyper_cols, hyper_map)

    # Diabetes model supports old + new naming
    diabetes_map = {
        "preg": user["preg"],
        "plas": user["glucose"],
        "pres": user["diastolic"],
        "skin": user["skin"],
        "insu": user["insulin"],
        "mass": user["bmi"],
        "pedi": user["dpf"],
        "age": user["age"],
        "Pregnancies": user["preg"],
        "Glucose": user["glucose"],
        "BloodPressure": user["diastolic"],
        "SkinThickness": user["skin"],
        "Insulin": user["insulin"],
        "BMI": user["bmi"],
        "DiabetesPedigreeFunction": user["dpf"],
        "Age": user["age"],
    }
    diabetes_features = build_feature_dict_exact(diabetes_cols, diabetes_map)

    # Heart disease model expects UCI-like columns
    heart_map = {
        "age": user["age"],
        "sex": user["sex_heart"],
        "trestbps": user["systolic"],
        "chol": user["cholesterol_mgdl"],
        "thalach": user["thalach"],
        "oldpeak": user["oldpeak"],
        "cp": user["cp"],
        "fbs": user["fbs"],
        "restecg": user["restecg"],
        "exang": user["exang"],
        "slope": user["slope"],
        "ca": user["ca"],
        "thal": user["thal"],
    }
    heart_features = build_feature_dict_exact(heart_cols, heart_map)

    return diabetes_features, heart_features, hyper_features


def compute_all(user: dict,
                diabetes_model, heart_model, hyper_model,
                diabetes_cols, heart_cols, hyper_cols):
    diabetes_features, heart_features, hyper_features = build_features_for_models(
        user, diabetes_cols, heart_cols, hyper_cols
    )
    p_diabetes = predict_proba(diabetes_model, diabetes_features)
    p_heart = predict_proba(heart_model, heart_features)
    p_hyper = predict_proba(hyper_model, hyper_features)

    score = unified_score(p_diabetes, p_heart, p_hyper)
    band = risk_band(score)

    evolution = simulate_evolution(score, user["bmi"], user["glucose"], user["systolic"], user["diastolic"], years=5)

    return p_diabetes, p_heart, p_hyper, score, band, evolution


def generate_recommendations(user: dict, p_diabetes: float, p_heart: float, p_hyper: float):
    recs = ["This is an educational estimate. For medical decisions, consult a clinician."]

    if user["systolic"] >= 140 or user["diastolic"] >= 90 or p_hyper >= 0.60:
        recs.append("Blood pressure appears elevated. Reduce sodium, improve sleep, add aerobic activity, and monitor regularly.")
    if user["glucose"] >= 126 or p_diabetes >= 0.60:
        recs.append("Glucose risk appears elevated. Reduce sugary drinks and refined carbs, increase fiber, and keep consistent activity.")
    if user["bmi"] >= 25:
        recs.append("Body mass index is above 25. Even small sustained weight reduction can improve risk markers.")
    if user["cholesterol_mgdl"] >= 240 or p_heart >= 0.60:
        recs.append("Heart risk appears elevated. Reduce saturated fats, improve activity, and consider a lipid profile check.")
    if user.get("smoke", 0) == 1:
        recs.append("Smoking greatly increases cardiovascular risk. Quitting provides a high-impact benefit.")
    if user.get("active", 1) == 0:
        recs.append("Physical activity is low. Start with 20–30 minutes walking daily and gradually increase intensity.")

    return recs


# ---------------------------------------------------------
# 5) VISUALS (User-friendly charts)
# ---------------------------------------------------------
def donut_chart(values: List[float], labels: List[str], title: str):
    fig, ax = plt.subplots()
    ax.pie(values, labels=labels, autopct="%1.0f%%", startangle=90, wedgeprops={"width": 0.45})
    ax.set_title(title)
    ax.axis("equal")
    return fig


def band_color(band: str) -> str:
    if band == "Low":
        return "✅ Low"
    if band == "Medium":
        return "⚠️ Medium"
    return "🛑 High"


def score_gauge(score: float, band: str):
    # simple gauge using progress + text
    st.metric("Overall Risk Score", f"{score:.1f}/100", band_color(band))
    st.progress(int(score))
    st.caption("Higher score = higher overall multi-risk estimate.")


def risk_breakdown_cards(p_diabetes: float, p_heart: float, p_hyper: float):
    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric("Diabetes Risk", f"{p_diabetes*100:.1f}%")
    with c2:
        st.metric("Heart Disease Risk", f"{p_heart*100:.1f}%")
    with c3:
        st.metric("Hypertension Risk", f"{p_hyper*100:.1f}%")


def show_future_projection(evolution: List[dict]):
    df = pd.DataFrame(evolution)
    st.line_chart(df.set_index("year")["score"])
    st.caption("Projection is an educational simulation based on your current profile (not a diagnosis).")


def generate_pdf_report(user, p_diabetes, p_heart, p_hyper, score, band, evolution, recommendations):
    buffer = BytesIO()
    c = canvas.Canvas(buffer, pagesize=A4)
    width, height = A4

    y = height - 50
    c.setFont("Helvetica-Bold", 16)
    c.drawString(50, y, "Health Risk Intelligence Report")
    y -= 22

    c.setFont("Helvetica", 10)
    c.drawString(50, y, "Educational estimate only — not a medical diagnosis.")
    y -= 18

    c.setFont("Helvetica-Bold", 12)
    c.drawString(50, y, "Summary")
    y -= 16
    c.setFont("Helvetica", 10)
    c.drawString(60, y, f"Overall Risk Score: {score:.1f}/100 ({band})")
    y -= 14
    c.drawString(60, y, f"Diabetes Risk: {p_diabetes*100:.1f}%")
    y -= 14
    c.drawString(60, y, f"Heart Disease Risk: {p_heart*100:.1f}%")
    y -= 14
    c.drawString(60, y, f"Hypertension Risk: {p_hyper*100:.1f}%")
    y -= 18

    c.setFont("Helvetica-Bold", 12)
    c.drawString(50, y, "Inputs")
    y -= 16
    c.setFont("Helvetica", 10)

    show_keys = ["age", "bmi", "glucose", "systolic", "diastolic", "cholesterol_mgdl", "smoke", "alco", "active"]
    for k in show_keys:
        label = k.replace("_", " ").title()
        c.drawString(60, y, f"{label}: {user.get(k)}")
        y -= 14
        if y < 120:
            c.showPage()
            y = height - 50

    y -= 6
    c.setFont("Helvetica-Bold", 12)
    c.drawString(50, y, "Future Projection (5 years)")
    y -= 18
    c.setFont("Helvetica", 10)
    for row in evolution:
        c.drawString(60, y, f"Year {row['year']}: {row['score']:.1f}/100")
        y -= 14
        if y < 120:
            c.showPage()
            y = height - 50

    y -= 6
    c.setFont("Helvetica-Bold", 12)
    c.drawString(50, y, "Recommendations")
    y -= 18
    c.setFont("Helvetica", 10)
    for rec in recommendations:
        c.drawString(60, y, f"- {rec}")
        y -= 14
        if y < 120:
            c.showPage()
            y = height - 50

    c.showPage()
    c.save()
    buffer.seek(0)
    return buffer


# ---------------------------------------------------------
# 6) 3-STEP WIZARD (Fixed: stores final data, so results always generate)
# ---------------------------------------------------------
def init_wizard_state():
    if "form_step" not in st.session_state:
        st.session_state.form_step = 1
    if "form_data" not in st.session_state:
        st.session_state.form_data = {}
    if "wizard_done" not in st.session_state:
        st.session_state.wizard_done = False
    if "final_user" not in st.session_state:
        st.session_state.final_user = None


def reset_wizard():
    st.session_state.form_step = 1
    st.session_state.form_data = {}
    st.session_state.wizard_done = False
    st.session_state.final_user = None


def input_form_wizard() -> Optional[dict]:
    init_wizard_state()

    step = st.session_state.form_step
    d = st.session_state.form_data

    st.markdown("<div class='section-title'>Health Assessment</div>", unsafe_allow_html=True)
    st.progress(step / 3)
    st.markdown(f"<span class='pill'>Step {step} of 3</span>", unsafe_allow_html=True)
    st.write("")

    # Step 1
    if step == 1:
        st.markdown("### Step 1: Basic details")
        c1, c2, c3 = st.columns(3)
        with c1:
            d["age"] = int(st.number_input("Age (years)", 10, 100, int(d.get("age", 25))))
        with c2:
            d["gender"] = int(st.selectbox(
                "Gender (for blood pressure model)",
                [1, 2],
                format_func=lambda x: "Female" if x == 1 else "Male",
                index=0 if int(d.get("gender", 1)) == 1 else 1
            ))
        with c3:
            d["sex_heart"] = int(st.selectbox(
                "Sex (for heart model)",
                [0, 1],
                format_func=lambda x: "Female" if x == 0 else "Male",
                index=0 if int(d.get("sex_heart", 1)) == 0 else 1
            ))

        c4, c5, c6 = st.columns(3)
        with c4:
            d["bmi"] = float(st.number_input("Body Mass Index (BMI)", 10.0, 60.0, float(d.get("bmi", 26.0))))
        with c5:
            d["systolic"] = float(st.number_input("Systolic Blood Pressure (mmHg)", 70.0, 250.0, float(d.get("systolic", 130.0))))
        with c6:
            d["diastolic"] = float(st.number_input("Diastolic Blood Pressure (mmHg)", 40.0, 150.0, float(d.get("diastolic", 85.0))))

        st.write("")
        _, nxt = st.columns([1, 1])
        with nxt:
            if st.button("Next ➜", type="primary"):
                st.session_state.form_step = 2
                st.rerun()
        return None

    # Step 2
    if step == 2:
        st.markdown("### Step 2: Lifestyle and lab values")
        c1, c2, c3 = st.columns(3)
        with c1:
            d["glucose"] = float(st.number_input("Glucose (mg/dL)", 50.0, 400.0, float(d.get("glucose", 120.0))))
        with c2:
            d["cholesterol_mgdl"] = float(st.number_input("Cholesterol (mg/dL)", 100.0, 500.0, float(d.get("cholesterol_mgdl", 210.0))))
        with c3:
            d["active"] = int(st.selectbox("Are you physically active?", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes",
                                           index=1 if int(d.get("active", 1)) == 1 else 0))

        c4, c5, c6 = st.columns(3)
        with c4:
            d["smoke"] = int(st.selectbox("Do you smoke?", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes",
                                          index=0 if int(d.get("smoke", 0)) == 0 else 1))
        with c5:
            d["alco"] = int(st.selectbox("Do you consume alcohol?", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes",
                                         index=0 if int(d.get("alco", 0)) == 0 else 1))
        with c6:
            d["cholesterol_cat"] = int(st.selectbox("Cholesterol category", [1, 2, 3],
                                                    format_func=lambda x: {1: "Normal", 2: "Above normal", 3: "High"}[x],
                                                    index=int(d.get("cholesterol_cat", 1)) - 1))

        d["glucose_cat"] = int(st.selectbox("Glucose category", [1, 2, 3],
                                            format_func=lambda x: {1: "Normal", 2: "Above normal", 3: "High"}[x],
                                            index=int(d.get("glucose_cat", 1)) - 1))

        st.write("")
        b1, _, b2 = st.columns([1, 1, 1])
        with b1:
            if st.button("⬅ Back"):
                st.session_state.form_step = 1
                st.rerun()
        with b2:
            if st.button("Next ➜", type="primary"):
                st.session_state.form_step = 3
                st.rerun()
        return None

    # Step 3 (Advanced optional)
    st.markdown("### Step 3: Optional advanced details")
    st.caption("If you do not know these values, keep defaults. You will still get good results.")

    with st.expander("Open advanced inputs (optional)", expanded=False):
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            d["preg"] = int(st.number_input("Number of pregnancies (only if applicable)", 0, 20, int(d.get("preg", 0))))
        with c2:
            d["insulin"] = float(st.number_input("Insulin level (if known)", 0.0, 900.0, float(d.get("insulin", 80.0))))
        with c3:
            d["skin"] = float(st.number_input("Skin thickness (if known)", 0.0, 100.0, float(d.get("skin", 20.0))))
        with c4:
            d["dpf"] = float(st.number_input("Family history score (DPF)", 0.0, 3.0, float(d.get("dpf", 0.5))))

        st.markdown("#### Heart details (optional)")
        h1, h2 = st.columns(2)
        with h1:
            d["thalach"] = float(st.number_input("Maximum heart rate achieved (if known)", 60.0, 220.0, float(d.get("thalach", 150.0))))
        with h2:
            d["oldpeak"] = float(st.number_input("ST depression during exercise (Oldpeak)", 0.0, 6.0, float(d.get("oldpeak", 1.0))))

        chest = st.selectbox(
            "Chest discomfort type",
            ["I don't know", "Typical angina", "Atypical angina", "Non-anginal pain", "Asymptomatic"],
            index=0
        )
        cp_map = {"I don't know": 0, "Typical angina": 0, "Atypical angina": 1, "Non-anginal pain": 2, "Asymptomatic": 3}
        d["cp"] = int(cp_map[chest])

        exang_label = st.selectbox("Chest pain during exercise?", ["I don't know", "No", "Yes"], index=0)
        d["exang"] = int({"I don't know": 0, "No": 0, "Yes": 1}[exang_label])

        fbs_label = st.selectbox("Fasting sugar above 120 mg/dL?", ["I don't know", "No", "Yes"], index=0)
        d["fbs"] = int({"I don't know": 0, "No": 0, "Yes": 1}[fbs_label])

        restecg_label = st.selectbox("Resting ECG result", ["I don't know", "Normal", "Abnormality", "Hypertrophy"], index=0)
        d["restecg"] = int({"I don't know": 0, "Normal": 0, "Abnormality": 1, "Hypertrophy": 2}[restecg_label])

        slope_label = st.selectbox("Exercise ECG slope", ["I don't know", "Downsloping", "Flat", "Upsloping"], index=0)
        d["slope"] = int({"I don't know": 1, "Downsloping": 0, "Flat": 1, "Upsloping": 2}[slope_label])

        vessels = st.selectbox("Number of major vessels", ["I don't know", "0", "1", "2", "3"], index=0)
        d["ca"] = 0 if vessels == "I don't know" else int(vessels)

        thal_label = st.selectbox("Thalassemia", ["I don't know", "Normal", "Fixed defect", "Reversible defect"], index=0)
        d["thal"] = int({"I don't know": 2, "Normal": 1, "Fixed defect": 2, "Reversible defect": 3}[thal_label])

    # defaults
    d.setdefault("preg", 0)
    d.setdefault("insulin", 80.0)
    d.setdefault("skin", 20.0)
    d.setdefault("dpf", 0.5)
    d.setdefault("thalach", 150.0)
    d.setdefault("oldpeak", 1.0)
    d.setdefault("cp", 0)
    d.setdefault("exang", 0)
    d.setdefault("fbs", 0)
    d.setdefault("restecg", 0)
    d.setdefault("slope", 1)
    d.setdefault("ca", 0)
    d.setdefault("thal", 2)

    st.write("")
    b1, b2, b3 = st.columns([1, 1, 1])
    with b1:
        if st.button("⬅ Back"):
            st.session_state.form_step = 2
            st.rerun()
    with b3:
        if st.button("Finish ✅", type="primary"):
            st.session_state.final_user = dict(d)
            st.session_state.wizard_done = True
            return st.session_state.final_user

    return None


# ---------------------------------------------------------
# 7) ADMIN EXPLAINABILITY (NO USER DATA)
# ---------------------------------------------------------
def get_diabetes_feature_names(diabetes_model):
    if hasattr(diabetes_model, "feature_names_in_") and len(diabetes_model.feature_names_in_) > 0:
        return list(diabetes_model.feature_names_in_)
    return []


def get_linear_feature_importance(model_pipeline, feature_names):
    clf = getattr(model_pipeline, "named_steps", {}).get("clf", None)
    if clf is None or not hasattr(clf, "coef_"):
        return []
    coefs = clf.coef_[0]
    pairs = list(zip(feature_names, np.abs(coefs)))
    return sorted(pairs, key=lambda x: x[1], reverse=True)


def render_diabetes_shap_demo(diabetes_model):
    feat_names = get_diabetes_feature_names(diabetes_model)
    if not feat_names:
        return None
    dummy = {c: 0 for c in feat_names}
    X = pd.DataFrame([dummy])

    if not hasattr(diabetes_model, "named_steps") or "clf" not in diabetes_model.named_steps:
        return None

    X_trans = diabetes_model[:-1].transform(X)
    clf = diabetes_model.named_steps["clf"]
    explainer = shap.LinearExplainer(clf, X_trans)
    shap_values = explainer(X_trans)

    fig = plt.figure()
    shap.plots.waterfall(shap_values[0], show=False)
    return fig


# ---------------------------------------------------------
# 8) AUTH + DASHBOARDS
# ---------------------------------------------------------
def logout():
    st.session_state.auth = {"logged_in": False, "username": None, "full_name": None, "role": None}
    reset_wizard()
    st.rerun()


def auth_screen():
    top_navbar("Health Risk Intelligence", "Secure login • Local on your laptop", "Login")

    st.markdown('<div class="login-wrap fadeUp">', unsafe_allow_html=True)
    st.markdown(
        """
    <div class="hero">
      <span class="pill">Local application</span>
      <h2 style="margin:8px 0 2px 0;">Sign in to continue</h2>
      <div class="small-muted">User dashboard is private. Admin dashboard shows only model health & explainability demo.</div>
    </div>
    <hr class="hr">
    """,
        unsafe_allow_html=True,
    )

    tab_login, tab_signup = st.tabs(["Login", "Create account"])

    with tab_login:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        username = st.text_input("Username", placeholder="Enter your username", key="login_user")
        password = st.text_input("Password", type="password", placeholder="Enter your password", key="login_pass")

        c1, c2 = st.columns([1, 1])
        with c1:
            if st.button("Login", type="primary"):
                result = verify_user(username, password)
                if not result:
                    st.error("Invalid username or password.")
                else:
                    st.session_state.auth = {
                        "logged_in": True,
                        "username": result["username"],
                        "full_name": result["full_name"],
                        "role": result["role"],
                    }
                    reset_wizard()
                    st.success("Login successful.")
                    st.rerun()
        with c2:
            st.button("Logout", on_click=logout)

        st.info("Default admin account: admin / admin123")
        st.markdown("</div>", unsafe_allow_html=True)

    with tab_signup:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        full_name = st.text_input("Full name", placeholder="Example: Vedant Yerne", key="su_name")
        new_user = st.text_input("Choose a username", placeholder="At least 3 characters", key="su_user")
        new_pw = st.text_input("Create a password", type="password", placeholder="At least 6 characters", key="su_pw")
        new_pw2 = st.text_input("Confirm password", type="password", key="su_pw2")

        if st.button("Create account", type="primary"):
            if new_pw != new_pw2:
                st.error("Passwords do not match.")
            else:
                ok = create_user(new_user, full_name, new_pw)
                if not ok:
                    st.error("Account creation failed. Username may exist, name too short, or password too short.")
                else:
                    st.success("Account created successfully. Please login from the Login tab.")
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)


def user_dashboard(username: str):
    display_name = st.session_state.auth.get("full_name") or username
    top_navbar("Health Risk Intelligence", f"Welcome, {display_name}", "User")

    st.markdown(
        f"""
    <div class="hero fadeUp">
      <span class="pill">User dashboard</span>
      <h2 style="margin:8px 0 2px 0;">Hello, {display_name} 👋</h2>
      <div class="small-muted">Your results and history are private to your account.</div>
    </div>
    <hr class="hr">
    """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.markdown("### Navigation")
        page = st.radio(
            "Choose a section",
            ["🩺 Risk Assessment", "📡 Live Monitoring", "🧪 What-if Simulator", "🕒 My History"],
            index=0,
        )
        st.markdown("---")
        st.write(f"Signed in as **{display_name}**")
        st.caption(f"Username: {username}")
        st.button("Logout", on_click=logout)

    # -------------------- Risk Assessment --------------------
    if page == "🩺 Risk Assessment":
        st.markdown("<div class='section-title'>Risk Assessment</div>", unsafe_allow_html=True)
        st.info("Tip: Basic inputs are enough. Advanced inputs are optional.")

        # Wizard stage OR use saved final
        if st.session_state.get("wizard_done") and st.session_state.get("final_user") is not None:
            user = st.session_state.final_user
            st.success("Form completed. You can now generate results.")
        else:
            user = input_form_wizard()
            if user is None:
                st.stop()

        st.markdown("<div class='section-title'>Review your details</div>", unsafe_allow_html=True)
        st.json(
            {
                "Age": user["age"],
                "BMI": user["bmi"],
                "Glucose (mg/dL)": user["glucose"],
                "Blood Pressure": f'{user["systolic"]}/{user["diastolic"]}',
                "Cholesterol (mg/dL)": user["cholesterol_mgdl"],
                "Smoker": "Yes" if user["smoke"] == 1 else "No",
                "Alcohol": "Yes" if user["alco"] == 1 else "No",
                "Physically active": "Yes" if user["active"] == 1 else "No",
            }
        )

        colA, colB = st.columns([1, 1])
        with colA:
            if st.button("Start new assessment"):
                reset_wizard()
                st.rerun()

        with colB:
            if st.button("Generate results", type="primary"):
                try:
                    p_diabetes, p_heart, p_hyper, score, band, evolution = compute_all(
                        user, diabetes_model, heart_model, hyper_model,
                        diabetes_cols, heart_cols, hyper_cols
                    )
                except Exception as e:
                    st.error(f"Prediction failed: {e}")
                    st.stop()

                recs = generate_recommendations(user, p_diabetes, p_heart, p_hyper)

                # Save properly (inputs + evolution + recs + scores)
                insert_assessment(username, user, p_diabetes, p_heart, p_hyper, score, band, evolution, recs)

                # Store latest result in session for Live Monitoring
                st.session_state.latest_result = {
                    "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "inputs": user,
                    "p_diabetes": p_diabetes,
                    "p_heart": p_heart,
                    "p_hyper": p_hyper,
                    "risk_score": score,
                    "risk_band": band,
                    "evolution": evolution,
                    "recs": recs,
                }

                st.success("Results generated and saved to your history ✅")

                st.markdown("<div class='section-title'>Results (Visual)</div>", unsafe_allow_html=True)
                score_gauge(score, band)
                risk_breakdown_cards(p_diabetes, p_heart, p_hyper)

                st.markdown("<div class='section-title'>Risk Breakdown</div>", unsafe_allow_html=True)
                fig = donut_chart(
                    [p_diabetes, p_heart, p_hyper],
                    ["Diabetes", "Heart disease", "Hypertension"],
                    "Estimated risk contribution"
                )
                st.pyplot(fig, clear_figure=True)

                st.markdown("<div class='section-title'>Future Risk Projection (5-year)</div>", unsafe_allow_html=True)
                show_future_projection(evolution)

                st.markdown("<div class='section-title'>Recommendations</div>", unsafe_allow_html=True)
                for r in recs:
                    st.write("• " + r)

                pdf_buffer = generate_pdf_report(user, p_diabetes, p_heart, p_hyper, score, band, evolution, recs)
                st.download_button(
                    "Download PDF report",
                    data=pdf_buffer,
                    file_name="health_risk_report.pdf",
                    mime="application/pdf",
                )

    # -------------------- Live Monitoring --------------------
    elif page == "📡 Live Monitoring":
        st.markdown("<div class='section-title'>Live Monitoring</div>", unsafe_allow_html=True)
        st.caption("This view shows your latest saved assessment and refreshes over time (local demo).")

        # Try auto-refresh if available
        auto_ok = False
        try:
            from streamlit_autorefresh import st_autorefresh  # pip install streamlit-autorefresh
            auto_ok = True
        except Exception:
            auto_ok = False

        with st.sidebar:
            st.markdown("### Live options")
            live_on = st.toggle("Enable auto-refresh", value=False)
            interval_sec = st.slider("Refresh interval (seconds)", 3, 15, 5)

        if live_on and auto_ok:
            st_autorefresh(interval=interval_sec * 1000, key="live_refresh")

        # Pull latest from DB (proper for real monitoring)
        history = fetch_user_history(username, limit=1)
        if not history:
            st.info("No saved results yet. Generate a risk assessment first.")
            return

        latest = history[0]
        st.markdown(f"**Last updated:** {latest['created_at']}")
        score_gauge(latest["risk_score"], latest["risk_band"])
        risk_breakdown_cards(latest["p_diabetes"], latest["p_heart"], latest["p_hyper"])

        st.markdown("<div class='section-title'>Future Projection</div>", unsafe_allow_html=True)
        show_future_projection(latest["evolution"])

        st.markdown("<div class='section-title'>Quick Trend (last 10 runs)</div>", unsafe_allow_html=True)
        hist10 = fetch_user_history(username, limit=10)
        trend_df = pd.DataFrame([{"time": r["created_at"], "score": r["risk_score"]} for r in hist10])[::-1]
        if len(trend_df) >= 2:
            st.line_chart(trend_df.set_index("time")["score"])
        else:
            st.info("You need at least 2 saved runs to see a trend line.")

        if not auto_ok:
            st.warning("Auto-refresh not installed. If you want live refresh, run:  pip install streamlit-autorefresh")
            if st.button("Manual refresh"):
                st.rerun()

    # -------------------- What-if Simulator --------------------
    elif page == "🧪 What-if Simulator":
        st.markdown("<div class='section-title'>What-if Simulator</div>", unsafe_allow_html=True)
        st.caption("Compare current profile vs an improved scenario with interactive controls.")

        # Use last saved as baseline if exists; else use wizard
        history = fetch_user_history(username, limit=1)
        if history:
            base_user = history[0]["inputs"]
            st.info("Using your last saved assessment as the baseline profile.")
        else:
            st.info("No saved assessment found. Please fill the wizard once.")
            base_user = input_form_wizard()
            if base_user is None:
                st.stop()

        st.markdown("<div class='section-title'>Improvement controls</div>", unsafe_allow_html=True)
        cA, cB, cC, cD = st.columns(4)
        with cA:
            bmi_delta = st.slider("BMI change", -10.0, 5.0, -2.0, 0.5)
        with cB:
            glu_delta = st.slider("Glucose change (mg/dL)", -50.0, 50.0, -10.0, 1.0)
        with cC:
            sys_delta = st.slider("Systolic BP change", -30.0, 30.0, -10.0, 1.0)
        with cD:
            dia_delta = st.slider("Diastolic BP change", -20.0, 20.0, -5.0, 1.0)

        if st.button("Simulate comparison", type="primary"):
            # baseline
            p_d_b, p_h_b, p_hp_b, score_b, band_b, evo_b = compute_all(
                base_user, diabetes_model, heart_model, hyper_model,
                diabetes_cols, heart_cols, hyper_cols
            )

            improved_user = dict(base_user)
            improved_user["bmi"] = max(10.0, improved_user["bmi"] + bmi_delta)
            improved_user["glucose"] = max(50.0, improved_user["glucose"] + glu_delta)
            improved_user["systolic"] = max(70.0, improved_user["systolic"] + sys_delta)
            improved_user["diastolic"] = max(40.0, improved_user["diastolic"] + dia_delta)

            p_d_i, p_h_i, p_hp_i, score_i, band_i, evo_i = compute_all(
                improved_user, diabetes_model, heart_model, hyper_model,
                diabetes_cols, heart_cols, hyper_cols
            )

            left, right = st.columns(2)
            with left:
                st.markdown("#### Current scenario")
                score_gauge(score_b, band_b)
                risk_breakdown_cards(p_d_b, p_h_b, p_hp_b)
                show_future_projection(evo_b)

            with right:
                st.markdown("#### Improved scenario")
                score_gauge(score_i, band_i)
                risk_breakdown_cards(p_d_i, p_h_i, p_hp_i)
                show_future_projection(evo_i)

            st.success(f"Overall score change: {score_i - score_b:+.1f} points")

    # -------------------- History (Interactive Replay) --------------------
    else:  # My History
        st.markdown("<div class='section-title'>My History</div>", unsafe_allow_html=True)
        rows = fetch_user_history(username, limit=50)

        if not rows:
            st.info("No saved results yet. Run a risk assessment first.")
            return

        df = pd.DataFrame(
            [
                {
                    "ID": r["id"],
                    "Date and time": r["created_at"],
                    "Overall risk score": r["risk_score"],
                    "Risk band": r["risk_band"],
                    "Diabetes risk (%)": round(r["p_diabetes"] * 100, 1),
                    "Heart disease risk (%)": round(r["p_heart"] * 100, 1),
                    "Hypertension risk (%)": round(r["p_hyper"] * 100, 1),
                }
                for r in rows
            ]
        )
        st.dataframe(df, use_container_width=True)

        st.markdown("<div class='section-title'>Open a saved result</div>", unsafe_allow_html=True)
        options = {f"#{r['id']} • {r['created_at']} • Score {r['risk_score']:.1f} ({r['risk_band']})": r for r in rows}
        choice = st.selectbox("Select a saved run", list(options.keys()), index=0)
        sel = options[choice]

        st.markdown("<div class='section-title'>Saved Results (Replay)</div>", unsafe_allow_html=True)
        score_gauge(sel["risk_score"], sel["risk_band"])
        risk_breakdown_cards(sel["p_diabetes"], sel["p_heart"], sel["p_hyper"])

        fig = donut_chart(
            [sel["p_diabetes"], sel["p_heart"], sel["p_hyper"]],
            ["Diabetes", "Heart disease", "Hypertension"],
            "Estimated risk contribution"
        )
        st.pyplot(fig, clear_figure=True)

        st.markdown("<div class='section-title'>Future Projection</div>", unsafe_allow_html=True)
        show_future_projection(sel["evolution"])

        st.markdown("<div class='section-title'>Recommendations</div>", unsafe_allow_html=True)
        for r in sel["recs"]:
            st.write("• " + r)

        with st.expander("Show saved inputs (private to you)", expanded=False):
            st.json(sel["inputs"])


def admin_dashboard(username: str):
    # HARD GATE
    if st.session_state.auth.get("role") != "admin":
        st.error("Access denied. Admin dashboard is only for administrators.")
        st.stop()

    top_navbar("Health Risk Intelligence", "Administration Console", "Admin")

    st.markdown(
        """
    <div class="hero fadeUp">
      <span class="pill">Admin dashboard</span>
      <h2 style="margin:8px 0 2px 0;">Welcome, Administrator 🛡️</h2>
      <div class="small-muted">Privacy enforced: admin cannot view user history or inputs.</div>
    </div>
    <hr class="hr">
    """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.markdown("### Admin Navigation")
        page = st.radio(
            "Choose a section",
            ["📊 Model Dashboard", "🔍 Explainability Demo", "🛠️ System Health"],
            index=0,
        )
        st.markdown("---")
        st.write("Signed in as **Administrator**")
        st.caption("Role: admin")
        st.button("Logout", on_click=logout)

    if page == "📊 Model Dashboard":
        st.markdown("<div class='section-title'>Model Dashboard</div>", unsafe_allow_html=True)
        st.caption("Training metrics from model meta files. No user data is shown.")

        metas = [
            ("Diabetes model", load_meta(DIABETES_META_PATH)),
            ("Heart disease model", load_meta(HEART_META_PATH)),
            ("Hypertension model", load_meta(HYPER_META_PATH)),
        ]

        rows = []
        for name, meta in metas:
            if not meta:
                continue
            m = meta.get("metrics", {})
            rows.append(
                {
                    "Model": name,
                    "ROC-AUC": m.get("roc_auc"),
                    "F1 score": m.get("f1"),
                    "Precision": m.get("precision"),
                    "Recall": m.get("recall"),
                    "Accuracy": m.get("accuracy"),
                }
            )

        if not rows:
            st.warning("Meta JSON files not found. Make sure they exist in your project.")
        else:
            dfm = pd.DataFrame(rows)
            st.dataframe(dfm, use_container_width=True)
            st.markdown("<div class='section-title'>ROC-AUC comparison</div>", unsafe_allow_html=True)
            st.bar_chart(dfm.set_index("Model")["ROC-AUC"])
            st.markdown("<div class='section-title'>F1 score comparison</div>", unsafe_allow_html=True)
            st.bar_chart(dfm.set_index("Model")["F1 score"])

    elif page == "🔍 Explainability Demo":
        st.markdown("<div class='section-title'>Explainability Demo</div>", unsafe_allow_html=True)
        st.caption("Safe demo using synthetic data. No user data is used.")

        feat_names = get_diabetes_feature_names(diabetes_model)
        if feat_names:
            st.markdown("<div class='section-title'>Diabetes feature influence</div>", unsafe_allow_html=True)
            imp = get_linear_feature_importance(diabetes_model, feat_names)
            st.dataframe(pd.DataFrame(imp[:12], columns=["Feature", "Importance"]), use_container_width=True)
        else:
            st.info("Feature names not available for this diabetes model pipeline.")

        st.markdown("<div class='section-title'>SHAP waterfall plot (demo)</div>", unsafe_allow_html=True)
        try:
            fig = render_diabetes_shap_demo(diabetes_model)
            if fig is None:
                st.info("SHAP demo is not available for this model pipeline.")
            else:
                st.pyplot(fig, clear_figure=True)
        except Exception as e:
            st.error(f"SHAP demo failed: {e}")

    else:
        st.markdown("<div class='section-title'>System Health</div>", unsafe_allow_html=True)
        st.caption("Local checks. No user data is shown.")
        st.json(
            {
                "BASE_DIR": BASE_DIR,
                "DB_PATH": DB_PATH,
                "Diabetes model path": DIABETES_MODEL_PATH,
                "Heart model path": HEART_MODEL_PATH,
                "Hypertension model path": HYPER_MODEL_PATH,
                "Diabetes model exists": os.path.exists(DIABETES_MODEL_PATH),
                "Heart model exists": os.path.exists(HEART_MODEL_PATH),
                "Hypertension model exists": os.path.exists(HYPER_MODEL_PATH),
            }
        )


# ---------------------------------------------------------
# 9) STARTUP
# ---------------------------------------------------------
init_db_and_migrate()
ensure_default_admin()

diabetes_model, heart_model, hyper_model = load_models()
diabetes_cols = list(getattr(diabetes_model, "feature_names_in_", []))
heart_cols = list(getattr(heart_model, "feature_names_in_", []))
hyper_cols = list(getattr(hyper_model, "feature_names_in_", []))

if "auth" not in st.session_state:
    st.session_state.auth = {"logged_in": False, "username": None, "full_name": None, "role": None}

auth = st.session_state.auth

if not auth["logged_in"]:
    auth_screen()
else:
    if auth["role"] == "admin":
        admin_dashboard(auth["username"])
    else:
        user_dashboard(auth["username"])