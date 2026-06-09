import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Heart Disease Predictor",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  /* Fonts & base */
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
  html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

  /* Dark card */
  .card {
    background: linear-gradient(135deg, #1e2a3a 0%, #16202e 100%);
    border-radius: 16px;
    padding: 24px;
    margin-bottom: 16px;
    border: 1px solid rgba(255,255,255,0.07);
    box-shadow: 0 4px 24px rgba(0,0,0,0.3);
  }

  /* Result banners */
  .result-safe {
    background: linear-gradient(135deg, #0d4f3c 0%, #0a3d2e 100%);
    border-left: 5px solid #00c896;
    border-radius: 12px; padding: 24px; text-align: center;
  }
  .result-risk {
    background: linear-gradient(135deg, #4f1414 0%, #3d0a0a 100%);
    border-left: 5px solid #ff4d4d;
    border-radius: 12px; padding: 24px; text-align: center;
  }

  /* Metric tiles */
  .metric-tile {
    background: rgba(255,255,255,0.05);
    border-radius: 12px; padding: 16px; text-align: center;
    border: 1px solid rgba(255,255,255,0.08);
  }
  .metric-val  { font-size: 2rem; font-weight: 700; color: #60b4ff; }
  .metric-lbl  { font-size: 0.78rem; color: #8a9bb0; margin-top: 4px; text-transform: uppercase; letter-spacing: 0.08em; }

  /* Sidebar styling */
  section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f1923 0%, #152030 100%);
    border-right: 1px solid rgba(255,255,255,0.07);
  }

  /* Slider accent */
  .stSlider > div > div > div > div { background: #3d8ef0 !important; }

  /* Button */
  .stButton > button {
    width: 100%; padding: 14px; font-size: 1rem; font-weight: 600;
    background: linear-gradient(135deg, #2563eb 0%, #1d4ed8 100%);
    border: none; border-radius: 10px; color: white; cursor: pointer;
    transition: all 0.2s ease;
    box-shadow: 0 4px 15px rgba(37,99,235,0.4);
  }
  .stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 25px rgba(37,99,235,0.55);
  }

  /* Tab styling */
  .stTabs [data-baseweb="tab-list"] { gap: 8px; }
  .stTabs [data-baseweb="tab"] {
    border-radius: 8px; padding: 8px 20px;
    background: rgba(255,255,255,0.05);
    border: 1px solid rgba(255,255,255,0.08);
  }
  .stTabs [aria-selected="true"] {
    background: #2563eb !important;
    border-color: #2563eb !important;
  }

  h1 { font-weight: 700; }
  h2, h3 { font-weight: 600; color: #e2e8f0; }
</style>
""", unsafe_allow_html=True)


# ── Load artefacts ────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    return joblib.load("heart_disease_model.pkl")

@st.cache_data
def load_data():
    return pd.read_csv("heart.csv")

model = load_model()
df    = load_data()

FEATURE_COLS = ['age','sex','cp','trestbps','chol','fbs',
                'restecg','thalach','exang','oldpeak','slope','ca','thal']

LABELS = {
    "sex":     {0: "Female", 1: "Male"},
    "cp":      {0: "Typical Angina", 1: "Atypical Angina", 2: "Non-Anginal Pain", 3: "Asymptomatic"},
    "fbs":     {0: "≤ 120 mg/dl", 1: "> 120 mg/dl"},
    "restecg": {0: "Normal", 1: "ST-T Abnormality", 2: "LV Hypertrophy"},
    "exang":   {0: "No", 1: "Yes"},
    "slope":   {0: "Upsloping", 1: "Flat", 2: "Downsloping"},
    "thal":    {0: "Normal", 1: "Fixed Defect", 2: "Reversible Defect"},
}

# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR  – Input form
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🩺 Patient Parameters")
    st.markdown("---")

    st.markdown("### 👤 Demographics")
    age = st.slider("Age", 20, 80, 50)
    sex = st.radio("Sex", [0, 1], format_func=lambda x: LABELS["sex"][x], horizontal=True)

    st.markdown("### 💓 Cardiac Indicators")
    cp      = st.selectbox("Chest Pain Type",   [0,1,2,3], format_func=lambda x: LABELS["cp"][x])
    trestbps= st.slider("Resting Blood Pressure (mm Hg)", 80, 200, 120)
    chol    = st.slider("Serum Cholesterol (mg/dl)", 100, 600, 240)
    thalach = st.slider("Max Heart Rate Achieved", 60, 220, 150)
    oldpeak = st.slider("ST Depression (oldpeak)", 0.0, 6.5, 1.0, step=0.1)
    slope   = st.selectbox("ST Slope",          [0,1,2], format_func=lambda x: LABELS["slope"][x])

    st.markdown("### 🔬 Lab Results")
    fbs     = st.radio("Fasting Blood Sugar",   [0,1], format_func=lambda x: LABELS["fbs"][x])
    restecg = st.selectbox("Resting ECG",       [0,1,2], format_func=lambda x: LABELS["restecg"][x])
    exang   = st.radio("Exercise-Induced Angina",[0,1], format_func=lambda x: LABELS["exang"][x], horizontal=True)
    ca      = st.slider("Major Vessels (Fluoroscopy)", 0, 4, 0)
    thal    = st.selectbox("Thalassemia",       [0,1,2], format_func=lambda x: LABELS["thal"][x])

    st.markdown("---")
    predict_btn = st.button("🔍 Predict Now")


# ─────────────────────────────────────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────────────────────────────────────
col_h1, col_h2 = st.columns([3, 1])
with col_h1:
    st.markdown("# ❤️ Heart Disease Prediction Dashboard")
    st.caption("AI-powered cardiac risk assessment using Decision Tree Classifier")
with col_h2:
    healthy = int((df["target"] == 0).sum())
    at_risk = int((df["target"] == 1).sum())
    st.markdown(f"""
    <div class='card' style='padding:14px; text-align:center;'>
      <div style='font-size:0.75rem; color:#8a9bb0; text-transform:uppercase; letter-spacing:.08em;'>Dataset</div>
      <div style='font-size:1.6rem; font-weight:700; color:#60b4ff;'>{len(df)}</div>
      <div style='font-size:0.75rem; color:#8a9bb0;'>patients · {len(FEATURE_COLS)} features</div>
    </div>""", unsafe_allow_html=True)

st.markdown("---")

# ─────────────────────────────────────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────────────────────────────────────
tab_pred, tab_explore, tab_insight = st.tabs(["🔍 Prediction", "📊 Data Explorer", "💡 Insights"])

# ══════════════════════  TAB 1 – PREDICTION  ══════════════════════
with tab_pred:

    input_data = pd.DataFrame([[age, sex, cp, trestbps, chol, fbs,
                                 restecg, thalach, exang, oldpeak,
                                 slope, ca, thal]], columns=FEATURE_COLS)

    if predict_btn:
        pred   = model.predict(input_data)[0]
        proba  = model.predict_proba(input_data)[0]
        risk_p = proba[1] * 100
        safe_p = proba[0] * 100

        # ── Result banner ────────────────────────────────────────
        if pred == 1:
            st.markdown(f"""
            <div class='result-risk'>
              <div style='font-size:3rem;'>⚠️</div>
              <div style='font-size:1.8rem; font-weight:700; color:#ff6b6b; margin:8px 0;'>High Risk Detected</div>
              <div style='font-size:1rem; color:#ffaaaa;'>The model predicts a <b>{risk_p:.1f}%</b> probability of heart disease.</div>
              <div style='font-size:0.85rem; color:#cc8888; margin-top:8px;'>Please consult a cardiologist immediately.</div>
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class='result-safe'>
              <div style='font-size:3rem;'>✅</div>
              <div style='font-size:1.8rem; font-weight:700; color:#00d4a0; margin:8px 0;'>Low Risk</div>
              <div style='font-size:1rem; color:#aaeecc;'>The model predicts a <b>{safe_p:.1f}%</b> probability of being healthy.</div>
              <div style='font-size:0.85rem; color:#88ccaa; margin-top:8px;'>Maintain a healthy lifestyle and continue regular check-ups.</div>
            </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Gauge + bar side-by-side ─────────────────────────────
        c1, c2 = st.columns(2)

        with c1:
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=risk_p,
                number={"suffix": "%", "font": {"size": 40, "color": "#e2e8f0"}},
                title={"text": "Risk Score", "font": {"size": 18, "color": "#8a9bb0"}},
                gauge={
                    "axis": {"range": [0, 100], "tickcolor": "#8a9bb0"},
                    "bar": {"color": "#ff4d4d" if risk_p > 50 else "#00c896", "thickness": 0.3},
                    "bgcolor": "#1e2a3a",
                    "bordercolor": "#2d3f57",
                    "steps": [
                        {"range": [0,  33], "color": "#0d2e1f"},
                        {"range": [33, 66], "color": "#2e2a0a"},
                        {"range": [66,100], "color": "#2e0a0a"},
                    ],
                    "threshold": {"line": {"color": "white", "width": 3}, "thickness": 0.8, "value": risk_p},
                }
            ))
            fig_gauge.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor ="rgba(0,0,0,0)",
                font_color="#e2e8f0", height=280, margin=dict(t=40,b=10,l=20,r=20)
            )
            st.plotly_chart(fig_gauge, use_container_width=True)

        with c2:
            fig_bar = go.Figure(go.Bar(
                x=["No Heart Disease", "Heart Disease"],
                y=[safe_p, risk_p],
                marker_color=["#00c896", "#ff4d4d"],
                text=[f"{safe_p:.1f}%", f"{risk_p:.1f}%"],
                textposition="outside",
                textfont=dict(size=14, color="#e2e8f0"),
            ))
            fig_bar.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor ="rgba(0,0,0,0)",
                font_color="#e2e8f0", height=280,
                margin=dict(t=30,b=10,l=10,r=10),
                yaxis=dict(range=[0,115], showgrid=False, zeroline=False),
                xaxis=dict(showgrid=False),
                title=dict(text="Prediction Confidence", font=dict(size=16)),
                showlegend=False,
            )
            st.plotly_chart(fig_bar, use_container_width=True)

        # ── Patient summary cards ────────────────────────────────
        st.markdown("### 📋 Patient Summary")
        metrics = [
            ("Age",         age,          "years"),
            ("Blood Press.", trestbps,    "mm Hg"),
            ("Cholesterol", chol,         "mg/dl"),
            ("Max HR",      thalach,      "bpm"),
            ("ST Depression",f"{oldpeak:.1f}", ""),
            ("Vessels",     ca,           ""),
        ]
        cols = st.columns(len(metrics))
        for col, (lbl, val, unit) in zip(cols, metrics):
            with col:
                st.markdown(f"""
                <div class='metric-tile'>
                  <div class='metric-val'>{val}</div>
                  <div class='metric-lbl'>{lbl}<br><span style='color:#5a7a9a'>{unit}</span></div>
                </div>""", unsafe_allow_html=True)

    else:
        st.markdown("""
        <div class='card' style='text-align:center; padding:48px;'>
          <div style='font-size:4rem;'>🫀</div>
          <div style='font-size:1.4rem; font-weight:600; color:#e2e8f0; margin:16px 0;'>Ready to Analyse</div>
          <div style='color:#8a9bb0;'>Adjust the patient parameters in the sidebar<br>and click <b>Predict Now</b> to get an assessment.</div>
        </div>""", unsafe_allow_html=True)

# ══════════════════════  TAB 2 – DATA EXPLORER  ══════════════════════
with tab_explore:
    st.markdown("### Dataset Overview")
    m1, m2, m3, m4 = st.columns(4)
    stats = [
        ("Total Patients", len(df),                       "👥"),
        ("At Risk",        int((df.target==1).sum()),      "⚠️"),
        ("Healthy",        int((df.target==0).sum()),      "✅"),
        ("Avg Age",        f"{df.age.mean():.1f}",         "🎂"),
    ]
    for col, (lbl, val, ico) in zip([m1,m2,m3,m4], stats):
        with col:
            st.markdown(f"""
            <div class='metric-tile'>
              <div style='font-size:1.8rem;'>{ico}</div>
              <div class='metric-val'>{val}</div>
              <div class='metric-lbl'>{lbl}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    c_left, c_right = st.columns(2)

    with c_left:
        # Age distribution
        fig_age = px.histogram(df, x="age", color="target",
                               color_discrete_map={0:"#00c896", 1:"#ff4d4d"},
                               labels={"target":"Diagnosis","age":"Age"},
                               title="Age Distribution by Diagnosis",
                               nbins=20, barmode="overlay", opacity=0.75)
        fig_age.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                               font_color="#e2e8f0", legend=dict(bgcolor="rgba(0,0,0,0)"))
        fig_age.for_each_trace(lambda t: t.update(name="Heart Disease" if t.name=="1" else "Healthy"))
        st.plotly_chart(fig_age, use_container_width=True)

    with c_right:
        # Target donut
        counts = df.target.value_counts()
        fig_pie = go.Figure(go.Pie(
            labels=["Healthy", "Heart Disease"],
            values=[counts[0], counts[1]],
            hole=0.55,
            marker=dict(colors=["#00c896","#ff4d4d"],
                        line=dict(color="#16202e", width=3)),
            textinfo="label+percent",
            textfont_size=13,
        ))
        fig_pie.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", font_color="#e2e8f0",
            title="Diagnosis Distribution",
            annotations=[dict(text=f"{len(df)}<br>patients", x=0.5, y=0.5,
                              font_size=14, showarrow=False, font_color="#e2e8f0")]
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    # Correlation heatmap
    corr = df.corr()
    fig_corr = px.imshow(corr, color_continuous_scale="RdBu_r",
                          zmin=-1, zmax=1, title="Feature Correlation Matrix",
                          text_auto=".2f")
    fig_corr.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                            font_color="#e2e8f0", height=500)
    st.plotly_chart(fig_corr, use_container_width=True)

    with st.expander("📄 View Raw Data"):
        st.dataframe(df.style.background_gradient(cmap="Blues"), use_container_width=True)

# ══════════════════════  TAB 3 – INSIGHTS  ══════════════════════
with tab_insight:
    st.markdown("### Feature Analysis")

    feat_sel = st.selectbox("Select a feature to explore", FEATURE_COLS)

    fi_left, fi_right = st.columns(2)

    with fi_left:
        if feat_sel in LABELS:
            counts_feat = df.groupby([feat_sel, "target"]).size().reset_index(name="count")
            counts_feat["label"] = counts_feat[feat_sel].map(LABELS[feat_sel])
            counts_feat["diagnosis"] = counts_feat["target"].map({0:"Healthy", 1:"Heart Disease"})
            fig_f = px.bar(counts_feat, x="label", y="count", color="diagnosis",
                           color_discrete_map={"Healthy":"#00c896","Heart Disease":"#ff4d4d"},
                           title=f"{feat_sel.capitalize()} vs Diagnosis",
                           barmode="group")
        else:
            fig_f = px.box(df, x="target", y=feat_sel,
                           color="target",
                           color_discrete_map={0:"#00c896", 1:"#ff4d4d"},
                           labels={"target":"Diagnosis"},
                           title=f"{feat_sel.capitalize()} Distribution")
            fig_f.for_each_trace(lambda t: t.update(name="Healthy" if t.name=="0" else "Heart Disease"))
        fig_f.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                             font_color="#e2e8f0", legend=dict(bgcolor="rgba(0,0,0,0)"))
        st.plotly_chart(fig_f, use_container_width=True)

    with fi_right:
        # Feature importance from best estimator
        try:
            best = model.best_estimator_
            importance = best.feature_importances_
            fi_df = pd.DataFrame({"Feature": FEATURE_COLS, "Importance": importance})
            fi_df = fi_df.sort_values("Importance", ascending=True)
            fig_imp = px.bar(fi_df, x="Importance", y="Feature", orientation="h",
                             title="Feature Importances (Best Tree)",
                             color="Importance", color_continuous_scale="Blues")
            fig_imp.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                                   font_color="#e2e8f0", showlegend=False)
            st.plotly_chart(fig_imp, use_container_width=True)
        except Exception:
            st.info("Feature importance unavailable for this model type.")

    # Scatter comparison
    st.markdown("### Scatter Plot Explorer")
    sc1, sc2 = st.columns(2)
    with sc1:
        x_feat = st.selectbox("X-axis", FEATURE_COLS, index=0)
    with sc2:
        y_feat = st.selectbox("Y-axis", FEATURE_COLS, index=7)

    fig_sc = px.scatter(df, x=x_feat, y=y_feat, color="target",
                        color_discrete_map={0:"#00c896", 1:"#ff4d4d"},
                        labels={"target":"Diagnosis"},
                        title=f"{x_feat} vs {y_feat}",
                        opacity=0.75, size_max=8)
    fig_sc.for_each_trace(lambda t: t.update(name="Healthy" if t.name=="0" else "Heart Disease"))
    fig_sc.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                          font_color="#e2e8f0", legend=dict(bgcolor="rgba(0,0,0,0)"))
    st.plotly_chart(fig_sc, use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# Footer
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style='text-align:center; color:#4a6080; font-size:0.8rem; padding:12px 0;'>
  ❤️ Heart Disease Predictor · Built with Streamlit & Plotly ·
  <span style='color:#ff6b6b;'>For educational purposes only — not a medical device.</span>
</div>""", unsafe_allow_html=True)