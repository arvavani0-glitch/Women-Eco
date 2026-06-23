import streamlit as st
import pandas as pd
import numpy as np
import pickle
import json
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import shap
import warnings
warnings.filterwarnings('ignore')

# ─── Page config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Women's Economic Mobility",
    page_icon="👩‍💼",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── CSS ────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600&family=DM+Serif+Display&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

/* Hide default streamlit elements */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 2rem 2.5rem 2rem; max-width: 1200px; }

/* Top banner */
.app-header {
    background: #0f1117;
    border-radius: 16px;
    padding: 2.5rem 3rem;
    margin-bottom: 2rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
    border: 1px solid #1e2130;
}
.app-title {
    font-family: 'DM Serif Display', serif;
    font-size: 2rem;
    color: #ffffff;
    margin: 0 0 6px;
    line-height: 1.2;
}
.app-subtitle {
    font-size: 0.9rem;
    color: #8b92a5;
    margin: 0;
    font-weight: 300;
}
.app-badge {
    background: #1a2744;
    border: 1px solid #2a3a5c;
    border-radius: 10px;
    padding: 12px 18px;
    text-align: center;
}
.app-badge-num {
    font-family: 'DM Serif Display', serif;
    font-size: 1.8rem;
    color: #5b8dee;
    line-height: 1;
}
.app-badge-label {
    font-size: 0.7rem;
    color: #6b7280;
    margin-top: 2px;
    text-transform: uppercase;
    letter-spacing: 0.08em;
}

/* Metric cards */
.metric-row {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 12px;
    margin-bottom: 1.5rem;
}
.metric-card {
    background: #ffffff;
    border: 1px solid #e8eaed;
    border-radius: 12px;
    padding: 1.2rem 1.4rem;
}
.metric-card-val {
    font-family: 'DM Serif Display', serif;
    font-size: 1.8rem;
    color: #0c0d0d;
    line-height: 1;
    margin-bottom: 4px;
}
.metric-card-label {
    font-size: 0.78rem;
    color: #111827;
    text-transform: uppercase;
    letter-spacing: 0.06em;
}

/* Result box */
.result-box {
    background: #0f1117;
    border-radius: 16px;
    padding: 2rem;
    color: white;
    margin: 1.5rem 0;
    border: 1px solid #1e2130;
}
.result-label {
    font-size: 0.8rem;
    color: #6b7280;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-bottom: 8px;
}
.result-number {
    font-family: 'DM Serif Display', serif;
    font-size: 3.5rem;
    line-height: 1;
    margin-bottom: 4px;
}
.result-unit { font-size: 1.2rem; color: #8b92a5; }

/* Level badges */
.badge-high { background: #d1fae5; color: #065f46; padding: 4px 14px; border-radius: 20px; font-size: 0.8rem; font-weight: 500; }
.badge-mid  { background: #fef3c7; color: #92400e; padding: 4px 14px; border-radius: 20px; font-size: 0.8rem; font-weight: 500; }
.badge-low  { background: #fee2e2; color: #991b1b; padding: 4px 14px; border-radius: 20px; font-size: 0.8rem; font-weight: 500; }

/* Progress bar */
.prog-track {
    background: #1e2130;
    border-radius: 6px;
    height: 10px;
    margin: 1rem 0;
    overflow: hidden;
}
.prog-fill {
    height: 100%;
    border-radius: 6px;
    transition: width 0.5s ease;
}

/* Insight cards */
.insight-card {
    background: #f9fafb;
    border: 1px solid #e5e7eb;
    border-radius: 10px;
    padding: 14px 16px;
    margin-bottom: 10px;
    font-size: 0.88rem;
    color: #374151;
    line-height: 1.6;
}
.insight-card b { color: #111827; }

/* Section titles */
.section-title {
    font-size: 0.75rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: #9ca3af;
    margin: 1.5rem 0 0.8rem;
}

/* Sidebar styling */
[data-testid="stSidebar"] {
    background: #f8f9fb;
    border-right: 1px solid #e5e7eb;
}
[data-testid="stSidebar"] .stSlider label {
    font-size: 0.85rem !important;
    color: #374151 !important;
    font-weight: 500 !important;
}

/* Tab styling */
.stTabs [data-baseweb="tab-list"] {
    gap: 4px;
    background: #f3f4f6;
    padding: 4px;
    border-radius: 10px;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 8px;
    padding: 6px 16px;
    font-size: 0.85rem;
    font-weight: 500;
}
.stTabs [aria-selected="true"] {
    background: white !important;
    color: #111827 !important;
}
</style>
""", unsafe_allow_html=True)


# ─── Load model & data ───────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    with open('rf_model.pkl', 'rb') as f:
        model = pickle.load(f)
    return model

@st.cache_data
def load_data():
    df = pd.read_csv('final_dataset.csv')
    df['gdp_log'] = np.log1p(df['gdp_per_capita'])
    return df

try:
    model = load_model()
    df    = load_data()
    MODEL_LOADED = True
except FileNotFoundError:
    MODEL_LOADED = False

FEATURES = ['fertility_rate', 'gdp_log', 'education_index', 'internet_pct', 'urban_pct']

# ─── Country presets ─────────────────────────────────────────────────────────
PRESETS = {
    "— Select a country —": None,
    "🇮🇳 India":            dict(fertility=2.0, edu=65,  urban=36, gdp=2400,  internet=43),
    "🇺🇸 United States":    dict(fertility=1.7, edu=96,  urban=83, gdp=63000, internet=91),
    "🇩🇪 Germany":          dict(fertility=1.6, edu=102, urban=77, gdp=46000, internet=88),
    "🇳🇬 Nigeria":           dict(fertility=5.3, edu=45,  urban=52, gdp=2100,  internet=43),
    "🇸🇦 Saudi Arabia":     dict(fertility=2.3, edu=100, urban=84, gdp=23000, internet=95),
    "🇨🇳 China":             dict(fertility=1.7, edu=94,  urban=64, gdp=12500, internet=73),
    "🇧🇷 Brazil":            dict(fertility=1.7, edu=98,  urban=87, gdp=8700,  internet=74),
    "🇸🇪 Sweden":            dict(fertility=1.7, edu=130, urban=88, gdp=54000, internet=95),
    "🇲🇦 Morocco":           dict(fertility=2.4, edu=69,  urban=64, gdp=3400,  internet=74),
    "🇵🇰 Pakistan":          dict(fertility=3.5, edu=36,  urban=37, gdp=1500,  internet=36),
    "🇰🇪 Kenya":             dict(fertility=3.4, edu=58,  urban=28, gdp=1900,  internet=29),
    "🇯🇵 Japan":             dict(fertility=1.3, edu=102, urban=92, gdp=40000, internet=93),
}


# ─── Header ──────────────────────────────────────────────────────────────────
st.markdown("""
<div class="app-header">
  <div>
    <h1 class="app-title">Women's Economic Mobility</h1>
    <p class="app-subtitle">Predict female workforce participation using socioeconomic indicators</p>
  </div>
  <div style="display:flex; gap:12px;">
    <div class="app-badge">
      <div class="app-badge-num">196</div>
      <div class="app-badge-label">Countries</div>
    </div>
    <div class="app-badge">
      <div class="app-badge-num">0.65</div>
      <div class="app-badge-label">R² Score</div>
    </div>
    <div class="app-badge">
      <div class="app-badge-num">23</div>
      <div class="app-badge-label">Years</div>
    </div>
  </div>
</div>
""", unsafe_allow_html=True)

if not MODEL_LOADED:
    st.error("⚠️ Model files not found! Make sure `rf_model.pkl` and `final_dataset.csv` are in the same folder as `app.py`.")
    st.stop()


# ─── Tabs ─────────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["🔮  Predictor", "📊  Data Explorer", "🧠  Model Insights"])


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — PREDICTOR
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    col_left, col_right = st.columns([1, 1.1], gap="large")

    with col_left:
        st.markdown('<p class="section-title">Quick fill</p>', unsafe_allow_html=True)
        selected_country = st.selectbox("Select a country to autofill", list(PRESETS.keys()), label_visibility="collapsed")

        preset = PRESETS[selected_country]
        defaults = preset if preset else dict(fertility=2.5, edu=75, urban=55, gdp=8000, internet=45)

        st.markdown('<p class="section-title">Adjust indicators</p>', unsafe_allow_html=True)

        fertility = st.slider("🍼  Fertility rate (births per woman)",
                              1.0, 8.0, float(defaults['fertility']), 0.1,
                              help="Average number of births per woman")

        edu = st.slider("🎓  Girls' secondary school enrollment (%)",
                        0, 150, int(defaults['edu']), 1,
                        help="Female secondary enrollment rate — can exceed 100% due to repeaters")

        urban = st.slider("🏙️  Urban population (%)",
                          5, 100, int(defaults['urban']), 1,
                          help="Percentage of population living in urban areas")

        gdp = st.slider("💰  GDP per capita (USD)",
                        500, 80000, int(defaults['gdp']), 500,
                        help="Gross domestic product per person in current USD")

        internet = st.slider("🌐  Internet users (%)",
                             0, 100, int(defaults['internet']), 1,
                             help="Percentage of population using the internet")

    with col_right:
        # ── Prediction ──────────────────────────────────────────────────────
        gdp_log = np.log1p(gdp)
        input_df = pd.DataFrame([[fertility, gdp_log, edu, internet, urban]],
                                columns=FEATURES)
        prediction = float(model.predict(input_df)[0])
        prediction = round(min(max(prediction, 1), 99), 1)

        if prediction >= 60:
            level = "High"; badge_cls = "badge-high"; bar_color = "#059669"
        elif prediction >= 40:
            level = "Medium"; badge_cls = "badge-mid"; bar_color = "#d97706"
        else:
            level = "Low"; badge_cls = "badge-low"; bar_color = "#dc2626"

        global_avg = round(df['female_lfp'].mean(), 1)
        diff = round(prediction - global_avg, 1)
        diff_str = f"+{diff}%" if diff >= 0 else f"{diff}%"

        st.markdown(f"""
        <div class="result-box">
          <p class="result-label">Predicted female LFP rate</p>
          <div style="display:flex; align-items:baseline; gap:12px; margin-bottom:8px;">
            <span class="result-number">{prediction}<span class="result-unit">%</span></span>
            <span class="{badge_cls}">{level}</span>
          </div>
          <p style="color:#6b7280; font-size:0.82rem; margin:0;">
            {diff_str} vs global average ({global_avg}%)
          </p>
          <div class="prog-track">
            <div class="prog-fill" style="width:{prediction}%; background:{bar_color};"></div>
          </div>
          <div style="display:flex; justify-content:space-between; font-size:0.75rem; color:#6b7280;">
            <span>0%</span><span>Global avg: {global_avg}%</span><span>100%</span>
          </div>
        </div>
        """, unsafe_allow_html=True)

        # ── Metric cards ────────────────────────────────────────────────────
        st.markdown("""
        <div class="metric-row">
          <div class="metric-card">
            <div class="metric-card-val">±6.6%</div>
            <div class="metric-card-label">Model error (MAE)</div>
          </div>
          <div class="metric-card">
            <div class="metric-card-val">0.65</div>
            <div class="metric-card-label">R² accuracy</div>
          </div>
          <div class="metric-card">
            <div class="metric-card-val">RF</div>
            <div class="metric-card-label">Algorithm</div>
          </div>
        </div>
        """, unsafe_allow_html=True)

        # ── Insights ────────────────────────────────────────────────────────
        st.markdown('<p class="section-title">Key insights</p>', unsafe_allow_html=True)

        insights = []
        if fertility > 4:
            insights.append(("🔴", f"<b>High fertility ({fertility})</b> — major drag on workforce participation. Each additional birth reduces LFP by ~5%."))
        elif fertility < 2:
            insights.append(("🟢", f"<b>Low fertility ({fertility})</b> — fewer childcare responsibilities support higher participation."))
        else:
            insights.append(("🟡", f"<b>Moderate fertility ({fertility})</b> — manageable impact on participation rate."))

        if edu < 50:
            insights.append(("🔴", f"<b>Low education ({edu}%)</b> — girls' enrollment is critically low, limiting workforce entry."))
        elif edu >= 90:
            insights.append(("🟢", f"<b>Strong education ({edu}%)</b> — high enrollment is positively supporting participation."))
        else:
            insights.append(("🟡", f"<b>Education ({edu}%)</b> — room to improve. Increasing enrollment would boost LFP."))

        if urban >= 70:
            insights.append(("🟢", f"<b>High urbanization ({urban}%)</b> — urban economies offer more formal job opportunities for women."))
        else:
            insights.append(("🟡", f"<b>Urban population ({urban}%)</b> — expanding urban areas could unlock more participation."))

        for icon, text in insights:
            st.markdown(f'<div class="insight-card">{icon} {text}</div>', unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — DATA EXPLORER
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    col1, col2 = st.columns(2, gap="large")

    with col1:
        st.markdown('<p class="section-title">Top 10 countries (2022)</p>', unsafe_allow_html=True)
        latest = df[df['year'] == df['year'].max()].dropna(subset=['female_lfp'])
        top10  = latest.nlargest(10, 'female_lfp')[['country_name', 'female_lfp']].reset_index(drop=True)
        top10.columns = ['Country', 'Female LFP %']
        top10['Female LFP %'] = top10['Female LFP %'].round(1)
        top10.index += 1

        fig, ax = plt.subplots(figsize=(6, 4))
        bars = ax.barh(top10['Country'][::-1], top10['Female LFP %'][::-1],
                       color='#059669', alpha=0.85, height=0.6)
        for bar, val in zip(bars, top10['Female LFP %'][::-1]):
            ax.text(val + 0.5, bar.get_y() + bar.get_height()/2,
                    f'{val:.1f}%', va='center', fontsize=8.5, color='#374151')
        ax.set_xlabel('Female LFP %', fontsize=9, color='#6b7280')
        ax.spines[['top','right','left']].set_visible(False)
        ax.tick_params(labelsize=9)
        ax.set_xlim(0, 110)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close()

    with col2:
        st.markdown('<p class="section-title">Bottom 10 countries (2022)</p>', unsafe_allow_html=True)
        bot10 = latest.nsmallest(10, 'female_lfp')[['country_name', 'female_lfp']].reset_index(drop=True)
        bot10.columns = ['Country', 'Female LFP %']
        bot10['Female LFP %'] = bot10['Female LFP %'].round(1)

        fig, ax = plt.subplots(figsize=(6, 4))
        bars = ax.barh(bot10['Country'][::-1], bot10['Female LFP %'][::-1],
                       color='#dc2626', alpha=0.8, height=0.6)
        for bar, val in zip(bars, bot10['Female LFP %'][::-1]):
            ax.text(val + 0.3, bar.get_y() + bar.get_height()/2,
                    f'{val:.1f}%', va='center', fontsize=8.5, color='#374151')
        ax.set_xlabel('Female LFP %', fontsize=9, color='#6b7280')
        ax.spines[['top','right','left']].set_visible(False)
        ax.tick_params(labelsize=9)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close()

    st.divider()

    # ── Trend over time ──────────────────────────────────────────────────────
    st.markdown('<p class="section-title">Trend over time — select countries</p>', unsafe_allow_html=True)
    all_countries = sorted(df['country_name'].unique())
    default_sel   = ['India', 'Germany', 'United States', 'Saudi Arabia', 'Nigeria']
    default_sel   = [c for c in default_sel if c in all_countries]
    selected       = st.multiselect("Countries", all_countries, default=default_sel, label_visibility="collapsed")

    if selected:
        fig, ax = plt.subplots(figsize=(10, 4))
        colors  = ['#5b8dee','#059669','#d97706','#dc2626','#8b5cf6','#ec4899','#0891b2','#84cc16']
        for i, country in enumerate(selected):
            cdf = df[df['country_name'] == country].sort_values('year')
            ax.plot(cdf['year'], cdf['female_lfp'],
                    label=country, color=colors[i % len(colors)],
                    linewidth=2, marker='o', markersize=3)
        ax.set_ylabel('Female LFP %', fontsize=9, color='#6b7280')
        ax.set_xlabel('Year', fontsize=9, color='#6b7280')
        ax.legend(fontsize=8.5, framealpha=0.5)
        ax.spines[['top','right']].set_visible(False)
        ax.tick_params(labelsize=9)
        ax.set_facecolor('#fafafa')
        fig.tight_layout()
        st.pyplot(fig)
        plt.close()

    st.divider()

    # ── Correlation heatmap ──────────────────────────────────────────────────
    st.markdown('<p class="section-title">Feature correlations</p>', unsafe_allow_html=True)
    corr_cols = ['female_lfp','fertility_rate','gdp_per_capita','education_index','internet_pct','urban_pct']
    corr = df[corr_cols].corr()

    fig, ax = plt.subplots(figsize=(7, 5))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, annot=True, fmt='.2f', cmap='RdYlGn', center=0,
                square=True, linewidths=0.5, ax=ax,
                annot_kws={'size': 9}, mask=mask)
    ax.tick_params(labelsize=9)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — MODEL INSIGHTS
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    col1, col2 = st.columns(2, gap="large")

    with col1:
        st.markdown('<p class="section-title">Feature importance</p>', unsafe_allow_html=True)
        importance = pd.Series(model.feature_importances_, index=FEATURES).sort_values()
        feat_labels = {
            'fertility_rate' : 'Fertility rate',
            'gdp_log'        : 'GDP per capita (log)',
            'education_index': 'Girls education',
            'internet_pct'   : 'Internet access',
            'urban_pct'      : 'Urban population'
        }
        imp_labels = [feat_labels.get(f, f) for f in importance.index]
        colors_imp = ['#5b8dee' if v > 0.2 else '#93c5fd' for v in importance.values]

        fig, ax = plt.subplots(figsize=(6, 4))
        bars = ax.barh(imp_labels, importance.values, color=colors_imp, height=0.5)
        for bar, val in zip(bars, importance.values):
            ax.text(val + 0.003, bar.get_y() + bar.get_height()/2,
                    f'{val:.3f}', va='center', fontsize=9, color='#374151')
        ax.set_xlabel('Importance score', fontsize=9, color='#6b7280')
        ax.spines[['top','right','left']].set_visible(False)
        ax.tick_params(labelsize=9)
        ax.set_xlim(0, max(importance.values) * 1.25)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close()

    with col2:
        st.markdown('<p class="section-title">Model performance</p>', unsafe_allow_html=True)
        from sklearn.model_selection import train_test_split
        from sklearn.metrics import r2_score, mean_absolute_error

        feat_df = df.dropna(subset=FEATURES + ['female_lfp'])
        X = feat_df[FEATURES]
        y = feat_df['female_lfp']
        _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        preds = model.predict(X_test)

        fig, ax = plt.subplots(figsize=(5, 4))
        ax.scatter(y_test, preds, alpha=0.35, s=12, color='#5b8dee')
        mn, mx = y_test.min(), y_test.max()
        ax.plot([mn, mx], [mn, mx], 'r--', linewidth=1.5, label='Perfect prediction')
        r2  = r2_score(y_test, preds)
        mae = mean_absolute_error(y_test, preds)
        ax.set_xlabel('Actual LFP %', fontsize=9, color='#6b7280')
        ax.set_ylabel('Predicted LFP %', fontsize=9, color='#6b7280')
        ax.set_title(f'Actual vs Predicted  |  R²={r2:.3f}  MAE={mae:.2f}%',
                     fontsize=9, color='#374151')
        ax.legend(fontsize=8)
        ax.spines[['top','right']].set_visible(False)
        ax.tick_params(labelsize=8)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close()

    st.divider()

    # ── SHAP ────────────────────────────────────────────────────────────────
    st.markdown('<p class="section-title">SHAP — how each feature affects predictions</p>', unsafe_allow_html=True)

    with st.spinner("Calculating SHAP values..."):
        feat_df2 = df.dropna(subset=FEATURES + ['female_lfp'])
        X_shap   = feat_df2[FEATURES].sample(min(300, len(feat_df2)), random_state=42)
        explainer   = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_shap)

        shap.summary_plot(shap_values, X_shap,
                          feature_names=[feat_labels.get(f, f) for f in FEATURES],
                          show=False, plot_size=(8, 4))
        fig = plt.gcf()
        fig.tight_layout()
        st.pyplot(fig)
        plt.close()

    # ── Insights summary ────────────────────────────────────────────────────
    st.markdown('<p class="section-title">What the model learned</p>', unsafe_allow_html=True)

    findings = [
        ("🔴", "Fertility rate", "Strongest negative driver. Countries with fertility > 4 have on average 20% lower female LFP. More children = less time and opportunity to work."),
        ("🟢", "Girls' education", "Second most important. Each 10% increase in secondary enrollment boosts female LFP by ~2–3%. Education unlocks economic opportunity."),
        ("🟢", "Urban population", "Third strongest factor. Urban economies have formal job markets, childcare infrastructure, and service sectors that absorb female workers."),
        ("🔵", "GDP per capita", "Moderate impact. Wealthier nations generally have more female participation, but the relationship is non-linear."),
        ("⚪", "Internet access", "Least impactful feature. Digital access helps but is not a primary determinant of workforce participation at the national level."),
    ]

    for icon, title, desc in findings:
        st.markdown(f"""
        <div class="insight-card">
          {icon} <b>{title}</b> — {desc}
        </div>
        """, unsafe_allow_html=True)
