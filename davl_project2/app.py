from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import seaborn as sns
import streamlit as st
from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.impute import SimpleImputer
from sklearn.cluster import KMeans


APP_TITLE = "The Precise Pulse – Disease Pattern Identification System"

BG = "#F8FAFC"
PRIMARY = "#0F4C81"
BORDER = "rgba(15, 76, 129, 0.15)"
TEXT = "#0F172A"
MUTED = "#475569"


FEATURES = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]
TARGET = "Outcome"

ZERO_AS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]


@dataclass(frozen=True)
class ModelBundle:
    name: str
    pipeline: ImbPipeline
    test_accuracy: float
    confusion: np.ndarray
    feature_efficiency_note: str
    interpretability_note: str


def _inject_css() -> None:
    st.markdown(
        f"""
        <style>
          .stApp {{
            background: {BG};
            color: {TEXT};
          }}

          /* global text defaults (avoid overly-broad div/span overrides) */
          html, body, [data-testid="stAppViewContainer"] {{
            color: {TEXT};
          }}
          .stMarkdown, .stMarkdown p, .stMarkdown li {{
            color: {TEXT};
          }}
          small, .stCaption, [data-testid="stCaptionContainer"] {{
            color: {MUTED};
          }}

          /* headings / page headers */
          h1, h2, h3 {{
            color: {PRIMARY} !important;
          }}
          /* Streamlit top header bar (keep white, readable) */
          [data-testid="stHeader"] {{
            background: white !important;
          }}
          [data-testid="stHeader"] * {{
            color: {PRIMARY} !important;
          }}

          /* custom top heading bar inside the app */
          .pp-topbar {{
            position: relative;
            top: 0;
            z-index: 1;
            background: white;
            border: 1px solid {BORDER};
            border-radius: 16px;
            padding: 14px 16px;
            margin: 8px 0 16px 0;
            box-shadow: 0 1px 0 rgba(2, 8, 23, 0.04);
            overflow: visible;
          }}
          .pp-topbar-title {{
            font-size: 1.15rem;
            font-weight: 900;
            color: {PRIMARY} !important;
            margin: 0;
            line-height: 1.35;
            letter-spacing: -0.02em;
          }}
          .pp-topbar-sub {{
            font-size: 0.9rem;
            color: {MUTED} !important;
            margin: 4px 0 0 0;
            line-height: 1.35;
          }}

          /* tighten top padding */
          .block-container {{
            padding-top: 2.25rem;
            padding-bottom: 2.5rem;
          }}

          /* sidebar */
          section[data-testid="stSidebar"] {{
            background: white;
            border-right: 1px solid {BORDER};
          }}
          section[data-testid="stSidebar"] * {{
            color: {TEXT};
          }}

          /* widgets: enforce light surfaces + readable text */
          /* text inputs + number inputs */
          [data-testid="stTextInput"] input,
          [data-testid="stNumberInput"] input,
          [data-testid="stTextArea"] textarea {{
            background: white !important;
            color: {TEXT} !important;
            -webkit-text-fill-color: {TEXT} !important;
            opacity: 1 !important;
            caret-color: {TEXT} !important;
            border: 1px solid {BORDER} !important;
            border-radius: 12px !important;
          }}
          [data-testid="stNumberInput"] input[type="number"] {{
            color: {TEXT} !important;
            -webkit-text-fill-color: {TEXT} !important;
            opacity: 1 !important;
          }}
          /* force widget labels to remain visible */
          [data-testid="stWidgetLabel"] p,
          [data-testid="stWidgetLabel"] label,
          .stNumberInput label,
          .stTextInput label,
          .stTextArea label,
          .stSelectbox label {{
            color: {TEXT} !important;
            -webkit-text-fill-color: {TEXT} !important;
            opacity: 1 !important;
            font-weight: 600 !important;
          }}

          /* selectbox */
          [data-testid="stSelectbox"] > div {{
            background: transparent !important;
          }}
          [data-testid="stSelectbox"] div[data-baseweb="select"] {{
            background: white !important;
            border: 1px solid {BORDER} !important;
            border-radius: 12px !important;
          }}
          [data-testid="stSelectbox"] div[data-baseweb="select"] * {{
            color: {TEXT} !important;
          }}

          /* radio */
          [data-testid="stRadio"] * {{
            color: {TEXT} !important;
          }}

          /* number input +/- buttons (sometimes appear very dark) */
          [data-testid="stNumberInput"] button {{
            background: white !important;
            color: {TEXT} !important;
            border: 1px solid {BORDER} !important;
            border-radius: 10px !important;
          }}
          [data-testid="stNumberInput"] button:hover {{
            background: rgba(15, 76, 129, 0.06) !important;
            color: {TEXT} !important;
          }}

          /* expander */
          [data-testid="stExpander"] {{
            background: white !important;
            border: 1px solid {BORDER} !important;
            border-radius: 16px !important;
          }}
          [data-testid="stExpander"] * {{
            color: {TEXT};
          }}

          /* dataframes */
          [data-testid="stDataFrame"] {{
            background: white !important;
            border: 1px solid {BORDER} !important;
            border-radius: 16px !important;
          }}

          .pp-title {{
            font-size: 1.35rem;
            font-weight: 800;
            color: {PRIMARY};
            margin: 0 0 0.5rem 0;
            letter-spacing: -0.02em;
          }}

          .pp-subtitle {{
            color: {MUTED};
            font-size: 0.95rem;
            margin-bottom: 1.0rem;
          }}

          .pp-card {{
            background: white;
            border: 1px solid {BORDER};
            border-radius: 16px;
            padding: 16px 16px;
            box-shadow: 0 1px 0 rgba(2, 8, 23, 0.04);
          }}

          .pp-metric-label {{
            color: {MUTED};
            font-size: 0.85rem;
            margin-bottom: 0.2rem;
          }}
          .pp-metric-value {{
            font-size: 1.6rem;
            font-weight: 800;
            color: {TEXT};
            line-height: 1.1;
          }}
          .pp-metric-note {{
            margin-top: 0.35rem;
            color: {MUTED};
            font-size: 0.85rem;
          }}

          .pp-pill {{
            display: inline-block;
            padding: 0.25rem 0.55rem;
            border-radius: 999px;
            border: 1px solid {BORDER};
            background: rgba(15, 76, 129, 0.06);
            color: {PRIMARY};
            font-weight: 700;
            font-size: 0.85rem;
          }}

          .pp-section-title {{
            font-size: 1.05rem;
            font-weight: 800;
            color: {TEXT};
            margin: 0.1rem 0 0.6rem 0;
          }}

          .pp-muted {{
            color: {MUTED};
          }}

          /* buttons */
          .stButton>button {{
            background: {PRIMARY};
            color: white;
            border: 0;
            border-radius: 12px;
            padding: 0.6rem 0.9rem;
            font-weight: 700;
          }}
          .stButton>button:hover {{
            background: #0b3c67;
            color: white;
          }}

          /* tabs */
          button[role="tab"] {{
            border-radius: 12px !important;
          }}
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def load_pima() -> pd.DataFrame:
    # Common public mirror of the Pima Indians Diabetes dataset.
    url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
    df = pd.read_csv(url, header=None)
    df.columns = FEATURES + [TARGET]
    return df


def make_preprocessed_xy(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    df = df.copy()
    for c in ZERO_AS_MISSING:
        df.loc[df[c] == 0, c] = np.nan
    x = df[FEATURES]
    y = df[TARGET].astype(int)
    return x, y


@st.cache_resource(show_spinner=False)
def train_and_evaluate(seed: int = 42) -> Dict[str, ModelBundle]:
    df = load_pima()
    x, y = make_preprocessed_xy(df)

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=seed, stratify=y
    )

    # Shared preprocessing for all models.
    # Imputation is applied BEFORE SMOTE (SMOTE requires no NaNs).
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    smote = SMOTE(random_state=seed)

    lr = LogisticRegression(max_iter=2000, solver="lbfgs")
    lda = LDA()

    lr_pipe = ImbPipeline(
        steps=[
            ("imputer", imputer),
            ("smote", smote),
            ("scaler", scaler),
            ("model", lr),
        ]
    )

    pca_lr_pipe = ImbPipeline(
        steps=[
            ("imputer", imputer),
            ("smote", smote),
            ("scaler", scaler),
            ("pca", PCA(n_components=4, random_state=seed)),
            ("model", lr),
        ]
    )

    lda_pipe = ImbPipeline(
        steps=[
            ("imputer", imputer),
            ("smote", smote),
            ("scaler", scaler),
            ("model", lda),
        ]
    )

    bundles: Dict[str, ModelBundle] = {}
    for name, pipe, eff, interp in [
        (
            "Logistic Regression (Baseline)",
            lr_pipe,
            "Uses all 8 clinical features (max information).",
            "Highly interpretable linear decision boundary.",
        ),
        (
            "PCA + Logistic Regression",
            pca_lr_pipe,
            "Reduces 8 → 4 components (more efficient).",
            "Interpretability average (components mix features).",
        ),
        (
            "LDA",
            lda_pipe,
            "Uses all 8 features; learns discriminant projection.",
            "Interpretable directionality, but stronger assumptions.",
        ),
    ]:
        pipe.fit(x_train, y_train)
        proba = pipe.predict_proba(x_test)[:, 1]
        pred = (proba >= 0.5).astype(int)
        acc = float(accuracy_score(y_test, pred))
        cm = confusion_matrix(y_test, pred)
        bundles[name] = ModelBundle(
            name=name,
            pipeline=pipe,
            test_accuracy=acc,
            confusion=cm,
            feature_efficiency_note=eff,
            interpretability_note=interp,
        )

    return bundles


def select_final_model(bundles: Dict[str, ModelBundle]) -> ModelBundle:
    # User-selected final model.
    return bundles["PCA + Logistic Regression"]


def risk_label(p: float) -> str:
    if p < 0.33:
        return "Low Risk"
    if p < 0.67:
        return "Medium Risk"
    return "High Risk"


def _fmt_pct(x: float) -> str:
    return f"{x * 100:.0f}%"


def ensure_audit_state() -> None:
    if "audit" not in st.session_state:
        st.session_state.audit = []


def log_audit(action: str, model_used: str, result: str) -> None:
    ensure_audit_state()
    st.session_state.audit.insert(
        0,
        {
            "Timestamp": dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "Action": action,
            "Model used": model_used,
            "Prediction result": result,
        },
    )


def metric_card(label: str, value: str, note: str | None = None) -> None:
    st.markdown(
        f"""
        <div class="pp-card">
          <div class="pp-metric-label">{label}</div>
          <div class="pp-metric-value">{value}</div>
          {"<div class='pp-metric-note'>" + note + "</div>" if note else ""}
        </div>
        """,
        unsafe_allow_html=True,
    )


def apply_plotly_light(fig: go.Figure) -> go.Figure:
    strong_text = "#111827"
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(color=strong_text, size=14),
        title=dict(font=dict(color=strong_text, size=18)),
        legend=dict(font=dict(color=strong_text, size=13), title=dict(font=dict(color=strong_text))),
        hoverlabel=dict(font=dict(color=strong_text, size=13), bgcolor="white", bordercolor="rgba(15,76,129,0.35)"),
        margin=dict(l=10, r=10, t=10, b=10),
    )
    fig.update_xaxes(
        showgrid=True,
        gridcolor="rgba(15, 76, 129, 0.16)",
        zeroline=False,
        tickfont=dict(color=strong_text, size=13),
        title_font=dict(color=strong_text, size=14),
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor="rgba(15, 76, 129, 0.16)",
        zeroline=False,
        tickfont=dict(color=strong_text, size=13),
        title_font=dict(color=strong_text, size=14),
    )
    return fig


def dashboard_page(df: pd.DataFrame, bundles: Dict[str, ModelBundle], final_model: ModelBundle) -> None:
    st.markdown(f"<div class='pp-title'>{APP_TITLE}</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='pp-subtitle'>Clinical dashboard for diabetes pattern identification, cohort overview, and data quality checks.</div>",
        unsafe_allow_html=True,
    )

    total = int(len(df))
    diabetic = int(df[TARGET].sum())
    non_diabetic = total - diabetic
    diabetic_pct = diabetic / total
    avg_age = float(df["Age"].mean())
    # BMI contains zeros in raw data; treat zeros as missing for average display.
    avg_bmi = float(df["BMI"].replace(0, np.nan).mean())

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("Total Patients", f"{total}", "Pima cohort size")
    with c2:
        metric_card("Diabetic Patients", f"{diabetic}", f"{_fmt_pct(diabetic_pct)} of cohort")
    with c3:
        metric_card("Avg Age", f"{avg_age:.1f}", "Years")
    with c4:
        metric_card("Avg BMI", f"{avg_bmi:.1f}", "kg/m² (zeros excluded)")

    st.write("")
    left, right = st.columns([1, 1])

    with left:
        st.markdown("<div class='pp-card'>", unsafe_allow_html=True)
        st.markdown("<div class='pp-section-title'>Non-Diabetic vs Diabetic</div>", unsafe_allow_html=True)
        fig = go.Figure(
            data=[
                go.Pie(
                    labels=["Non-Diabetic", "Diabetic"],
                    values=[non_diabetic, diabetic],
                    hole=0.62,
                    marker=dict(colors=["#93C5FD", PRIMARY]),
                    textinfo="percent",
                )
            ]
        )
        fig.update_layout(
            showlegend=True,
            legend=dict(orientation="h", y=-0.05),
        )
        apply_plotly_light(fig)
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        st.markdown("<div class='pp-card'>", unsafe_allow_html=True)
        st.markdown("<div class='pp-section-title'>Missing Data Heatmap</div>", unsafe_allow_html=True)
        st.markdown(
            "<div class='pp-muted'>Missing values shown after treating clinical zeros as missing.</div>",
            unsafe_allow_html=True,
        )

        mdf = df.copy()
        for c in ZERO_AS_MISSING:
            mdf.loc[mdf[c] == 0, c] = np.nan
        miss_cols = ["Glucose", "Insulin", "BMI", "BloodPressure"]
        # seaborn can be picky with boolean arrays + custom palettes in some envs;
        # render a stable 0/1 matrix instead.
        miss = mdf[miss_cols].isna().astype(int)

        fig2, ax = plt.subplots(figsize=(7, 3.2))
        cmap = ListedColormap(["#F1F5F9", PRIMARY])
        sns.heatmap(
            miss,
            cbar=False,
            ax=ax,
            cmap=cmap,
            vmin=0,
            vmax=1,
            linewidths=0.0,
            linecolor="white",
            yticklabels=False,
        )
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.set_title("")
        st.pyplot(fig2, clear_figure=True)
        st.markdown("</div>", unsafe_allow_html=True)

    st.write("")
    st.markdown("<div class='pp-card'>", unsafe_allow_html=True)
    st.markdown("<div class='pp-section-title'>Feature Correlation Heatmap</div>", unsafe_allow_html=True)
    cdf = df.copy()
    for c in ZERO_AS_MISSING:
        cdf.loc[cdf[c] == 0, c] = np.nan
    corr = cdf[FEATURES + [TARGET]].corr(numeric_only=True).fillna(0.0)
    fig3, ax3 = plt.subplots(figsize=(10, 5))
    sns.heatmap(corr, cmap="Blues", annot=True, fmt=".2f", linewidths=0.5, ax=ax3)
    ax3.set_title("")
    st.pyplot(fig3, clear_figure=True)
    st.markdown("</div>", unsafe_allow_html=True)

    st.write("")
    with st.expander("Model evaluation (Accuracy + Confusion Matrix)", expanded=False):
        evaluation_page(bundles, final_model)


def _pca_projection(df: pd.DataFrame, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    x, _ = make_preprocessed_xy(df)
    x_imp = SimpleImputer(strategy="median").fit_transform(x)
    x_scaled = StandardScaler().fit_transform(x_imp)
    pca2 = PCA(n_components=2, random_state=seed).fit_transform(x_scaled)
    return x_scaled, pca2


def _cluster_name_map(centroids_df: pd.DataFrame) -> Dict[int, str]:
    # Identify clusters by relative centroid glucose/BMI patterns.
    # Works best for k=3; for other k we return generic mapping.
    if len(centroids_df) != 3:
        return {int(i): f"Cluster {int(i) + 1}" for i in centroids_df.index}

    score = (
        centroids_df["Glucose"].rank(method="min")
        + centroids_df["BMI"].rank(method="min")
    )
    high_risk = int(score.idxmax())
    healthy = int(score.idxmin())
    moderate = int((set(centroids_df.index) - {high_risk, healthy}).pop())

    return {
        high_risk: "High Risk Diabetic Group (High Glucose, High BMI)",
        moderate: "Moderate Risk Group (Medium values)",
        healthy: "Healthy Group (Low Glucose, Normal BMI)",
    }


def cluster_explorer_page(df: pd.DataFrame) -> None:
    st.markdown(f"<div class='pp-title'>Cluster Explorer</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='pp-subtitle'>PCA-based visualization and clustering to reveal disease pattern groupings.</div>",
        unsafe_allow_html=True,
    )

    x_scaled, pca2 = _pca_projection(df)

    st.markdown("<div class='pp-card'>", unsafe_allow_html=True)
    st.markdown("<div class='pp-section-title'>Elbow Graph (k=2–6)</div>", unsafe_allow_html=True)
    ks = list(range(2, 7))
    inertias = []
    for k in ks:
        km = KMeans(n_clusters=k, random_state=42, n_init="auto")
        km.fit(x_scaled)
        inertias.append(float(km.inertia_))
    fig_elbow = px.line(x=ks, y=inertias, markers=True, labels={"x": "k (clusters)", "y": "Inertia"})
    fig_elbow.update_traces(line_color=PRIMARY, marker_color=PRIMARY)
    apply_plotly_light(fig_elbow)
    st.plotly_chart(fig_elbow, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

    st.write("")
    k_selected = st.sidebar.slider("Clusters (k)", min_value=2, max_value=6, value=3, step=1)

    km = KMeans(n_clusters=k_selected, random_state=42, n_init="auto").fit(x_scaled)
    labels = km.labels_

    pca_df = pd.DataFrame({"PC1": pca2[:, 0], "PC2": pca2[:, 1], "Cluster": labels.astype(int)})

    st.markdown("<div class='pp-card'>", unsafe_allow_html=True)
    st.markdown("<div class='pp-section-title'>PCA Scatter Plot (PC1 vs PC2)</div>", unsafe_allow_html=True)
    fig_scatter = px.scatter(
        pca_df,
        x="PC1",
        y="PC2",
        color="Cluster",
        color_discrete_sequence=px.colors.sequential.Blues,
        opacity=0.85,
    )
    apply_plotly_light(fig_scatter)
    st.plotly_chart(fig_scatter, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

    st.write("")
    st.markdown("<div class='pp-card'>", unsafe_allow_html=True)
    st.markdown("<div class='pp-section-title'>Dendrogram (Hierarchical Clustering)</div>", unsafe_allow_html=True)
    # Sample for performance; dendrogram on all points can be heavy.
    n = min(250, x_scaled.shape[0])
    z = linkage(x_scaled[:n], method="ward")
    fig_d, ax_d = plt.subplots(figsize=(10, 4))
    dendrogram(z, no_labels=True, color_threshold=None, ax=ax_d)
    ax_d.set_xlabel("Patients (sampled)")
    ax_d.set_ylabel("Distance")
    st.pyplot(fig_d, clear_figure=True)
    st.markdown("</div>", unsafe_allow_html=True)

    st.write("")
    st.markdown("<div class='pp-card'>", unsafe_allow_html=True)
    st.markdown("<div class='pp-section-title'>Cluster Profiles</div>", unsafe_allow_html=True)

    # Cluster centroids in original feature space (scaled); translate patterns using imputed raw features.
    x_imp = SimpleImputer(strategy="median").fit_transform(make_preprocessed_xy(df)[0])
    centroids = []
    for i in range(k_selected):
        mask = labels == i
        if mask.sum() == 0:
            centroids.append(np.full(len(FEATURES), np.nan))
        else:
            centroids.append(np.nanmean(x_imp[mask], axis=0))
    centroids_df = pd.DataFrame(centroids, columns=FEATURES)
    centroids_df.index = list(range(k_selected))
    name_map = _cluster_name_map(centroids_df)

    show = centroids_df[["Glucose", "BMI", "Age", "BloodPressure", "Insulin"]].copy()
    show.insert(0, "Clinical Profile", [name_map[int(i)] for i in show.index])
    st.dataframe(show, use_container_width=True, hide_index=True)
    st.markdown("</div>", unsafe_allow_html=True)


def _default_patient_from_df(df: pd.DataFrame) -> Dict[str, float]:
    d = {}
    for c in FEATURES:
        s = df[c].copy()
        if c in ZERO_AS_MISSING:
            s = s.replace(0, np.nan)
        d[c] = float(np.nanmedian(s))
    d["Pregnancies"] = float(np.nanmedian(df["Pregnancies"]))
    return d


def _predict_proba(bundle: ModelBundle, patient: Dict[str, float]) -> float:
    x = pd.DataFrame([patient], columns=FEATURES)
    p = float(bundle.pipeline.predict_proba(x)[:, 1][0])
    return p


def _insights(patient: Dict[str, float], df: pd.DataFrame) -> List[str]:
    insights: List[str] = []
    ref = {}
    for c in FEATURES:
        s = df[c].copy()
        if c in ZERO_AS_MISSING:
            s = s.replace(0, np.nan)
        ref[c] = {
            "p50": float(np.nanpercentile(s, 50)),
            "p75": float(np.nanpercentile(s, 75)),
        }

    if patient["Glucose"] >= ref["Glucose"]["p75"]:
        insights.append("High Glucose → major risk factor")
    if patient["BMI"] >= ref["BMI"]["p75"]:
        insights.append("High BMI → obesity-related risk")
    if patient["Age"] >= ref["Age"]["p75"]:
        insights.append("Age → contributing factor")
    if patient["BloodPressure"] >= ref["BloodPressure"]["p75"]:
        insights.append("Elevated BloodPressure → metabolic risk contributor")
    if patient["DiabetesPedigreeFunction"] >= ref["DiabetesPedigreeFunction"]["p75"]:
        insights.append("High DiabetesPedigreeFunction → genetic susceptibility indicator")

    if not insights:
        insights.append("Overall feature levels are closer to cohort median → lower clinical risk signals")

    return insights


def patient_risk_page(df: pd.DataFrame, bundles: Dict[str, ModelBundle], final_model: ModelBundle) -> None:
    st.markdown("<div class='pp-title'>Patient Risk Analyzer</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='pp-subtitle'>Enter patient measurements and compute real-time diabetes risk with clinical insights.</div>",
        unsafe_allow_html=True,
    )

    ensure_audit_state()
    if "patient_base" not in st.session_state:
        st.session_state.patient_base = _default_patient_from_df(df)

    with st.sidebar:
        st.markdown("### Model")
        model_name = st.selectbox(
            "Prediction model",
            options=list(bundles.keys()),
            index=list(bundles.keys()).index(final_model.name),
        )
        st.markdown("### Patient inputs")

    patient: Dict[str, float] = {}
    cols = st.columns(2)
    for i, feat in enumerate(FEATURES):
        with cols[i % 2]:
            default = float(st.session_state.patient_base.get(feat, 0.0))
            if feat in ["Pregnancies", "Age"]:
                patient[feat] = float(
                    st.number_input(feat, min_value=0, max_value=120, value=int(round(default)), step=1)
                )
            else:
                patient[feat] = float(
                    st.number_input(feat, min_value=0.0, max_value=300.0, value=float(default), step=0.5)
                )

    left, right = st.columns([1.1, 0.9])
    with left:
        st.markdown("<div class='pp-card'>", unsafe_allow_html=True)
        st.markdown("<div class='pp-section-title'>Output Panel</div>", unsafe_allow_html=True)

        if st.button("Analyze Risk"):
            bundle = bundles[model_name]
            p = _predict_proba(bundle, patient)
            label = risk_label(p)
            st.session_state.patient_base = patient
            log_audit("Patient risk analysis", model_name, f"{_fmt_pct(p)} ({label})")

            st.markdown(f"<span class='pp-pill'>Diabetes Risk: {_fmt_pct(p)}</span>", unsafe_allow_html=True)
            st.write("")
            st.markdown(f"**Risk Label:** {label}")
        else:
            st.markdown(
                "<span class='pp-pill'>Ready</span> <span class='pp-muted'>Click “Analyze Risk” to compute probability.</span>",
                unsafe_allow_html=True,
            )
        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        st.markdown("<div class='pp-card'>", unsafe_allow_html=True)
        st.markdown("<div class='pp-section-title'>Insights</div>", unsafe_allow_html=True)
        for t in _insights(patient, df):
            st.markdown(f"- **{t}**")
        st.markdown("</div>", unsafe_allow_html=True)


def what_if_page(df: pd.DataFrame, bundles: Dict[str, ModelBundle], final_model: ModelBundle) -> None:
    st.markdown("<div class='pp-title'>What-If Simulator</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='pp-subtitle'>Dynamically change key variables and observe predicted risk shifts and sensitivity.</div>",
        unsafe_allow_html=True,
    )

    ensure_audit_state()
    base = st.session_state.get("patient_base") or _default_patient_from_df(df)
    bundle = bundles[final_model.name]

    st.markdown("<div class='pp-card'>", unsafe_allow_html=True)
    st.markdown("<div class='pp-section-title'>Before vs After</div>", unsafe_allow_html=True)

    left, right = st.columns(2)
    with left:
        st.markdown("**Before**")
        base_inputs = base.copy()
        st.dataframe(pd.DataFrame([base_inputs])[["Glucose", "BMI", "Age", "BloodPressure"]], hide_index=True)
    with right:
        st.markdown("**After**")
        after = base.copy()
        after["Glucose"] = float(st.number_input("Glucose", min_value=0.0, max_value=300.0, value=float(base["Glucose"]), step=1.0))
        after["BMI"] = float(st.number_input("BMI", min_value=0.0, max_value=70.0, value=float(base["BMI"]), step=0.5))
        after["Age"] = float(st.number_input("Age", min_value=0, max_value=120, value=int(round(base["Age"])), step=1))
        after["BloodPressure"] = float(
            st.number_input("BloodPressure", min_value=0.0, max_value=200.0, value=float(base["BloodPressure"]), step=1.0)
        )
        st.dataframe(pd.DataFrame([after])[["Glucose", "BMI", "Age", "BloodPressure"]], hide_index=True)

    p_before = _predict_proba(bundle, base_inputs)
    p_after = _predict_proba(bundle, after)

    fig_g = go.Figure(
        go.Indicator(
            mode="gauge+number+delta",
            value=p_after * 100,
            delta={"reference": p_before * 100, "increasing": {"color": PRIMARY}, "decreasing": {"color": "#16A34A"}},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": PRIMARY},
                "bgcolor": "white",
                "bordercolor": BORDER,
                "steps": [
                    {"range": [0, 33], "color": "#DBEAFE"},
                    {"range": [33, 67], "color": "#BFDBFE"},
                    {"range": [67, 100], "color": "#93C5FD"},
                ],
            },
            title={"text": "Risk Change Gauge"},
            number={"suffix": "%"},
        )
    )
    fig_g.update_layout(margin=dict(l=10, r=10, t=50, b=10))
    apply_plotly_light(fig_g)
    st.plotly_chart(fig_g, use_container_width=True)

    if st.button("Log Simulation Result"):
        st.session_state.patient_base = after
        log_audit(
            "What-if simulation",
            final_model.name,
            f"Before {_fmt_pct(p_before)} → After {_fmt_pct(p_after)}",
        )

    st.markdown("</div>", unsafe_allow_html=True)

    st.write("")
    st.markdown("<div class='pp-card'>", unsafe_allow_html=True)
    st.markdown("<div class='pp-section-title'>Sensitivity Analysis</div>", unsafe_allow_html=True)

    feat = st.selectbox("Feature", options=["BMI", "Glucose", "Age", "BloodPressure"])
    if feat in ["Age"]:
        xs = np.linspace(max(0, after[feat] - 20), after[feat] + 20, 25)
    elif feat == "BMI":
        xs = np.linspace(max(0, after[feat] - 10), after[feat] + 10, 25)
    elif feat == "BloodPressure":
        xs = np.linspace(max(0, after[feat] - 30), after[feat] + 30, 25)
    else:
        xs = np.linspace(max(0, after[feat] - 60), after[feat] + 60, 25)

    ys = []
    for v in xs:
        tmp = after.copy()
        tmp[feat] = float(v)
        ys.append(_predict_proba(bundle, tmp))

    fig_s = px.line(
        x=xs,
        y=ys,
        labels={"x": feat, "y": "Risk Probability"},
        markers=True,
    )
    fig_s.update_traces(line_color=PRIMARY, marker_color=PRIMARY)
    apply_plotly_light(fig_s)
    st.plotly_chart(fig_s, use_container_width=True)

    st.write("")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            "<div class='pp-card'><div class='pp-section-title'>Insight</div><div class='pp-muted'>Reducing BMI lowers diabetes risk significantly</div></div>",
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            "<div class='pp-card'><div class='pp-section-title'>Insight</div><div class='pp-muted'>Glucose is the most sensitive variable</div></div>",
            unsafe_allow_html=True,
        )

    st.markdown("</div>", unsafe_allow_html=True)


def evaluation_page(bundles: Dict[str, ModelBundle], final_model: ModelBundle) -> None:
    st.markdown("<div class='pp-title'>Model Evaluation</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='pp-subtitle'>Accuracy comparison, confusion matrix, and final model selection logic.</div>",
        unsafe_allow_html=True,
    )

    st.markdown("<div class='pp-card'>", unsafe_allow_html=True)
    st.markdown("<div class='pp-section-title'>Accuracy Comparison</div>", unsafe_allow_html=True)

    names = [b.name for b in bundles.values()]
    accs = [b.test_accuracy for b in bundles.values()]
    fig = px.bar(x=names, y=accs, labels={"x": "Model", "y": "Test Accuracy"})
    fig.update_traces(marker_color=PRIMARY)
    apply_plotly_light(fig)
    fig.update_layout(yaxis=dict(range=[0, 1]))
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

    st.write("")
    st.markdown("<div class='pp-card'>", unsafe_allow_html=True)
    st.markdown("<div class='pp-section-title'>Confusion Matrix</div>", unsafe_allow_html=True)
    cm = final_model.confusion
    fig_cm, ax = plt.subplots(figsize=(5.2, 4.2))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_xticklabels(["Non-Diabetic", "Diabetic"])
    ax.set_yticklabels(["Non-Diabetic", "Diabetic"], rotation=0)
    st.pyplot(fig_cm, clear_figure=True)
    st.markdown("</div>", unsafe_allow_html=True)

    st.write("")
    st.markdown("<div class='pp-card'>", unsafe_allow_html=True)
    st.markdown("<div class='pp-section-title'>Final Model Selection</div>", unsafe_allow_html=True)
    st.markdown(
        "**Logistic Regression is selected as the final model because it achieves the highest test accuracy despite minor assumption violations. "
        "PCA improves efficiency but may lose information, while LDA assumptions are not fully satisfied.**"
    )
    st.markdown("**All Model Comparison (reference: PCA + Logistic Regression)**")
    for model_name in [
        "Logistic Regression (Baseline)",
        "PCA + Logistic Regression",
        "LDA",
    ]:
        b = bundles[model_name]
        marker = " (Selected)" if model_name == "PCA + Logistic Regression" else ""
        st.markdown(
            f"- **{model_name}{marker}** | "
            f"Accuracy: {b.test_accuracy:.3f} | "
            f"Feature efficiency: {b.feature_efficiency_note} | "
            f"Interpretability: {b.interpretability_note}"
        )
    st.write("")
    st.markdown(f"- **Selected model**: {final_model.name}")
    st.markdown(f"- **Test accuracy**: {final_model.test_accuracy:.3f}")
    st.markdown(f"- **Feature efficiency**: {final_model.feature_efficiency_note}")
    st.markdown(f"- **Interpretability**: {final_model.interpretability_note}")
    st.markdown("</div>", unsafe_allow_html=True)


def audit_logs_page() -> None:
    st.markdown("<div class='pp-title'>Audit Logs</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='pp-subtitle'>Traceability for predictions and simulations (timestamped events).</div>",
        unsafe_allow_html=True,
    )

    ensure_audit_state()
    st.markdown("<div class='pp-card'>", unsafe_allow_html=True)
    st.markdown("<div class='pp-section-title'>Events</div>", unsafe_allow_html=True)
    if not st.session_state.audit:
        st.markdown("<div class='pp-muted'>No actions logged yet.</div>", unsafe_allow_html=True)
    else:
        st.dataframe(pd.DataFrame(st.session_state.audit), use_container_width=True, hide_index=True)
    st.markdown("</div>", unsafe_allow_html=True)

    st.write("")
    c1, c2 = st.columns([0.25, 0.75])
    with c1:
        if st.button("Clear Logs"):
            st.session_state.audit = []
    with c2:
        st.markdown("<div class='pp-muted'>Audit logs are stored in-session for this run.</div>", unsafe_allow_html=True)


def main() -> None:
    st.set_page_config(page_title=APP_TITLE, layout="wide")
    _inject_css()

    df = load_pima()
    bundles = train_and_evaluate()

    final = select_final_model(bundles)

    with st.sidebar:
        st.markdown(f"<div class='pp-title'>Precise Pulse</div>", unsafe_allow_html=True)
        st.markdown(
            "<div class='pp-subtitle'>Clinical Decision Support System</div>",
            unsafe_allow_html=True,
        )
        page = st.radio(
            "Navigation",
            [
                "Dashboard",
                "Cluster Explorer",
                "Patient Risk Analyzer",
                "What-If Simulator",
                "Audit Logs",
            ],
        )
        st.markdown("---")
        st.markdown(f"<span class='pp-pill'>Final model: {final.name}</span>", unsafe_allow_html=True)

    # Visible top heading (Streamlit's own header bar has no title text by default)
    st.markdown(
        f"""
        <div class="pp-topbar">
          <div class="pp-topbar-title">{APP_TITLE}</div>
          <div class="pp-topbar-sub">Clinical Decision Support System • Pima Indians Diabetes Cohort</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if page == "Dashboard":
        dashboard_page(df, bundles, final)
    elif page == "Cluster Explorer":
        cluster_explorer_page(df)
    elif page == "Patient Risk Analyzer":
        patient_risk_page(df, bundles, final)
    elif page == "What-If Simulator":
        what_if_page(df, bundles, final)
    elif page == "Audit Logs":
        audit_logs_page()


if __name__ == "__main__":
    main()

