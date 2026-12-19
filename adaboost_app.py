import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import AdaBoostClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    precision_score,
    recall_score,
    f1_score,
)

st.set_page_config(
    page_title="BankPulse | Subscription Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');
    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    .stApp { background: #f4f7fb; }
    [data-testid="stHeader"] { background: rgba(244,247,251,0.9); }
    .block-container { padding-top: 1.5rem; padding-bottom: 3rem; max-width: 1450px; }
    section[data-testid="stSidebar"] { background: #111827; }
    section[data-testid="stSidebar"] * { color: #f8fafc !important; }
    section[data-testid="stSidebar"] [data-baseweb="select"] *,
    section[data-testid="stSidebar"] input { color: #111827 !important; }
    section[data-testid="stSidebar"] .stSlider [data-testid="stTickBar"] { background: #64748b; }
    .hero {
        padding: 30px 34px; border-radius: 22px; color: white;
        background: linear-gradient(120deg, #172554 0%, #1d4ed8 58%, #06b6d4 100%);
        margin-bottom: 22px; box-shadow: 0 12px 30px rgba(29,78,216,.16);
    }
    .hero h1 { color: white; font-size: 2.35rem; margin: 0 0 8px 0; }
    .hero p { color: #dbeafe; font-size: 1.05rem; margin: 0; }
    .eyebrow { color: #bfdbfe; text-transform: uppercase; letter-spacing: 2px; font-size: .76rem; font-weight: 800; }
    .section-title { font-size: 1.35rem; font-weight: 800; color: #172554; margin: 8px 0 3px; }
    .section-sub { color: #64748b; margin-bottom: 15px; }
    div[data-testid="stMetric"] {
        background: white; padding: 17px 19px; border-radius: 16px;
        border: 1px solid #e5eaf2; box-shadow: 0 4px 14px rgba(15,23,42,.04);
    }
    div[data-testid="stMetricLabel"] { color: #64748b; font-weight: 600; }
    div[data-testid="stMetricValue"] { color: #172554; font-weight: 800; }
    .result-card {
        padding: 24px; border-radius: 18px; text-align: center;
        background: white; border: 1px solid #e2e8f0; margin: 10px 0 16px;
    }
    .result-yes { border-left: 7px solid #16a34a; }
    .result-no { border-left: 7px solid #f59e0b; }
    .result-label { font-size: 1.8rem; font-weight: 800; color: #172554; }
    .result-caption { color: #64748b; margin-top: 5px; }
    .small-note { color: #64748b; font-size: .85rem; }
    .stButton > button, .stFormSubmitButton > button {
        border-radius: 10px; font-weight: 700; min-height: 2.8rem;
    }
    div[data-testid="stTabs"] button { font-weight: 700; }
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_data():
    return pd.read_csv("bank_marketing.csv")


def prepare_data(raw):
    data = raw.copy().drop_duplicates()

    required = [
        "age", "balance", "loan", "job", "previous_result",
        "subscribed", "call_duration_sec", "calls_this_campaign"
    ]
    missing = [col for col in required if col not in data.columns]
    if missing:
        raise ValueError("Dataset is missing required columns: " + ", ".join(missing))

    data["balance"] = data["balance"].astype(str).str.strip()
    has_k = data["balance"].str.lower().str.contains("k", na=False)
    data["balance"] = data["balance"].str.lower().str.replace("k", "", regex=False)
    data["balance"] = pd.to_numeric(data["balance"], errors="coerce")
    data.loc[has_k, "balance"] = data.loc[has_k, "balance"] * 1000

    for col in ["age", "balance", "call_duration_sec", "calls_this_campaign"]:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    data.loc[data["age"] < 18, "age"] = np.nan
    data["age"] = data["age"].fillna(data["age"].median())
    for col in ["balance", "call_duration_sec", "calls_this_campaign"]:
        data[col] = data[col].fillna(data[col].median())

    for col in ["job", "loan", "previous_result", "subscribed"]:
        data[col] = data[col].astype(str).str.strip().str.capitalize()

    data["job"] = data["job"].replace({"Retd": "Retired"})
    data["loan"] = data["loan"].replace({"Y": "Yes", "N": "No"})
    data["previous_result"] = data["previous_result"].replace(
        {"Na": "New", "Unknown": "New", "Other": "New"}
    )
    data["subscribed"] = data["subscribed"].replace({"Y": "Yes", "N": "No"})

    data = data[data["subscribed"].isin(["Yes", "No"])].copy()
    data["loan"] = data["loan"].map({"No": 0, "Yes": 1}).fillna(0).astype(int)

    return data


def build_features(data):
    encoded = pd.get_dummies(
        data,
        columns=["job", "previous_result"],
        dtype=int
    )
    X = encoded.drop(columns="subscribed")
    y = encoded["subscribed"]
    return X, y


@st.cache_resource(show_spinner="Training your AdaBoost model...")
def train_model(n_estimators, learning_rate, test_size, random_state, data_signature):
    data = prepare_data(load_data())
    X, y = build_features(data)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    model = AdaBoostClassifier(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        random_state=random_state
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    return model, X, X_train, X_test, y_train, y_test, predictions, data


def section_heading(title, subtitle=""):
    st.markdown(f'<div class="section-title">{title}</div>', unsafe_allow_html=True)
    if subtitle:
        st.markdown(f'<div class="section-sub">{subtitle}</div>', unsafe_allow_html=True)


# Sidebar control panel
with st.sidebar:
    st.markdown("## 🎛️ Control panel")
    st.caption("Configure the model and dashboard.")
    st.markdown("---")
    st.markdown("### 🤖 AdaBoost settings")
    n_estimators = st.slider("Number of estimators", 25, 300, 100, 25)
    learning_rate = st.slider("Learning rate", 0.05, 2.0, 0.5, 0.05)
    st.markdown("### 🧪 Training settings")
    test_size = st.slider("Test data (%)", 10, 40, 20, 5) / 100
    random_state = st.number_input("Random seed", min_value=0, max_value=9999, value=42, step=1)
    st.markdown("---")
    st.markdown("### 🧭 Navigation")
    st.caption("Use the tabs in the main workspace.")
    st.markdown("---")
    st.markdown("**BankPulse**")
    st.caption("AdaBoost-powered subscription analytics")


try:
    raw_data = load_data()
    clean_data = prepare_data(raw_data)
    signature = f"{len(clean_data)}-{n_estimators}-{learning_rate}-{test_size}-{random_state}"
    model, X, X_train, X_test, y_train, y_test, y_pred, clean_data = train_model(
        n_estimators, learning_rate, test_size, int(random_state), signature
    )
except FileNotFoundError:
    st.error("Dataset not found. Keep **bank_marketing.csv** in the same folder as this Streamlit app.")
    st.stop()
except Exception as e:
    st.error(f"Unable to prepare the data or train the model: {e}")
    st.stop()

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, pos_label="Yes", zero_division=0)
recall = recall_score(y_test, y_pred, pos_label="Yes", zero_division=0)
f1 = f1_score(y_test, y_pred, pos_label="Yes", zero_division=0)

st.markdown("""
<div class="hero">
    <div class="eyebrow">Machine learning • Customer intelligence</div>
    <h1>📊 BankPulse</h1>
    <p>Understand customer behaviour and predict who is most likely to subscribe.</p>
</div>
""", unsafe_allow_html=True)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Model accuracy", f"{accuracy:.1%}", help="Accuracy on the held-out test dataset")
m2.metric("Precision", f"{precision:.1%}", help="How often predicted subscribers were actual subscribers")
m3.metric("Recall", f"{recall:.1%}", help="How many actual subscribers the model identified")
m4.metric("Decision stumps", len(model.estimators_))

st.caption(
    f"Current configuration: {n_estimators} estimators · learning rate {learning_rate:.2f} "
    f"· test split {test_size:.0%} · random seed {random_state}"
)

overview_tab, predict_tab, analytics_tab, data_tab = st.tabs(
    ["🏠 Overview", "🔮 Make a prediction", "📈 Model analytics", "🗂️ Dataset explorer"]
)

with overview_tab:
    section_heading("Performance overview", "A quick snapshot of the model and the customer dataset.")
    left, right = st.columns([1.15, 1])
    with left:
        st.markdown("#### Subscription distribution")
        counts = clean_data["subscribed"].value_counts().reindex(["Yes", "No"]).fillna(0)
        fig, ax = plt.subplots(figsize=(6, 3.4))
        bars = ax.bar(["Subscribed", "Not subscribed"], counts.values, color=["#16a34a", "#94a3b8"], width=.55)
        ax.set_ylabel("Customers")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.2)
        for bar, value in zip(bars, counts.values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(), f"{int(value):,}", ha="center", va="bottom", fontweight="bold")
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
    with right:
        st.markdown("#### Dataset at a glance")
        a, b = st.columns(2)
        a.metric("Total customers", f"{len(clean_data):,}")
        b.metric("Input features", X.shape[1])
        a.metric("Average age", f"{clean_data['age'].mean():.1f} years")
        b.metric("Average balance", f"{clean_data['balance'].mean():,.0f}")
        st.info("Use the control panel on the left to experiment with model settings. The metrics and charts update when the model is retrained.")

with predict_tab:
    section_heading("Customer subscription prediction", "Enter a customer profile to estimate the likelihood of subscription.")
    job_options = sorted(clean_data["job"].dropna().unique().tolist())
    result_options = sorted(clean_data["previous_result"].dropna().unique().tolist())
    with st.form("customer_prediction"):
        st.markdown("#### Customer profile")
        c1, c2, c3 = st.columns(3)
        with c1:
            age = st.number_input("Customer age", min_value=18, max_value=100, value=35, step=1)
            balance = st.number_input("Account balance", min_value=0, value=25000, step=1000)
        with c2:
            loan = st.selectbox("Personal loan", ["No", "Yes"])
            job = st.selectbox("Job category", job_options)
        with c3:
            duration = st.number_input("Call duration (seconds)", min_value=0, value=300, step=10)
            calls = st.number_input("Calls in this campaign", min_value=0, value=2, step=1)
        previous_result = st.selectbox("Previous campaign result", result_options)
        submitted = st.form_submit_button("✨ Predict subscription likelihood", use_container_width=True)

    if submitted:
        customer = pd.DataFrame(0, index=[0], columns=X.columns)
        customer["age"] = age
        customer["balance"] = balance
        customer["loan"] = 1 if loan == "Yes" else 0
        customer["call_duration_sec"] = duration
        customer["calls_this_campaign"] = calls

        job_col = f"job_{job}"
        result_col = f"previous_result_{previous_result}"
        if job_col in customer.columns:
            customer.loc[0, job_col] = 1
        if result_col in customer.columns:
            customer.loc[0, result_col] = 1

        prediction = model.predict(customer)[0]
        probabilities = model.predict_proba(customer)[0]
        classes = list(model.classes_)
        yes_probability = probabilities[classes.index("Yes")] if "Yes" in classes else 0
        no_probability = 1 - yes_probability

        result_class = "result-yes" if prediction == "Yes" else "result-no"
        result_text = "Likely to subscribe" if prediction == "Yes" else "Unlikely to subscribe"
        result_icon = "✅" if prediction == "Yes" else "ℹ️"
        st.markdown(
            f'<div class="result-card {result_class}"><div class="result-label">{result_icon} {result_text}</div>'
            f'<div class="result-caption">AdaBoost prediction: <b>{prediction}</b></div></div>',
            unsafe_allow_html=True
        )
        p1, p2 = st.columns(2)
        p1.metric("Subscription probability", f"{yes_probability:.1%}")
        p2.metric("Non-subscription probability", f"{no_probability:.1%}")
        st.progress(float(yes_probability), text="Estimated subscription likelihood")
        st.caption("This is a machine-learning estimate, not a guarantee of customer behaviour.")

with analytics_tab:
    section_heading("Model analytics", "Inspect how the model performs on unseen test records.")
    chart1, chart2 = st.columns(2)
    with chart1:
        st.markdown("#### Confusion matrix")
        cm = confusion_matrix(y_test, y_pred, labels=model.classes_)
        fig, ax = plt.subplots(figsize=(5, 4))
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(len(model.classes_)), [f"Pred. {x}" for x in model.classes_])
        ax.set_yticks(range(len(model.classes_)), [f"Actual {x}" for x in model.classes_])
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=14, fontweight="bold")
        fig.colorbar(im, ax=ax, fraction=.046, pad=.04)
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
    with chart2:
        st.markdown("#### Feature importance")
        importance = pd.Series(model.feature_importances_, index=X.columns).sort_values().tail(10)
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.barh(importance.index, importance.values, color="#2563eb")
        ax.set_xlabel("Importance")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", alpha=.2)
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with st.expander("Detailed classification report"):
        report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
        st.dataframe(pd.DataFrame(report).transpose().round(3), use_container_width=True)

    with st.expander("Compare training and testing accuracy"):
        train_accuracy = accuracy_score(y_train, model.predict(X_train))
        test_accuracy = accuracy_score(y_test, y_pred)
        comparison = pd.DataFrame({
            "Dataset": ["Training", "Testing"],
            "Accuracy": [train_accuracy, test_accuracy]
        }).set_index("Dataset")
        st.bar_chart(comparison, y="Accuracy")

with data_tab:
    section_heading("Dataset explorer", "Filter and inspect the cleaned bank marketing records.")
    f1_col, f2_col = st.columns(2)
    with f1_col:
        selected_jobs = st.multiselect(
            "Filter by job",
            sorted(clean_data["job"].dropna().unique()),
            default=sorted(clean_data["job"].dropna().unique())
        )
    with f2_col:
        selected_outcomes = st.multiselect(
            "Filter by subscription outcome",
            ["Yes", "No"],
            default=["Yes", "No"]
        )
    filtered = clean_data[
        clean_data["job"].isin(selected_jobs) &
        clean_data["subscribed"].isin(selected_outcomes)
    ]
    st.metric("Records matching filters", f"{len(filtered):,}")
    st.dataframe(filtered, use_container_width=True, hide_index=True)
    st.download_button(
        "⬇️ Download filtered data as CSV",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="bank_marketing_filtered.csv",
        mime="text/csv"
    )

st.markdown("---")
st.markdown(
    '<div class="small-note">BankPulse · Built with Streamlit and scikit-learn · '
    'Model: AdaBoostClassifier</div>',
    unsafe_allow_html=True
)
