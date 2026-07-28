import pandas as pd
import numpy as np
import streamlit as st

from scipy.stats import vonmises
from sklearn.ensemble import IsolationForest

# ======================================================
# PAGE CONFIG
# ======================================================

st.set_page_config(
    page_title="Lloyds Fraud Detection Engine",
    layout="wide"
)

st.title("🏦 Lloyds Fraud Detection Engine")
st.markdown(
    "Von Mises Temporal Detection + Isolation Forest Anomaly Detection"
)

# ======================================================
# LOAD DATA
# ======================================================

df = pd.read_csv(
    "lloyds_transaction_dataset.csv"
)

df["timestamp"] = pd.to_datetime(
    df["timestamp"]
)

# ======================================================
# TEMPORAL FEATURES
# ======================================================

df["hour"] = df["timestamp"].dt.hour

df["hour_angle"] = (
    2 * np.pi * df["hour"] / 24
)

# ======================================================
# VON MISES
# ======================================================

kappa, loc, scale = vonmises.fit(
    df["hour_angle"],
    fscale=1
)

df["temporal_density"] = vonmises.pdf(
    df["hour_angle"],
    kappa,
    loc
)

df["temporal_score"] = -np.log(
    df["temporal_density"] + 1e-10
)

# ======================================================
# FEATURE ENGINEERING
# ======================================================

df["rolling_mean"] = (
    df["transaction_amount"]
    .rolling(24)
    .mean()
)

df["rolling_std"] = (
    df["transaction_amount"]
    .rolling(24)
    .std()
)

df.dropna(inplace=True)

# ======================================================
# ISOLATION FOREST
# ======================================================

X = df[
    [
        "transaction_amount",
        "rolling_mean",
        "rolling_std",
        "temporal_score"
    ]
]

# contamination = st.sidebar.selectbox(
#     "Contamination",
#     [0.05, 0.02, 0.01],
#     index=0
# )

model = IsolationForest(
    contamination=0.005,
    random_state=42
)

df["anomaly"] = model.fit_predict(X)

# ======================================================
# COMPOSITE FRAUD RISK
# ======================================================

df["if_score"] = model.decision_function(X)

df["if_risk"] = (
    df["if_score"].max()
    - df["if_score"]
)

df["if_risk"] = (
    100
    * (
        df["if_risk"]
        - df["if_risk"].min()
    )
    / (
        df["if_risk"].max()
        - df["if_risk"].min()
        + 1e-9
    )
)

# Amount Risk

df["amount_risk"] = np.select(
    [
        df["transaction_amount"] > 25000,
        df["transaction_amount"] > 10000,
        df["transaction_amount"] > 5000
    ],
    [
        100,
        75,
        50
    ],
    default=10
)

# Time Risk

df["time_risk"] = np.where(
    df["hour"].between(0, 4),
    100,
    np.where(
        df["hour"].between(5, 7),
        50,
        10
    )
)

# Merchant Risk

df["merchant_risk"] = np.select(
    [
        df["merchant_category"] == "Crypto",
        df["merchant_category"] == "International Transfer",
        df["merchant_category"] == "Luxury Goods"
    ],
    [
        100,
        80,
        70
    ],
    default=10
)

# Final Risk Score

df["risk_score"] = (
    0.30 * df["amount_risk"]
    + 0.20 * df["time_risk"]
    + 0.10 * df["merchant_risk"]
    + 0.40 * df["if_risk"]
)

df["risk_score"] = (
    df["risk_score"]
    .round(2)
)

# Risk Bands

df["risk_band"] = np.select(
    [
        df["risk_score"] >= 80,
        df["risk_score"] >= 60,
        df["risk_score"] >= 40
    ],
    [
        "HIGH",
        "MEDIUM",
        "LOW"
    ],
    default="MINIMAL"
)

# ======================================================
# LIVE FRAUD CHECKER
# ======================================================


st.sidebar.header(
    "🔍 Live Fraud Checker"
)

input_hour = st.sidebar.slider(
    "Transaction Hour",
    0,
    23,
    12
)

input_amount = st.sidebar.number_input(
    "Transaction Amount (£)",
    value=500.0,
    step=100.0
)

if st.sidebar.button(
    "Check Transaction"
):

    # Amount Risk

    if input_amount > 25000:
        amount_risk = 100
    elif input_amount > 10000:
        amount_risk = 75
    elif input_amount > 5000:
        amount_risk = 50
    else:
        amount_risk = 10

    # Time Risk

    if input_hour <= 4:
        time_risk = 100
    elif input_hour <= 7:
        time_risk = 50
    else:
        time_risk = 10

    # Merchant Risk
    # For demo we'll use a default value

    merchant_risk = 10

    # Isolation Forest Risk

    # Create temporal score for the input transaction

    input_angle = (
        2 * np.pi * input_hour / 24
    )

    input_density = vonmises.pdf(
        input_angle,
        kappa,
        loc
    )

    input_temporal_score = -np.log(
        input_density + 1e-10
    )

    # Generate rolling features for the new transaction

    input_rolling_mean = df[
        "transaction_amount"
    ].mean()

    input_rolling_std = df[
        "transaction_amount"
    ].std()

    # Create feature vector compatible with Isolation Forest

    sample = pd.DataFrame(
        [[
            input_amount,
            input_rolling_mean,
            input_rolling_std,
            input_temporal_score
        ]],
        columns=[
            "transaction_amount",
            "rolling_mean",
            "rolling_std",
            "temporal_score"
        ]
    )
    sample_if_score = model.decision_function(
        sample
    )[0]

    sample_if_risk = (
        df["if_score"].max()
        - sample_if_score
    )

    sample_if_risk = (
        100
        * (
            sample_if_risk
            - (
                df["if_score"].max()
                - df["if_score"].max()
            )
        )
        /
        (
            (
                df["if_score"].max()
                - df["if_score"].min()
            )
            + 1e-9
        )
    )

    sample_if_risk = max(
        0,
        min(
            sample_if_risk,
            100
        )
    )

    # Final Risk Score

    final_risk = (
        0.30 * amount_risk
        + 0.20 * time_risk
        + 0.10 * merchant_risk
        + 0.40 * sample_if_risk
    )

    final_risk = round(
        final_risk,
        2
    )
    st.subheader(
        "🧪 Transaction Assessment"
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Amount",
        f"£{input_amount:,.2f}"
    )

    c2.metric(
        "Hour",
        f"{input_hour}:00"
    )

    c3.metric(
        "Fraud Risk",
        f"{final_risk}%"
    )

    if final_risk >= 70:

        st.error(
            "🚨 HIGH RISK TRANSACTION"
        )

    elif final_risk >= 40:

        st.warning(
            "⚠ MEDIUM RISK TRANSACTION"
        )

    else:

        st.success(
            "✅ LOW RISK TRANSACTION"
        )

# ======================================================
# DASHBOARD
# ======================================================

high_risk = df[
    df["risk_band"] == "HIGH"
]

medium_risk = df[
    df["risk_band"] == "MEDIUM"
]

st.subheader(
    "🚨 Fraud Risk Dashboard"
)

k1, k2, k3, k4 = st.columns(4)

k1.metric(
    "High Risk Transactions",
    len(high_risk)
)

k2.metric(
    "Medium Risk Transactions",
    len(medium_risk)
)

k3.metric(
    "Average Risk Score",
    f"{df['risk_score'].mean():.1f}"
)

k4.metric(
    "Transactions Analysed",
    len(df)
)

# ======================================================
# TOP RISK TRANSACTIONS
# ======================================================

top_frauds = (
    df.sort_values(
        "risk_score",
        ascending=False
    )
    .head(20)
)

st.subheader(
    "🏆 Top High-Risk Transactions"
)

st.dataframe(
    top_frauds[
        [
            "timestamp",
            "customer_id",
            "transaction_amount",
            "merchant_category",
            "risk_score",
            "risk_band"
        ]
    ],
    use_container_width=True
)

# ======================================================
# RISK DISTRIBUTION
# ======================================================

st.subheader(
    "📊 Risk Distribution"
)

risk_counts = (
    df["risk_band"]
    .value_counts()
)

st.bar_chart(
    risk_counts
)

# ======================================================
# TRANSACTION TREND
# ======================================================

st.subheader(
    "💳 Transaction Amount Trend"
)

st.line_chart(
    df.set_index("timestamp")[
        "transaction_amount"
    ]
)

# ======================================================
# FLAGGED HIGH RISK
# ======================================================

st.subheader(
    "🚨 High-Risk Transactions"
)

st.dataframe(
    high_risk[
        [
            "timestamp",
            "customer_id",
            "transaction_amount",
            "merchant_category",
            "risk_score"
        ]
    ],
    use_container_width=True
)