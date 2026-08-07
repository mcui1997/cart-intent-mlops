"""
Cart Intent — Purchase Prediction Demo
MLOps Term Project | Michael Cui | EN.635.603.82

A simple web app that loads the trained XGBoost pipeline and scores example
shopping sessions, returning a purchase probability and an at-risk flag that
would trigger an abandonment intervention.
"""

import streamlit as st
import pandas as pd
import joblib

# ----------------------------------------------------------------------
# Load the trained pipeline once and cache it
# ----------------------------------------------------------------------
@st.cache_resource
def load_model():
    return joblib.load("cart_intent_model.joblib")

model = load_model()

# Decision threshold: sessions scoring below this are treated as at-risk
THRESHOLD = 0.50

# ----------------------------------------------------------------------
# Three real sessions pulled from the dataset, with known outcomes
# ----------------------------------------------------------------------
PRESETS = {
    "High-intent shopper": {
        "Administrative": 0, "Administrative_Duration": 0.0,
        "Informational": 0, "Informational_Duration": 0.0,
        "ProductRelated": 5, "ProductRelated_Duration": 883.6,
        "BounceRates": 0.0, "ExitRates": 0.0, "PageValues": 125.89,
        "SpecialDay": 0.0, "Month": "Nov", "OperatingSystems": 2,
        "Browser": 2, "Region": 4, "TrafficType": 2,
        "VisitorType": "Returning_Visitor", "Weekend": True,
    },
    "Likely to drop": {
        "Administrative": 0, "Administrative_Duration": 0.0,
        "Informational": 0, "Informational_Duration": 0.0,
        "ProductRelated": 7, "ProductRelated_Duration": 34.0,
        "BounceRates": 0.1143, "ExitRates": 0.1429, "PageValues": 0.0,
        "SpecialDay": 0.8, "Month": "May", "OperatingSystems": 2,
        "Browser": 6, "Region": 6, "TrafficType": 13,
        "VisitorType": "Returning_Visitor", "Weekend": False,
    },
    "Borderline session": {
        "Administrative": 9, "Administrative_Duration": 159.72,
        "Informational": 1, "Informational_Duration": 20.0,
        "ProductRelated": 39, "ProductRelated_Duration": 1721.87,
        "BounceRates": 0.0097, "ExitRates": 0.0191, "PageValues": 16.42,
        "SpecialDay": 0.0, "Month": "May", "OperatingSystems": 1,
        "Browser": 1, "Region": 1, "TrafficType": 13,
        "VisitorType": "Returning_Visitor", "Weekend": False,
    },
}

# The three signals worth showing the audience for each session
KEY_SIGNALS = ["PageValues", "ProductRelated_Duration", "ExitRates",
               "BounceRates", "VisitorType", "Month"]

# ----------------------------------------------------------------------
# Page
# ----------------------------------------------------------------------
st.set_page_config(page_title="Cart Intent Demo", page_icon="🛒", layout="centered")

st.title("🛒 Cart Intent: Purchase Prediction")
st.caption(
    "MLOps Term Project — Michael Cui. This service loads a trained XGBoost "
    "model and scores a shopping session in real time, returning the "
    "probability the session ends in a purchase and whether it should trigger "
    "an abandonment intervention."
)

st.subheader("1. Pick an example session")
choice = st.radio(
    "Each option is a real session drawn from the dataset:",
    list(PRESETS.keys()),
    horizontal=True,
)

session = PRESETS[choice]

st.subheader("2. Session signals")
signal_view = {k: session[k] for k in KEY_SIGNALS}
st.table(pd.DataFrame(signal_view, index=["value"]).T)

# ----------------------------------------------------------------------
# Predict
# ----------------------------------------------------------------------
st.subheader("3. Prediction")
if st.button("Score this session", type="primary"):
    X = pd.DataFrame([session])
    prob = float(model.predict_proba(X)[0, 1])

    col1, col2 = st.columns(2)
    col1.metric("Purchase probability", f"{prob:.1%}")
    at_risk = prob < THRESHOLD
    col2.metric("Decision", "Intervene" if at_risk else "No action")

    st.progress(prob)

    if at_risk:
        st.error(
            f"⚠️ At-risk session (probability {prob:.1%} is below the "
            f"{THRESHOLD:.0%} threshold). This is where the platform would "
            f"send a reminder, discount, or free-shipping offer."
        )
    else:
        st.success(
            f"✅ High-intent session (probability {prob:.1%} is at or above "
            f"the {THRESHOLD:.0%} threshold). No intervention needed — this "
            f"shopper is likely to convert on their own."
        )

st.divider()
st.caption(
    "Model: XGBoost pipeline (preprocessing + classifier) trained on the "
    "Online Shoppers Purchasing Intention dataset. Threshold is adjustable to "
    "trade precision against recall."
)
