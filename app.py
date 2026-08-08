"""
Cart Intent — Storefront Prototype
MLOps Term Project | Michael Cui | EN.635.603.82

This app loads the trained model directly. The REST API (api.py) is a separate
service that exposes the same model programmatically.
"""

import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="ApexAuto Tires", page_icon="🛞", layout="wide")
THRESHOLD = 0.50


@st.cache_resource
def load_model():
    return joblib.load("cart_intent_model.joblib")


model = load_model()

# Five real sessions from the dataset, ordered by predicted purchase probability
# (97% -> 3%). Using verified sessions keeps the demo smooth and honest.
PERSONAS = {
    "Ready to buy": {"Administrative": 4, "Administrative_Duration": 61.63, "Informational": 0, "Informational_Duration": 0.0, "ProductRelated": 33, "ProductRelated_Duration": 1804.01, "BounceRates": 0.0, "ExitRates": 0.00502, "PageValues": 41.65, "SpecialDay": 0.0, "Month": "Nov", "OperatingSystems": 2, "Browser": 2, "Region": 2, "TrafficType": 2, "VisitorType": "Returning_Visitor", "Weekend": False},
    "Engaged": {"Administrative": 3, "Administrative_Duration": 66.33, "Informational": 0, "Informational_Duration": 0.0, "ProductRelated": 12, "ProductRelated_Duration": 368.68, "BounceRates": 0.04, "ExitRates": 0.08444, "PageValues": 21.24, "SpecialDay": 0.0, "Month": "Nov", "OperatingSystems": 2, "Browser": 2, "Region": 1, "TrafficType": 2, "VisitorType": "Returning_Visitor", "Weekend": False},
    "Browsing": {"Administrative": 7, "Administrative_Duration": 360.75, "Informational": 0, "Informational_Duration": 0.0, "ProductRelated": 264, "ProductRelated_Duration": 10497.15, "BounceRates": 0.00295, "ExitRates": 0.01283, "PageValues": 8.83, "SpecialDay": 0.0, "Month": "Nov", "OperatingSystems": 2, "Browser": 2, "Region": 3, "TrafficType": 2, "VisitorType": "Returning_Visitor", "Weekend": False},
    "Hesitating": {"Administrative": 2, "Administrative_Duration": 31.5, "Informational": 0, "Informational_Duration": 0.0, "ProductRelated": 27, "ProductRelated_Duration": 811.86, "BounceRates": 0.0, "ExitRates": 0.01587, "PageValues": 0.0, "SpecialDay": 0.0, "Month": "Nov", "OperatingSystems": 1, "Browser": 1, "Region": 4, "TrafficType": 8, "VisitorType": "Returning_Visitor", "Weekend": True},
    "About to leave": {"Administrative": 0, "Administrative_Duration": 0.0, "Informational": 0, "Informational_Duration": 0.0, "ProductRelated": 14, "ProductRelated_Duration": 276.35, "BounceRates": 0.0, "ExitRates": 0.00714, "PageValues": 0.0, "SpecialDay": 0.0, "Month": "June", "OperatingSystems": 1, "Browser": 1, "Region": 1, "TrafficType": 2, "VisitorType": "Returning_Visitor", "Weekend": False},
}
ORDER = ["About to leave", "Hesitating", "Browsing", "Engaged", "Ready to buy"]

st.markdown("""
<style>
.product-box { background:#0f172a; border:1px solid #1e293b; border-radius:16px;
    padding:44px; text-align:center; font-size:120px; line-height:1; }
.price { font-size:34px; font-weight:700; color:#101828; }
.strike { color:#98a2b3; text-decoration:line-through; font-size:22px; font-weight:500; }
.brand { letter-spacing:3px; color:#667085; font-size:13px; font-weight:600; }
.spec { color:#475467; font-size:14px; }
.intervene { background:linear-gradient(90deg,#fff4e6,#ffe8cc); border:1px solid #ffa94d;
    border-radius:14px; padding:20px 24px; margin-top:8px; }
.intervene h3 { margin:0 0 4px 0; color:#b54708; }
.intervene p { margin:0; color:#7a4100; }
</style>
""", unsafe_allow_html=True)

st.sidebar.header("🎛 Live shopper")
st.sidebar.caption(
    "Each setting is a real session from the dataset. In production these "
    "signals stream live from the site. Slide to change the current shopper.")
level = st.sidebar.select_slider("Shopper engagement", options=ORDER, value="Engaged")
session = PERSONAS[level]

prob = float(model.predict_proba(pd.DataFrame([session]))[0, 1])
at_risk = prob < THRESHOLD

st.markdown("<span class='brand'>APEXAUTO TIRE CO.</span>", unsafe_allow_html=True)
st.title("Michelin Defender T+H — 225/65R17")

left, right = st.columns([1, 1], gap="large")
with left:
    st.markdown("<div class='product-box'>🛞</div>", unsafe_allow_html=True)
with right:
    st.write("⭐⭐⭐⭐⭐  (1,204 reviews)")
    if at_risk:
        st.markdown("<span class='strike'>$196.00</span> &nbsp; "
                    "<span class='price'>$166.60</span> <span class='spec'>/ tire</span>",
                    unsafe_allow_html=True)
    else:
        st.markdown("<span class='price'>$196.00</span> <span class='spec'>/ tire</span>",
                    unsafe_allow_html=True)
    st.markdown("<p class='spec'>80,000-mile treadwear warranty · All-season · "
                "Free installation at 1,200+ locations</p>", unsafe_allow_html=True)
    st.button("Add 4 to cart", type="primary", use_container_width=True)
    st.button("Book installation", use_container_width=True)
    if at_risk:
        st.markdown(
            "<div class='intervene'><h3>⏳ Wait — save $30 per tire</h3>"
            "<p>Order your set of 4 in the next 10 minutes and we'll take 15% off "
            "plus free installation. Use code <b>ROLL15</b>.</p></div>",
            unsafe_allow_html=True)

with st.expander("🔎 Behind the scenes: what the model sees"):
    c1, c2 = st.columns(2)
    c1.metric("Purchase probability", f"{prob:.1%}")
    c2.metric("Decision", "Intervene" if at_risk else "No action")
    st.progress(prob)
    st.caption(
        f"When the predicted purchase probability falls below the {THRESHOLD:.0%} "
        f"threshold, the store treats the session as at-risk and surfaces the "
        f"offer above. The model is a trained XGBoost pipeline; this page loads "
        f"it directly, while the REST API serves the same model to other systems.")