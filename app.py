
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import os
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="SENTINEL AI",
    page_icon="🚨",
    layout="wide"
)

BASE = os.path.dirname(os.path.abspath(__file__))

def load_file(filename):
    return os.path.join(BASE, filename)

# Load saved project files
model = joblib.load(load_file("best_model.joblib"))
vectorizer = joblib.load(load_file("tfidf_vectorizer.joblib"))

with open(load_file("results.json")) as f:
    results = json.load(f)

cases = pd.read_csv(load_file("ranked_cases.csv"))
alerts = pd.read_csv(load_file("simulated_alerts.csv"))
simulation = pd.read_csv(load_file("simulation_cases.csv"))

# Prediction function
def predict_message(message):
    cleaned = message.lower()
    import re
    cleaned = re.sub(r"http\S+|www\S+", "", cleaned)
    cleaned = re.sub(r"\brt\b", "", cleaned)
    cleaned = re.sub(r"@\w+", "", cleaned)
    cleaned = cleaned.replace("#", "")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    vector = vectorizer.transform([cleaned])
    prediction = model.predict(vector)[0]
    probabilities = model.predict_proba(vector)[0]

    classes = list(model.classes_)

    p_high = float(probabilities[classes.index("High")])
    p_medium = float(probabilities[classes.index("Medium")])
    p_low = float(probabilities[classes.index("Low")])

    score = 100 * p_high + 50 * p_medium

    return prediction, p_high, p_medium, p_low, score

# Header
st.title("🚨 SENTINEL AI")
st.caption("AI-powered disaster distress message prioritization")
st.info(
    "Academic demonstration only. Predictions are not verified "
    "emergency assessments. Alerts and locations are simulated."
)

# Dashboard tabs
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Model Training",
    "📍 Ranked Cases",
    "🚨 Alerts",
    "⚖️ AI vs First-Come"
])

# TAB 1: MODEL TRAINING
with tab1:

    st.header("Model Performance")

    st.subheader("Selected Model")
    st.success(results["best_model"])

    rows = []

    for name, data in results["models"].items():
        rows.append({
            "Model": name,
            "Accuracy": round(data["accuracy"], 4),
            "Macro F1": round(data["macro_f1"], 4),
            "High Precision": round(data["report"]["High"]["precision"], 4),
            "High Recall": round(data["report"]["High"]["recall"], 4),
            "High F1": round(data["report"]["High"]["f1-score"], 4)
        })

    st.dataframe(pd.DataFrame(rows), use_container_width=True)

    st.subheader("Confusion Matrix")

    st.image(
        load_file("confusion_matrix.png"),
        use_container_width=True
    )

    st.subheader("Selected Model: Classification Report")

    best_report = results["models"][results["best_model"]]["report"]

    report_df = pd.DataFrame({
        label: {
            "Precision": best_report[label]["precision"],
            "Recall": best_report[label]["recall"],
            "F1-score": best_report[label]["f1-score"]
        }
        for label in ["High", "Medium", "Low"]
    }).T

    st.dataframe(report_df, use_container_width=True)


# TAB 2: RANKED CASES
with tab2:

    st.header("AI-Ranked Disaster Messages")

    st.write(
        "Cases are sorted by predicted priority score, "
        "from highest to lowest."
    )

    display_cases = cases.head(200).copy()

    def color_priority(row):
        color = {
            "High": "background-color: #ffcaca",
            "Medium": "background-color: #ffe2ad",
            "Low": "background-color: #c9efcf"
        }.get(row["predicted_priority"], "")

        return [color] * len(row)

    display_columns = [
        "tweet_text",
        "predicted_priority",
        "priority_score",
        "p_high",
        "p_medium"
    ]

    st.dataframe(
        display_cases[display_columns].style.apply(
            color_priority, axis=1
        ).format({
            "priority_score": "{:.2f}",
            "p_high": "{:.3f}",
            "p_medium": "{:.3f}"
        }),
        use_container_width=True,
        height=400
    )

    st.subheader("Simulated Locations")

    st.warning(
        "These are randomly generated demonstration coordinates "
        "around Houston, not actual tweet or incident locations."
    )

    st.map(
        display_cases[["latitude", "longitude"]]
    )


# TAB 3: SIMULATED ALERTS
with tab3:

    st.header("Rescue Team Alert Log")

    st.warning(
        "All alerts below are simulated. No messages are sent "
        "to real rescue teams."
    )

    for _, alert in alerts.iterrows():

        priority = alert["priority"]

        if priority == "High":
            st.error(
                f"🚨 {priority} PRIORITY | "
                f"Case #{int(alert['case_id'])}"
            )
        elif priority == "Medium":
            st.warning(
                f"⚠️ {priority} PRIORITY | "
                f"Case #{int(alert['case_id'])}"
            )
        else:
            st.success(
                f"ℹ️ {priority} PRIORITY | "
                f"Case #{int(alert['case_id'])}"
            )

        st.write("Assigned Team:", alert["assigned_team"])
        st.write("Score:", alert["score"])
        st.write("Message:", alert["message"])
        st.caption("Status: SIMULATED")
        st.divider()


# TAB 4: AI VS FIRST-COME-FIRST-SERVED
with tab4:

    st.header("AI vs First-Come-First-Served")

    st.write(
        "Compare how many truly High-labelled cases each method "
        "reaches within its first K responses."
    )

    k = st.slider(
        "Number of responses (K)",
        min_value=10,
        max_value=200,
        value=50,
        step=10
    )

    fcfs_high = (
        (simulation.nsmallest(k, "fcfs_rank")["priority"] == "High")
        .sum()
    )

    ai_high = (
        (simulation.nsmallest(k, "ai_rank")["priority"] == "High")
        .sum()
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Responses (K)", k)
    col2.metric("FCFS High cases", int(fcfs_high))
    col3.metric(
        "AI High cases",
        int(ai_high),
        delta=int(ai_high - fcfs_high)
    )

    comparison = pd.DataFrame({
        "Method": ["First-Come-First-Served", "AI Prioritization"],
        "High cases reached": [fcfs_high, ai_high]
    })

    st.bar_chart(
        comparison.set_index("Method")
    )

    st.subheader("Try a New Disaster Message")

    message = st.text_area(
        "Enter a disaster distress message:",
        placeholder="Example: Several people are trapped after an earthquake."
    )

    if st.button("Predict Priority", type="primary"):

        if message.strip():

            prediction, ph, pm, pl, score = predict_message(message)

            if prediction == "High":
                st.error(f"Predicted Priority: {prediction}")
            elif prediction == "Medium":
                st.warning(f"Predicted Priority: {prediction}")
            else:
                st.success(f"Predicted Priority: {prediction}")

            st.metric("Priority Score", f"{score:.2f}/100")

            st.subheader("Predicted Probabilities")

            probability_df = pd.DataFrame({
                "Priority": ["High", "Medium", "Low"],
                "Probability": [ph, pm, pl]
            })

            st.bar_chart(
                probability_df.set_index("Priority")
            )

            st.caption(
                "These are model confidence estimates, not "
                "verified measures of real-world emergency severity."
            )

        else:
            st.warning("Please enter a message first.")

st.divider()
st.caption(
    "SENTINEL AI | Student Academic Project | "
    "HumAID dataset | Simulated demonstration"
)
