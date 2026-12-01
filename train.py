
import os
import re
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from datasets import load_dataset
from huggingface_hub import hf_hub_url

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# ------------------------------------------------
# 1. CONFIGURATION
# ------------------------------------------------

OUTPUT = os.path.dirname(os.path.abspath(__file__))
os.makedirs(OUTPUT, exist_ok=True)

print("=" * 60)
print("           SENTINEL AI - MODEL TRAINING")
print("=" * 60)

# ------------------------------------------------
# 2. DOWNLOAD REAL HUMAID DATASET
# ------------------------------------------------

print("\nDownloading HumAID dataset...")

base_files = {}

for split in ["train", "validation", "test"]:
    base_files[split] = hf_hub_url(
        repo_id="QCRI/HumAID-all",
        filename=f"data/{split}-00000-of-00001.parquet",
        repo_type="dataset"
    )

dataset = load_dataset(
    "parquet",
    data_files=base_files
)

# Convert splits to DataFrames
train_df = dataset["train"].to_pandas()
dev_df = dataset["validation"].to_pandas()
test_df = dataset["test"].to_pandas()

# ------------------------------------------------
# 3. INSPECT ORIGINAL LABELS
# ------------------------------------------------

print("\nOriginal HumAID class distribution:")

print(
    train_df["class_label"]
    .value_counts()
    .to_string()
)

# ------------------------------------------------
# 4. MAP HUMANITARIAN LABELS TO PRIORITY
# ------------------------------------------------

priority_mapping = {
    "injured_or_dead_people": "High",
    "missing_or_found_people": "High",
    "requests_or_urgent_needs": "High",

    "displaced_people_and_evacuations": "Medium",
    "infrastructure_and_utility_damage": "Medium",

    "caution_and_advice": "Low",
    "rescue_volunteering_or_donation_effort": "Low",
    "sympathy_and_support": "Low",
    "other_relevant_information": "Low",
    "not_humanitarian": "Low",
    "dont_know_cant_judge": "Low"
}

all_labels = set(train_df["class_label"].unique())
all_labels |= set(dev_df["class_label"].unique())
all_labels |= set(test_df["class_label"].unique())

unmapped = all_labels - set(priority_mapping.keys())

if unmapped:
    raise ValueError(f"Unmapped categories: {unmapped}")

for frame in [train_df, dev_df, test_df]:
    frame["priority"] = frame["class_label"].map(
        priority_mapping
    )

print("\nPriority distribution in training data:")
print(train_df["priority"].value_counts())

# ------------------------------------------------
# 5. CLEAN TEXT
# ------------------------------------------------

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"\brt\b", "", text)
    text = re.sub(r"@\w+", "", text)
    text = text.replace("#", "")
    text = re.sub(r"\s+", " ", text).strip()
    return text

for frame in [train_df, dev_df, test_df]:
    frame["cleaned_text"] = frame["tweet_text"].apply(
        clean_text
    )

# ------------------------------------------------
# 6. PREPARE FEATURES AND LABELS
# ------------------------------------------------

X_train = train_df["cleaned_text"]
y_train = train_df["priority"]

X_dev = dev_df["cleaned_text"]
y_dev = dev_df["priority"]

X_test = test_df["cleaned_text"]
y_test = test_df["priority"]

# ------------------------------------------------
# 7. TF-IDF VECTORIZATION
# ------------------------------------------------

print("\nCreating TF-IDF features...")

tfidf = TfidfVectorizer(
    ngram_range=(1, 2),
    max_features=50000
)

X_train_tfidf = tfidf.fit_transform(X_train)
X_dev_tfidf = tfidf.transform(X_dev)
X_test_tfidf = tfidf.transform(X_test)

print("TF-IDF features:", X_train_tfidf.shape[1])

# ------------------------------------------------
# 8. TRAIN TWO MACHINE LEARNING MODELS
# ------------------------------------------------

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    ),

    "Complement Naive Bayes": ComplementNB()
}

validation_results = {}

for name, model in models.items():

    print(f"\nTraining {name}...")

    model.fit(X_train_tfidf, y_train)

    predictions = model.predict(X_dev_tfidf)

    macro_f1 = f1_score(
        y_dev,
        predictions,
        labels=["High", "Medium", "Low"],
        average="macro"
    )

    high_recall = classification_report(
        y_dev,
        predictions,
        labels=["High", "Medium", "Low"],
        output_dict=True,
        zero_division=0
    )["High"]["recall"]

    validation_results[name] = {
        "model": model,
        "macro_f1": macro_f1,
        "high_recall": high_recall
    }

    print("Validation Macro-F1:", round(macro_f1, 4))
    print("Validation High Recall:", round(high_recall, 4))

# Select using validation Macro-F1
best_model_name = max(
    validation_results,
    key=lambda name: validation_results[name]["macro_f1"]
)

best_model = validation_results[best_model_name]["model"]

print("\nSelected model:", best_model_name)

# ------------------------------------------------
# 9. TEST SET EVALUATION
# ------------------------------------------------

print("\nEvaluating selected model on test data...")

test_predictions = best_model.predict(X_test_tfidf)

test_probabilities = best_model.predict_proba(
    X_test_tfidf
)

labels = ["High", "Medium", "Low"]

report = classification_report(
    y_test,
    test_predictions,
    labels=labels,
    output_dict=True,
    zero_division=0
)

accuracy = accuracy_score(y_test, test_predictions)

macro_f1 = f1_score(
    y_test,
    test_predictions,
    labels=labels,
    average="macro"
)

print("\nTest Accuracy:", round(accuracy, 4))
print("Test Macro-F1:", round(macro_f1, 4))
print("High Recall:", round(report["High"]["recall"], 4))

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        test_predictions,
        labels=labels,
        zero_division=0
    )
)

# ------------------------------------------------
# 10. SAVE CONFUSION MATRIX
# ------------------------------------------------

cm = confusion_matrix(
    y_test,
    test_predictions,
    labels=labels
)

fig, ax = plt.subplots(figsize=(7, 6))

ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=labels
).plot(
    ax=ax,
    cmap="Blues",
    colorbar=False
)

plt.title("SENTINEL AI - Confusion Matrix")
plt.tight_layout()

plt.savefig(
    f"{OUTPUT}/confusion_matrix.png",
    dpi=200
)

plt.close()

# ------------------------------------------------
# 11. CALCULATE PRIORITY SCORES
# ------------------------------------------------

class_names = list(best_model.classes_)

p_high = test_probabilities[
    :, class_names.index("High")
]

p_medium = test_probabilities[
    :, class_names.index("Medium")
]

p_low = test_probabilities[
    :, class_names.index("Low")
]

scores = 100 * p_high + 50 * p_medium

ranked_cases = pd.DataFrame({
    "tweet_text": test_df["tweet_text"].values,
    "priority": y_test.values,
    "predicted_priority": test_predictions,
    "p_high": p_high,
    "p_medium": p_medium,
    "p_low": p_low,
    "priority_score": scores
})

ranked_cases = ranked_cases.sort_values(
    "priority_score",
    ascending=False
).reset_index(drop=True)

# Simulated coordinates around Houston
rng = np.random.default_rng(42)

ranked_cases["latitude"] = (
    29.7604 + rng.uniform(-0.08, 0.08, len(ranked_cases))
)

ranked_cases["longitude"] = (
    -95.3698 + rng.uniform(-0.08, 0.08, len(ranked_cases))
)

ranked_cases.to_csv(
    f"{OUTPUT}/ranked_cases.csv",
    index=False
)

print("\nTop 10 ranked cases:")
print(
    ranked_cases[
        ["tweet_text", "predicted_priority", "priority_score"]
    ].head(10).to_string(index=False)
)

# ------------------------------------------------
# 12. AI VS FIRST-COME-FIRST-SERVED SIMULATION
# ------------------------------------------------

simulation = ranked_cases.copy().reset_index(drop=True)

simulation["case_id"] = np.arange(len(simulation))

fcfs_order = rng.permutation(len(simulation))

fcfs_positions = np.empty(len(simulation), dtype=int)
fcfs_positions[fcfs_order] = np.arange(len(simulation))

ai_order = np.argsort(
    -simulation["priority_score"].to_numpy()
)

ai_positions = np.empty(len(simulation), dtype=int)
ai_positions[ai_order] = np.arange(len(simulation))

simulation["fcfs_rank"] = fcfs_positions
simulation["ai_rank"] = ai_positions

simulation.to_csv(
    f"{OUTPUT}/simulation_cases.csv",
    index=False
)

comparison = []

for k in [50, 100, 200]:

    fcfs_count = (
        simulation.nsmallest(k, "fcfs_rank")["priority"] == "High"
    ).sum()

    ai_count = (
        simulation.nsmallest(k, "ai_rank")["priority"] == "High"
    ).sum()

    comparison.append({
        "Responses": k,
        "FCFS High Cases": int(fcfs_count),
        "AI High Cases": int(ai_count)
    })

comparison_df = pd.DataFrame(comparison)

comparison_df.to_csv(
    f"{OUTPUT}/ai_vs_fcfs_results.csv",
    index=False
)

print("\nAI vs FCFS:")
print(comparison_df.to_string(index=False))

# ------------------------------------------------
# 13. SIMULATED ALERTS
# ------------------------------------------------

top_10 = ranked_cases.head(10)

alerts = []

for i, row in top_10.iterrows():

    alerts.append({
        "case_id": i + 1,
        "assigned_team": (
            "Team A" if i % 2 == 0 else "Team B"
        ),
        "priority": row["predicted_priority"],
        "score": round(row["priority_score"], 2),
        "message": row["tweet_text"],
        "alert_status": "SIMULATED"
    })

alerts_df = pd.DataFrame(alerts)

alerts_df.to_csv(
    f"{OUTPUT}/simulated_alerts.csv",
    index=False
)

# ------------------------------------------------
# 14. SAVE TRAINED MODEL AND VECTORIZER
# ------------------------------------------------

joblib.dump(
    best_model,
    f"{OUTPUT}/best_model.joblib"
)

joblib.dump(
    tfidf,
    f"{OUTPUT}/tfidf_vectorizer.joblib"
)

# ------------------------------------------------
# 15. SAVE RESULTS JSON
# ------------------------------------------------

results = {
    "best_model": best_model_name,
    "models": {},
    "test_accuracy": float(accuracy),
    "test_macro_f1": float(macro_f1),
    "test_report": report,
    "priority_score_formula": "100 * P(High) + 50 * P(Medium)"
}

for name, item in validation_results.items():

    results["models"][name] = {
        "accuracy": float(accuracy_score(
            y_test,
            item["model"].predict(X_test_tfidf)
        )),
        "macro_f1": float(f1_score(
            y_test,
            item["model"].predict(X_test_tfidf),
            labels=labels,
            average="macro"
        )),
        "report": classification_report(
            y_test,
            item["model"].predict(X_test_tfidf),
            labels=labels,
            output_dict=True,
            zero_division=0
        )
    }

with open(f"{OUTPUT}/results.json", "w") as f:
    json.dump(results, f, indent=4)

print("\n" + "=" * 60)
print("SENTINEL AI TRAINING COMPLETED!")
print("=" * 60)

print("\nFiles saved in:", OUTPUT)

for filename in sorted(os.listdir(OUTPUT)):
    print("-", filename)

print("\nIMPORTANT: Use these actual test metrics in your report.")
