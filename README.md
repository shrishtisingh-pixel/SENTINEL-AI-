
# SENTINEL AI
## AI-Powered Disaster Distress Message Prioritization

### 1. Project Overview

SENTINEL AI is a machine-learning-based academic
demonstration that classifies disaster-related messages
into three priority levels:

- High
- Medium
- Low

It ranks messages using predicted probabilities to help
illustrate how urgent messages could be surfaced first.

### 2. Dataset

Dataset: HumAID

Source:
https://crisisnlp.qcri.org/humaid_dataset.html

Hugging Face:
QCRI/HumAID-all

Research paper:
Alam et al., "HumAID: Human-Annotated Disaster
Incidents Data from Twitter", ICWSM 2021.

License: CC BY-NC-SA 4.0.
Follow the dataset license and attribution requirements.

### 3. Priority Mapping

High:
- Injured or dead people
- Missing or found people
- Requests or urgent needs

Medium:
- Displaced people and evacuations
- Infrastructure and utility damage

Low:
- Caution and advice
- Rescue volunteering or donation effort
- Sympathy and support
- Other relevant information
- Not humanitarian
- Don't know / can't judge

This mapping is our own academic design assumption,
not an official HumAID priority label.

### 4. Machine Learning

Models:
- TF-IDF + Logistic Regression
- TF-IDF + Complement Naive Bayes

Evaluation:
- Accuracy
- Macro F1-score
- Per-class precision and recall
- High-priority recall
- Confusion matrix

The validation split is used for model selection.
The test split is used for final evaluation.

### 5. Priority Score

Priority score is calculated as:

Score = 100 * P(High) + 50 * P(Medium)

Messages are ranked from highest to lowest score.

### 6. Installation

Install Python 3.10 or newer.

Open a terminal in the SENTINEL AI project folder.

Install dependencies:

pip install -r requirements.txt

### 7. Train the Model

Run:

python train.py

This downloads the HumAID dataset, trains the
models, evaluates them and saves the outputs.

Internet access is required for the initial dataset download.

### 8. Run the Dashboard

Run:

streamlit run app.py

Open the local URL shown in the terminal.

### 9. Dashboard Modules

1. Model Training
2. Ranked Cases
3. Simulated Alerts
4. AI vs First-Come-First-Served

### 10. Limitations

- Tweets are not verified SOS messages.
- Priority labels are derived from our own category mapping.
- The dataset contains English-language messages.
- Tweets do not provide actual incident coordinates.
- Map locations are randomly simulated around Houston.
- Alerts are simulated; nothing is sent to real rescue teams.
- FCFS arrival order is simulated, not historical response data.
- Predictions must not replace human emergency assessment.

### 11. Academic and Safety Disclaimer

SENTINEL AI is an educational prototype.
It is not an operational emergency dispatch system.
Human verification is necessary before any real-world
emergency response decision.
