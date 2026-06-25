# 🎯 HubSpot Lead Scoring Engine

A marketing-strategy-first lead scoring system for D2C e-commerce brands — built on top of HubSpot CRM exports.

The idea came from spending too much time manually reviewing leads in HubSpot and wondering why something rule-based + ML couldn't just do it. This project is the answer to that.

---

## What it does

Takes a HubSpot CRM contact export and automatically:

- Classifies each lead into a **funnel stage** → Awareness · Consideration · Purchase Intent
- Assigns a **Lead Score** (0–100) and a **Hot / Warm / Cold bucket**
- Estimates a **Conversion Probability %** per lead
- Surfaces which **behavioral signals** are actually driving scores

All wrapped in a Streamlit dashboard so non-technical marketing teams can use it directly.

---

## Why funnel-stage scoring?

Most lead scoring tools default to a flat numeric score. That works fine for B2B sales pipelines, but D2C e-commerce is different — customers move through awareness, consideration, and purchase intent in hours, not weeks. Anchoring the scoring logic to funnel stage makes it actionable for campaign targeting, not just sales prioritization.

The scoring formula blends:
- **Funnel position** (60% weight) — where the lead sits in the journey
- **Conversion probability** (40% weight) — statistical likelihood of converting

---

## Framework

```
Awareness          →    Cold leads    →  Top-of-funnel content, social ads
Consideration      →    Warm leads    →  Email nurture, retargeting
Purchase Intent    →    Hot leads     →  Discount triggers, direct outreach
```

---

## Project structure

```
hubspot-lead-scoring/
│
├── data/
│   ├── generate_data.py          # Synthetic HubSpot CRM data generator
│   └── hubspot_crm_export.csv    # 1,500-row demo dataset
│
├── src/
│   └── scoring_engine.py         # Core ML pipeline (preprocessing → train → score)
│
├── app/
│   └── dashboard.py              # Streamlit dashboard
│
├── notebooks/
│   └── eda_and_walkthrough.ipynb # EDA, feature engineering, model evaluation
│
├── requirements.txt
└── README.md
```

---

## Quickstart

```bash
git clone https://github.com/your-username/hubspot-lead-scoring.git
cd hubspot-lead-scoring

pip install -r requirements.txt

# Generate the demo dataset
python data/generate_data.py

# Run the Streamlit dashboard
streamlit run app/dashboard.py
```

Or run the scoring engine directly:

```bash
python src/scoring_engine.py
```

---

## Dataset

The demo dataset (`hubspot_crm_export.csv`) mimics a real HubSpot CRM export with 1,500 D2C e-commerce contacts. Fields include:

| Field | Description |
|-------|-------------|
| Contact ID | HubSpot-style contact identifier (HS-xxxxx) |
| Lead Source | Organic Search, Paid Search, Social Media, etc. |
| Number of Page Views | Total pages viewed across all sessions |
| Time on Site (seconds) | Cumulative session duration |
| Email Opens / Clicks | Engagement with email campaigns |
| Cart Add Events | Number of add-to-cart interactions |
| Cart Abandonment Flag | 1 if cart was abandoned without purchase |
| Funnel Stage | Awareness / Consideration / Purchase Intent |
| Converted | 1 if the contact made a purchase |

---

## Model details

| Component | Approach |
|-----------|----------|
| Funnel classifier | Gradient Boosting (GBClassifier) |
| Conversion model | Logistic Regression |
| Preprocessing | StandardScaler + LabelEncoder |
| Engineered features | email engagement rate, session depth, recency score |

Funnel accuracy on held-out test set: **~93%**  
Conversion accuracy: **~80%**

The funnel classifier is the primary model — conversion probability is a secondary signal layered on top.

---

## Dashboard

Upload any HubSpot-format CSV and the app will:

1. Train on the uploaded data
2. Score all contacts
3. Display KPI cards, funnel chart, bucket distribution, source breakdown
4. Let you filter by score threshold, bucket, and funnel stage
5. Export scored results as CSV

![Dashboard preview — dark mode marketing dashboard with funnel chart, KPI cards, lead table]

---

## Inputs & outputs

**Input:** HubSpot CRM export CSV (upload via dashboard or pass to `scoring_engine.py`)

**Output columns added:**

| Column | Description |
|--------|-------------|
| Predicted Funnel Stage | Awareness / Consideration / Purchase Intent |
| Lead Bucket | Hot / Warm / Cold |
| Lead Score | 0–100 composite score |
| Conversion Probability (%) | Estimated likelihood of purchase |

---

## Extending this

A few directions this could go:

- **HubSpot API integration** — pull contacts directly instead of CSV export
- **Time-series scoring** — track how a lead's score changes week over week
- **Segment-level analysis** — score by product category or campaign cohort
- **CRM write-back** — push scores back to HubSpot contact properties via API

---

## Stack

- Python 3.10+
- scikit-learn (modeling)
- pandas / numpy (data processing)
- Streamlit (dashboard)
- Plotly (charts)

---

## License

MIT
