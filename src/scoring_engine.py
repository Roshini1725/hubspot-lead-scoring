"""
scoring_engine.py
-----------------
HubSpot Lead Scoring Engine — D2C E-commerce
Core logic: funnel-stage classification + conversion probability scoring.

Designed around a marketing strategy framework:
  Awareness → Consideration → Purchase Intent

Each lead gets:
  - A funnel stage label
  - A 0–100 lead score
  - A bucket: Hot / Warm / Cold
  - A conversion probability %
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import warnings
warnings.filterwarnings("ignore")


FEATURE_COLS = [
    "Number of Page Views",
    "Time on Site (seconds)",
    "Email Opens",
    "Email Clicks",
    "Cart Add Events",
    "Cart Abandonment Flag",
    "Number of Sessions",
    "Days Since First Touch",
    "Lead Source",
    "Device Type",
]

CATEGORICAL_COLS = ["Lead Source", "Device Type"]
NUMERIC_COLS = [c for c in FEATURE_COLS if c not in CATEGORICAL_COLS]

FUNNEL_ORDER = {"Awareness": 0, "Consideration": 1, "Purchase Intent": 2}
BUCKET_MAP = {
    "Awareness": "Cold",
    "Consideration": "Warm",
    "Purchase Intent": "Hot",
}


class LeadScoringEngine:
    """
    End-to-end lead scoring pipeline for D2C e-commerce brands.

    Workflow:
        1. preprocess()   — encode, scale, engineer features
        2. train()        — fit funnel-stage classifier + conversion model
        3. score()        — score new leads and return enriched DataFrame
    """

    def __init__(self):
        self.funnel_model = GradientBoostingClassifier(
            n_estimators=120, max_depth=4, learning_rate=0.08, random_state=42
        )
        self.conversion_model = LogisticRegression(max_iter=500, random_state=42)
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.funnel_classes_ = None
        self.is_fitted = False


    def preprocess(self, df: pd.DataFrame, fit: bool = True) -> np.ndarray:
        """
        Encode categoricals, scale numerics, add engineered features.
        fit=True during training; fit=False during inference.
        """
        df = df.copy()

        df["email_engagement_rate"] = df["Email Clicks"] / (df["Email Opens"] + 1)
        df["session_depth"] = df["Number of Page Views"] / (df["Number of Sessions"] + 1)
        df["recency_score"] = 1 / (df["Days Since First Touch"] + 1)

        extended_numeric = NUMERIC_COLS + [
            "email_engagement_rate", "session_depth", "recency_score"
        ]


        cat_encoded = []
        for col in CATEGORICAL_COLS:
            if fit:
                le = LabelEncoder()
                encoded = le.fit_transform(df[col].astype(str))
                self.label_encoders[col] = le
            else:
                le = self.label_encoders[col]
                encoded = le.transform(df[col].astype(str))
            cat_encoded.append(encoded.reshape(-1, 1))

        numeric_data = df[extended_numeric].values

        if fit:
            numeric_scaled = self.scaler.fit_transform(numeric_data)
        else:
            numeric_scaled = self.scaler.transform(numeric_data)

        X = np.hstack([numeric_scaled] + cat_encoded)
        return X



    def train(self, df: pd.DataFrame) -> dict:
        """
        Train funnel-stage classifier and conversion probability model.
        Returns evaluation metrics.
        """
        X = self.preprocess(df, fit=True)
        y_funnel = df["Funnel Stage"].values
        y_converted = df["Converted"].values

        X_tr, X_te, yf_tr, yf_te, yc_tr, yc_te = train_test_split(
            X, y_funnel, y_converted, test_size=0.2, random_state=42, stratify=y_funnel
        )

  
        self.funnel_model.fit(X_tr, yf_tr)
        self.funnel_classes_ = self.funnel_model.classes_

        self.conversion_model.fit(X_tr, yc_tr)

        yf_pred = self.funnel_model.predict(X_te)
        yc_pred = self.conversion_model.predict(X_te)

        metrics = {
            "funnel_accuracy": accuracy_score(yf_te, yf_pred),
            "conversion_accuracy": accuracy_score(yc_te, yc_pred),
            "funnel_report": classification_report(yf_te, yf_pred, output_dict=True),
        }

        self.is_fitted = True
        return metrics


    def score(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Score leads. Returns original DataFrame with added columns:
            - Predicted Funnel Stage
            - Lead Bucket (Hot/Warm/Cold)
            - Lead Score (0–100)
            - Conversion Probability (%)
        """
        if not self.is_fitted:
            raise RuntimeError("Call train() before score().")

        X = self.preprocess(df, fit=False)

        funnel_pred = self.funnel_model.predict(X)
        funnel_proba = self.funnel_model.predict_proba(X)

        conv_proba = self.conversion_model.predict_proba(X)[:, 1]

        funnel_numeric = np.array([FUNNEL_ORDER[f] for f in funnel_pred])
        funnel_score_component = (funnel_numeric / 2) * 60          # 0–60
        conversion_score_component = conv_proba * 40                # 0–40
        lead_score = funnel_score_component + conversion_score_component
        lead_score = np.clip(np.round(lead_score).astype(int), 0, 100)

        result = df.copy()
        result["Predicted Funnel Stage"] = funnel_pred
        result["Lead Bucket"] = [BUCKET_MAP[s] for s in funnel_pred]
        result["Lead Score"] = lead_score
        result["Conversion Probability (%)"] = (conv_proba * 100).round(1)

        return result


    def feature_importance(self) -> pd.DataFrame:
        """
        Returns a ranked DataFrame of feature importances from the funnel model.
        Useful for marketing team reporting.
        """
        extended_numeric = NUMERIC_COLS + [
            "email_engagement_rate", "session_depth", "recency_score"
        ]
        feature_names = extended_numeric + CATEGORICAL_COLS

        importances = self.funnel_model.feature_importances_
        fi_df = pd.DataFrame({
            "Feature": feature_names,
            "Importance": importances
        }).sort_values("Importance", ascending=False).reset_index(drop=True)

        return fi_df


if __name__ == "__main__":
    df = pd.read_csv("data/hubspot_crm_export.csv")
    engine = LeadScoringEngine()
    metrics = engine.train(df)
    print(f"Funnel accuracy:     {metrics['funnel_accuracy']:.2%}")
    print(f"Conversion accuracy: {metrics['conversion_accuracy']:.2%}")

    scored = engine.score(df)
    print("\nSample scored leads:")
    print(scored[["Contact ID", "Predicted Funnel Stage", "Lead Bucket",
                   "Lead Score", "Conversion Probability (%)"]].head(10).to_string(index=False))

    print("\nTop features:")
    print(engine.feature_importance().head(8).to_string(index=False))
