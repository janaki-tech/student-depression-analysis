"""Train the depression-detection pipeline and save it to ./models.

Run:  python train_model.py
This is the script version of Student_Depression_Detection.ipynb.
"""
import json

import joblib
import numpy as np
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import utils


def build_pipeline() -> ImbPipeline:
    numerical_transformer = ImbPipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_transformer = ImbPipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(drop="first", handle_unknown="ignore")),
    ])
    preprocessor = ColumnTransformer(transformers=[
        ("num", numerical_transformer, utils.NUMERICAL_COLS),
        ("cat", categorical_transformer, utils.CATEGORICAL_COLS),
    ])
    return ImbPipeline(steps=[
        ("preprocessor", preprocessor),
        ("smote", SMOTE(sampling_strategy="auto", k_neighbors=5, random_state=42)),
        ("classifier", LogisticRegression()),
    ])


def train(save: bool = True):
    df = utils.load_data()
    X = df[utils.FEATURE_COLS]
    y = df[utils.TARGET]

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=42)

    pipeline = build_pipeline()
    pipeline.fit(X_tr, y_tr)

    y_pr = pipeline.predict(X_te)
    classes = list(pipeline.classes_)
    pos_idx = classes.index(utils.POSITIVE_LABEL)
    y_proba = pipeline.predict_proba(X_te)[:, pos_idx]

    # Logistic-regression coefficients mapped back to readable feature names
    names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    names = [n.split("__", 1)[-1] for n in names]
    coefs = pipeline.named_steps["classifier"].coef_[0]
    if pos_idx == 0:  # binary LR coefficients describe classes_[1]
        coefs = -coefs

    metrics = {
        "classes": classes,
        "n_train": int(len(X_tr)),
        "n_test": int(len(X_te)),
        "report": classification_report(y_te, y_pr, output_dict=True),
        # rows = actual, columns = predicted, in `classes` order
        "confusion_matrix": confusion_matrix(y_te, y_pr, labels=classes).tolist(),
        "roc_auc": float(roc_auc_score(y_te == utils.POSITIVE_LABEL, y_proba)),
        "coefficients": dict(zip(names, map(float, coefs))),
    }

    if save:
        utils.MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipeline, utils.MODEL_PATH)
        utils.METRICS_PATH.write_text(json.dumps(metrics, indent=2))
        print(f"Saved model   -> {utils.MODEL_PATH}")
        print(f"Saved metrics -> {utils.METRICS_PATH}")

    print(classification_report(y_te, y_pr))
    return pipeline, metrics


if __name__ == "__main__":
    train()
