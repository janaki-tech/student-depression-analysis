# Student Depression Detection - Streamlit App

Interactive app built from `Student_Depression_Detection.ipynb`: a logistic-regression
pipeline (imputation, scaling, one-hot encoding, SMOTE) that predicts whether a student
is likely to have depression from survey answers.

> Student ML project, not a medical or diagnostic tool.

## Project structure

```
student_depression_app/
├── app.py                 # Streamlit UI (Predict / Data Explorer / Model Performance)
├── train_model.py         # Trains the pipeline, saves model + metrics to models/
├── utils.py               # Paths, column lists, helpers
├── requirements.txt
├── data/
│   └── Student_Depression_Dataset.csv
├── models/                # Created by train_model.py (pkl + metrics.json)
└── .streamlit/config.toml # Theme
```

## Run it

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt

python train_model.py           # optional: the app trains automatically on first run
streamlit run app.py
```

## What the app does

- **Predict**: enter a student's details, get the prediction, probability, risk level and a
  chart of which features pushed the result up or down.
- **Data Explorer**: dataset overview and any feature plotted against depression.
- **Model Performance**: accuracy, precision, recall, ROC AUC, confusion matrix and the
  most influential features, all read from `models/metrics.json`.

## Notes

- Retrain after changing the data or model by running `python train_model.py`.
- The pipeline expects the 12 original feature columns (see `FEATURE_COLS` in `utils.py`).
- Deploying on Streamlit Community Cloud: push this folder to GitHub, point to `app.py`.
