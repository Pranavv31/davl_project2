# The Precise Pulse – Disease Pattern Identification System

A Streamlit-based Clinical Decision Support System (CDSS) using the **Pima Indians Diabetes Dataset** for:
- **Dashboard** analytics and clinical visualizations
- **PCA-based clustering** to identify disease patterns
- **Risk prediction** using Logistic Regression, PCA+Logistic Regression, and LDA
- **What-if simulation** to explore risk sensitivity
- **Audit logs** for traceability

## Setup

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run

```bash
streamlit run app.py
```

## Notes
- Dataset is loaded from a public CSV mirror at runtime.
- The ML pipeline includes: **zero-to-NaN**, **imputation**, **SMOTE**, **scaling**, and **80/20** train-test split.

