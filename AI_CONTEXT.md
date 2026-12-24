# AI_CONTEXT — Press Freedom Analysis ML
- **Stack:** Python, scikit-learn, XGBoost, Streamlit (`app.py`).
- **Pipeline:** `eda.py` → `preprocessing.py` → `train.py` → `evaluate.py` → `predictor.py` → `app.py`.
- **ML Rule:** De-biased — never re-add leaking columns (`Global Score`, `Position 2022`, `Position 2021`, `Position_Change`). Uses 14 exogenous indicators only.
- **Test:** `.\.venv\Scripts\python.exe -m pytest -q` (11 pass; includes anti-leakage tests).
- **Deploy:** `Dockerfile` (Streamlit) + GitHub Actions CI (`master`).
