# Streamlit Community Cloud deployment

## Repository preparation

1. Push the complete project to a public GitHub repository.
2. Confirm `app.py`, `requirements.txt`, the `src/` package and the committed `outputs/` directory are present. The public dashboard generates the deterministic 8,000-row synthetic dataset in memory when the raw CSV is absent.
3. Confirm the GitHub Actions workflow passes.

## Deploy

1. Open https://share.streamlit.io/.
2. Sign in using GitHub and authorise access to the project repository.
3. Select **Create app**.
4. Choose the repository, `main` branch and `app.py` as the main file path.
5. Select Python 3.11 or newer.
6. Deploy the app.

The dashboard reads the committed analysis artefacts and compressed test predictions. It generates the same 8,000-row synthetic dataset in memory (seed 42) when the raw CSV is absent. It does not need secrets or external model API keys.

## Public demo safeguards

The application is a public portfolio demonstration. It has no authentication or persistent private storage. Do not add an upload control for real customer records or deploy confidential datasets to this public app. Keep the dataset synthetic. If the analysis is regenerated, commit the corresponding outputs and compressed test predictions so the dashboard remains reproducible.
