# Deloitte Decision Intelligence Platform

**Carnegie Mellon University · Tepper MSBA · 2026 capstone · Team 4**

An academic decision-support prototype combining an ensemble regression model with generative AI to present ROI estimates, contextual risk signals, and executive explanations for business decisions.

[**Read the full case study and try the interactive walkthrough**](https://sadgee.github.io/deloitte.html) · [Original team repository](https://github.com/MachinelearningexpertQihang/Deloitte-Team-4)

## Results

| Reported capstone metric | Value |
| --- | --- |
| Synthetic business decisions | 120,000 |
| Training / held-out split | 80% / 20% |
| Held-out directional accuracy | 75.2% |
| Ensemble | GBM, XGBoost, LightGBM |

These are reported academic proof-of-concept results, not live-client outcomes or production validation. Benchmarks, confidence heuristics and adjustments are approximate. The public browser walkthrough uses invented scenarios and transparent arithmetic, not the trained models or Claude.

## Business problem

Analysts reviewing marketing, pricing, expansion, research and hiring decisions need a quantitative estimate as well as context: why a prediction changes, what market signals affect it, and what assumptions merit human review. The prototype separates numeric inference from the generative executive explanation.

## Architecture

```mermaid
flowchart LR
    A[React scenario inputs] --> B[FastAPI validation]
    B --> C[ML ensemble]
    B --> D[Claude market-signal extraction]
    D --> E[ROI adjustments and explanation]
    C --> E
    E --> F[Claude executive report]
    F --> G[React result and human review]
    H[S3 model artifact] --> C
```

- **Frontend:** React decision form and output panels for ROI, contextual signals, risk, confidence, benchmark comparison, and an executive narrative.
- **Backend:** FastAPI, Python and serialized ML ensemble; Claude via AWS Bedrock for market signals and report generation.
- **Infrastructure:** AWS S3 and EC2, with IAM-managed credentials.

## Repository structure

```text
backend/
  main.py             # Original API logic, configurable environment
  requirements.txt
  .env.example        # Configuration reference (no credentials)
frontend/
  package.json
  public/index.html
  src/App.js          # Original React interface
  src/index.js
  .env.example
```

The original public source snapshots were reorganized into conventional files; runtime configuration was externalized and the unused API-key input was removed. The original team source and earlier snapshots remain available through Git history and the original team repository.

## Run the original prototype locally (with the required model and AWS access)

**Prerequisites:** Python, Node.js/npm, a trusted compatible serialized model artifact, and authorized AWS credentials/permissions for the Bedrock model. The model and training dataset are not bundled with this repository. Never load an untrusted pickle/joblib artifact. Cloud requests may incur charges.

Backend:

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

# Point to your own trusted, compatible model artifact:
export ROI_MODEL_PATH="/path/to/roi_model.pkl"
export AWS_REGION="us-east-1"
# Alternatively, set ROI_MODEL_BUCKET and ROI_MODEL_KEY for S3.
# Set BEDROCK_MODEL_ID if needed for your environment.
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

In a second terminal, from the repository root:

```bash
cd frontend
npm install
# Optional: cp .env.example .env.local; edit REACT_APP_API_URL as needed.
npm start
```

Open http://localhost:3000. The frontend defaults to the local API at http://localhost:8000. The backend preloads the model at startup; if a model is unavailable, use the public walkthrough instead. The reconstruction has been syntax-checked on the backend, not connected to the original AWS environment or retrained. No promise of end-to-end reproduction without compatible artifacts.

## API

| Route | Purpose |
| --- | --- |
| GET / | Health check |
| POST /predict | Structured decision inputs and optional market news; returns ROI, risk, confidence heuristic, signals, decision logic, breakdown, key factors, benchmark and narrative |

## Limitations

Synthetic training data, illustrative industry benchmarks, heuristic adjustments, and imperfect language-model signal extraction constrain generalizability. Actual decision use requires independent validation and human review. The browser walkthrough intentionally uses no cloud services, API keys or trained models.

## Team

Kyle Chen · **Sadgee Pandey** · Anastasia Raicevic · Ruo Yu Wang

Academic capstone project. Credit is shared by the team. The portfolio presents documented team results; the interactive walkthrough is a separate illustration of the workflow.
