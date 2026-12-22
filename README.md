# Deloitte Decision Intelligence Platform

**Hybrid machine learning + generative AI | CMU Tepper MSBA capstone | 2026**

A team-built academic proof of concept exploring how quantitative ROI predictions and readable explanations can support business decision review. The architecture keeps numerical prediction logic separate from language-model narrative generation, so model outputs and assumptions can be reviewed by a human analyst.

## Results and scope

- **75.2% directional accuracy** on a held-out split of **120,000 synthetic business decisions** (80/20 split), as reported in the capstone documentation.
- Ensemble approach using gradient boosting, XGBoost and LightGBM; contextual market-signal extraction and executive narratives using Claude through AWS Bedrock.
- Interactive frontend presents ROI estimates, risk, confidence, signal breakdowns and benchmarks.

These figures are proof-of-concept measurements, not real client outcomes, guaranteed investment results or production validation. Benchmark estimates and post-prediction adjustments are illustrative.

## Architecture

```mermaid
flowchart LR
    A[React decision form] --> B[FastAPI validation]
    B --> C[ML ensemble]
    B --> D[Bedrock text signal extraction]
    C --> E[Deterministic adjustments]
    D --> E
    E --> F[Risk and explanation package]
    F --> G[Executive narrative]
    G --> H[Human review]
```

The ML model computes quantitative outputs; the language model extracts text signals and interprets the result. AWS S3 supplies the authorized serialized model artifacts at runtime.

## Review the implementation

| Component | Source snapshot |
| --- | --- |
| FastAPI inference, dependencies and request validation | [Backend](Backend) |
| React dependency manifest | [Frontend](Frontend) |
| React decision form, visualization and output panels | [frontendsrc](frontendsrc) |

The public repository is an **export of source snapshots**, rather than a self-contained application. The `Backend` file begins with a dependency list followed by Python source; `Frontend` contains a package manifest, and `frontendsrc` contains React source. The original project used a conventional FastAPI backend and React frontend layout. The model artifacts, original data, and deployed AWS environment are not included.

## Reproduction notes

To reproduce this proof of concept in an authorized environment, separate the dependency list from the Python source, reconstruct the React project from its manifest and source, configure the API endpoint, and supply a trusted compatible model artifact and authorized AWS Bedrock access. Use standard AWS credential management or approved IAM roles rather than hard-coded secrets, and confirm the scope of the original capstone's data and IP permissions. This repository cleanup did not deploy the application or independently verify the original model results.

## API and limitations

- `GET /` — health check
- `POST /predict` — structured decision inputs plus optional market news; returns prediction, risk, confidence, recommendation and explanation fields.

Synthetic training data, empirical adjustment weights and imperfect LLM signal extraction limit generalizability. The system is an academic decision-support prototype; every real decision requires independent validation and human review.

## Contributors and intellectual property

CMU Tepper capstone, sponsored by Deloitte: **Kyle Chen, Sadgee Pandey, Anastasia Raicevic, and Ruo Yu Wang**. The existing capstone documentation notes EPA/NDA and IP obligations. This repository is presented as an academic project; confirm applicable permissions before any commercial use, deployment or redistribution.
