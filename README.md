# ***Medical Insurance Cost Prediction***

An end-to-end Machine Learning regression pipeline and interactive web application that predicts individual medical insurance charges based on demographic and lifestyle factors (`age`, `sex`, `bmi`, `children`, `smoker`, `region`).

## Key Highlights
* **Modular ML Pipeline:** Structured into dedicated modules for data ingestion, exploratory data analysis (EDA), preprocessing, logging, and model training (`src/`).
* **Feature Preprocessing & Target Scaling:** Uses a Scikit-Learn `ColumnTransformer` (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`, `OrdinalEncoder`) paired with a `TransformedTargetRegressor` (`np.log1p` / `np.expm1`) to handle right-skewed medical cost distributions.
* **Interactive Web Interface:** Built with **Streamlit** (`streamlit_app.py`) for real-time cost estimation and visual insights.
* **Containerized Deployment:** Includes a production-ready `Dockerfile` for consistent execution across local and cloud environments.

## Project Structure
```text
├── artifacts/
│   ├── data/              # Raw and processed insurance datasets
│   ├── models/            # Saved model artifacts (generated via train_pipeline.py)
│   └── visuals/           # EDA and evaluation plots
├── src/
│   └── insurance_cost_prediction/
│       ├── __init__.py
│       ├── data_ingestion.py
│       ├── data_eda.py
│       ├── model_trainer.py
│       └── logger.py
├── train_pipeline.py      # End-to-end training & evaluation entry point
├── streamlit_app.py       # Interactive Streamlit prediction app
├── requirements.txt       # Python dependencies
└── Dockerfile             # Container setup for deployment
