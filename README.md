# Telco Customer Churn Prediction

Predicting which customers are likely to cancel their subscription, using the Telco Customer Churn dataset from Kaggle. Did this as a project to practice the full flow - SQL for the business-side questions, pandas/sklearn for the modeling part, and a small Streamlit app so it's not just a notebook nobody can touch.

Dataset: https://www.kaggle.com/datasets/blastchar/telco-customer-churn (7043 customers)

## Structure

```
data/telco_churn.csv        - the dataset
sql/analysis_queries.sql    - SQL queries for the business questions
src/generate_data.py        - synthetic data generator (same schema, in case you don't have the csv)
src/run_sql_analysis.py     - loads csv into sqlite and runs the queries
src/eda.py                  - plots
src/train_model.py          - training + evaluation
app.py                      - streamlit app
outputs/                    - everything gets dumped here when you run the scripts
```

## Running it

```
pip install -r requirements.txt
python src/run_sql_analysis.py
python src/eda.py
python src/train_model.py
streamlit run app.py
```

If you don't have the actual csv you can run `python src/generate_data.py` first, it'll make a fake one with the same columns and roughly similar patterns (not as clean as real data though).

## SQL part

`sql/analysis_queries.sql` has 8 queries - overall churn rate, churn by contract type, tenure vs churn, revenue lost to churn, internet service type, payment method, top spenders who left, and churn by tenure bucket. Nothing fancy, just GROUP BY / CASE WHEN stuff, but they answer actual questions instead of being SELECT * demos.

Biggest thing that stood out: customers in their first 6 months churn at over 50%, vs under 10% once they pass 4 years. Month-to-month contracts are also way worse than 1/2 year contracts, which makes sense.

## Model

Trained two models - logistic regression and random forest. Random forest ended up slightly better (ROC-AUC ~0.844 vs ~0.841).

churn is imbalanced (~26% churn rate in the real data) so I didn't just look at accuracy - a dumb model that predicts "no churn" for everyone gets like 74% accuracy and catches literally 0 churners, so that number alone doesn't mean anything. Used `class_weight="balanced"` and looked at precision/recall/f1/roc-auc instead.

test set numbers:

| metric | logreg | random forest |
|---|---|---|
| accuracy | 0.74 | 0.76 |
| precision | 0.51 | 0.53 |
| recall | 0.79 | 0.78 |
| roc-auc | 0.841 | 0.844 |

recall matters more here than precision imo - missing a customer who's about to leave is worse than flagging someone who was going to stay anyway, since you can always just... not act on a false positive.

feature importance (random forest) - tenure, contract type, and total/monthly charges are the biggest drivers, followed by fiber optic internet and paying by electronic check. Matches what the SQL queries showed too.

script saves the model + scaler to outputs/churn_model.joblib so the streamlit app can load it without retraining.

## App

Basic streamlit form - fill in a customer's tenure, contract, charges etc and it spits out a churn probability. Can deploy for free on Streamlit Community Cloud if you want a live link for your resume.

## Notes / things I'd improve

- would be good to try XGBoost and compare
- could do hyperparameter tuning instead of just picking reasonable defaults for the random forest
- SQL is SQLite here, real setup would probably be Postgres/BigQuery
- app.py has a bunch of hardcoded defaults for fields not exposed in the UI (like MultipleLines), fine for a demo but wouldn't do that in production
