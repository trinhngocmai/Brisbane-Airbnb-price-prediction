# Predicting Airbnb Nightly Prices in Brisbane

Predicting the nightly price of Brisbane Airbnb listings from property, location, host and availability details, using Python, scikit-learn and XGBoost.

*Started as a university group project (BUSA3020, Macquarie University); rebuilt and extended solo.*

## Results

The best model, tuned XGBoost, reaches a **19.9% cross-validated MAPE** (median error 14.7%), compared with 25.9% for a Ridge baseline.

| Model | CV MAPE (5-fold) |
|---|---|
| **XGBoost (tuned)** | **19.94%** |
| Stacking (Random Forest + AdaBoost) | 20.69% |
| Random Forest | 21.27% |
| Ridge | 25.91% |
| AdaBoost | 29.36% |

## What I did

- **Found and removed target leakage.** The original version used estimated annual revenue and a derived "implied price" (revenue ÷ booked nights), which is effectively the nightly price. That produced a 6.8% error that was not real. Without them, the honest error is around 20–22%.
- **Moved all preprocessing into a scikit-learn Pipeline**, so imputation, PCA, encoding, capping and scaling are fitted inside each cross-validation fold.
- **Engineered location and amenity features:** haversine distance to the Brisbane CBD, out-of-fold target encoding for all 132 suburbs, and flags for pool, free parking, hot tub, air conditioning, waterfront and gym.
- **Added and tuned XGBoost** with a randomised search, keeping Ridge, Random Forest, AdaBoost and stacking as baselines.
- **Explained the model** with an out-of-fold error breakdown, permutation importance and SHAP values.

## Key findings

- **Main price drivers:** room type (entire home vs room), property size (guests, bedrooms) and location (distance to the CBD, suburb). A pool adds about 5%.
- **Where the model struggles:** listings above $500 (32% error) or below $100 (28.5%) a night. Mid-range listings ($150–300) are predicted best, at about 15%.
- Permutation importance and SHAP agree on the main drivers.

![SHAP summary](images/shap_summary.png)

## How to run

1. **Data:** from the [BUSA3020 & BUSA8001 Kaggle competition](https://www.kaggle.com/competitions/asba-predictive-analytics-competition-s-1-2026) (downloading may require joining the competition). The data is not included in this repository; place `train.csv` and `test.csv` in the repository folder (CSV files are git-ignored).
2. **Environment:** Python 3.12 with pandas, NumPy, scikit-learn (1.3 or later, for `TargetEncoder`), XGBoost, matplotlib and seaborn. Developed with pandas 3.0, scikit-learn 1.9 and XGBoost 3.2.
3. **Run** `brisbane-airbnb-price-prediction.ipynb` top to bottom. The `RUN_TUNING` setting at the top controls run time:
   - `RUN_TUNING = False` (default): reuses the saved best hyperparameters, about 5 minutes.
   - `RUN_TUNING = True`: re-runs the Random Forest and XGBoost searches, about 22 minutes.

   The notebook writes test-set predictions to `submission_best.csv` and `submission_improved.csv`.

## Repository structure

```
├── brisbane-airbnb-price-prediction.ipynb   # full analysis: EDA, preparation, modelling, explanation
├── images/
│   └── shap_summary.png                     # chart used in this README
└── README.md
```
