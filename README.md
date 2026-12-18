# Cricket Player Performance Prediction (ML)

Predicts a composite **Player Performance Score** for ODI cricketers using data from the 2019 Cricket World Cup, with a regression pipeline built in scikit-learn.

## Dataset
[Cricket World Cup 2019 Players Data](https://www.kaggle.com/datasets/) on Kaggle (six CSVs: `Batsman_Data`, `Bowler_data`, `Ground_Averages`, `ODI_Match_Results`, `ODI_Match_Totals`, `WC_players`).
Download them into a `data/` folder and update the paths in the notebook (it currently reads from `/kaggle/input/...`).

## Pipeline
1. Load and inspect the 6 datasets, remove duplicates, split dates into day/month/year
2. Label-encode categorical columns; impute missing values (`IterativeImputer`)
3. Merge into one master table (batting + bowling + ground averages + match results + player info)
4. Build the target: a weighted composite of normalized batting average, bowling average, batting strike rate and economy rate
5. Fix skew (`PowerTransformer`), remove outliers (z-score < 3), standardize
6. Reduce multicollinearity with PCA (19 components, >95% variance)
7. Compare 7 regressors, tune, and save the final model

## Results

| Model | Train R² | Test R² | CV R² |
|---|---|---|---|
| **Linear Regression** | 80.9 | **76.2** | 84.0 |
| Gradient Boosting | 97.8 | 66.5 | 94.5 |
| Random Forest | 94.7 | 63.6 | 91.5 |
| XGBoost | 100.0 | 60.9 | 91.1 |
| AdaBoost | 79.6 | 58.0 | 85.9 |
| KNN | 68.7 | 55.8 | -4.3 |
| Decision Tree | 100.0 | 39.3 | 79.6 |

Linear Regression was chosen for its smallest train/test gap and lowest error (MAE 0.045).

![PCA](images/pca_explained_variance.png)
![Distributions](images/feature_distributions.png)

Full write-up: **[REPORT.md](REPORT.md)** (data, methodology, results, limitations, future work).

## Limitations
- The target score is computed from columns that are also model inputs (e.g. runs, balls faced, wickets), so the high R² partly reflects the formula being recovered rather than true forecasting.
- Only ~440 rows remain after merging and filtering, and the train/test split is random rather than time-based.

## Run it
```bash
pip install -r requirements.txt
jupyter notebook notebooks/cricket-player-performance-prediction.ipynb
```

## Tech
Python, pandas, NumPy, scikit-learn, XGBoost, statsmodels, seaborn, matplotlib
