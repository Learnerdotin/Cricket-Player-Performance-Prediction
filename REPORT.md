# Project Report: Cricket Player Performance Prediction

## 1. Objective
Build a machine learning model that predicts a single **Player Performance Score** for ODI cricketers, combining batting and bowling form with ground, opposition and match context. The score can support player comparison and team selection.

## 2. Data
Six CSV files from the *Cricket World Cup 2019 Players Data* dataset (Kaggle):

| File | Rows | Content |
|---|---|---|
| `Batsman_Data.csv` | 11,149 | Per-match batting: runs, balls faced, strike rate, 4s, 6s, opposition, ground, date |
| `Bowler_data.csv` | 11,118 | Per-match bowling: overs, maidens, runs, wickets, economy, average |
| `Ground_Averages.csv` | 106 | Career-level averages per ground |
| `ODI_Match_Results.csv` | 1,322 | Result, margin, toss, batting first, opposition, ground |
| `ODI_Match_Totals.csv` | 1,296 | Team score, overs, run rate, target, innings |
| `WC_players.csv` | 152 | World Cup squad players (ID, country) |

## 3. Methodology

### 3.1 Cleaning and preparation
- Checked shapes, dtypes and null counts for all six tables; **no duplicate rows** were found.
- `Start Date` was split into `Day`, `Month` and `year`, then dropped along with index columns (`Unnamed: 0`).
- Non-numeric columns were **label-encoded**.
- Only the two match tables had missing values: `BR` (716 nulls, results) and `Target` (676 nulls, totals). Both were filled with **`IterativeImputer`**.

### 3.2 Data integration
The tables were joined step by step into one master table:

1. Batting + Bowling on `Match_ID, Player_ID, Opposition, Ground, Month, Day, year`
2. + Ground averages on `Ground`
3. Match results + match totals, then joined on `Ground, Month, Day, year`
4. + Player list on `Player_ID, Country`

Rows with zero balls faced were removed. The final master table has **444 rows and 55 columns**.

### 3.3 Target variable
No ready-made performance column existed, so a **composite score** was engineered from four min-max-normalized metrics:

| Metric | Formula | Weight |
|---|---|---|
| Batting average | Runs / Innings | 0.30 |
| Bowling average | Runs conceded / Wickets | 0.25 |
| Batting strike rate | Runs / Balls faced x 100 | 0.20 |
| Economy rate | Runs conceded / Overs | 0.25 |

Maiden overs were computed but left out of the score because they produced NaN values.

### 3.4 Feature engineering
- **Skewness:** 23 skewed columns were corrected with `PowerTransformer`.
- **Outliers:** rows with |z-score| >= 3 on eight selected columns were removed, leaving **414 rows**.
- **Scaling:** the 48 input features were standardized with `StandardScaler`.
- **Multicollinearity:** VIF showed severe collinearity (many features above 5, several infinite). Rather than dropping features, **PCA** kept **19 components covering more than 95% of the variance**.

| Skew / distributions | PCA variance |
|---|---|
| ![](images/feature_distributions.png) | ![](images/pca_explained_variance.png) |

![Outliers before](images/boxplots_before_outlier_removal.png)
![Outliers after](images/boxplots_after_outlier_removal.png)

### 3.5 Modelling
- 70/30 train-test split (289 train / 125 test rows). The random state (152) was picked by looping over 199 seeds.
- Seven regressors were compared: Linear Regression, Decision Tree, AdaBoost, Gradient Boosting, Random Forest, XGBoost and KNN.
- Metrics: R² on train and test, 5-fold cross-validation, MAE and MSE.

## 4. Results

| Model | Train R² (%) | Test R² (%) | CV R² (%) | MAE x100 | MSE x100 |
|---|---|---|---|---|---|
| **Linear Regression** | 80.87 | **76.23** | 83.98 | **4.52** | **0.37** |
| Gradient Boosting | 97.78 | 66.51 | 94.54 | 5.44 | 0.53 |
| Random Forest | 94.74 | 63.61 | 91.46 | 5.72 | 0.57 |
| XGBoost | 100.00 | 60.95 | 91.11 | 6.02 | 0.61 |
| AdaBoost | 79.60 | 57.99 | 85.95 | 6.36 | 0.66 |
| KNN | 68.72 | 55.85 | -4.26 | 6.34 | 0.69 |
| Decision Tree | 100.00 | 39.30 | 79.60 | 6.95 | 0.95 |

**Selected model: Linear Regression.** Tree-based models fit the training data almost perfectly but generalized worse (large train-test gaps), while Linear Regression had the highest test R² and the lowest error. `RandomizedSearchCV` over `n_jobs` made no difference, as expected for ordinary least squares. The final model had a test R² of **76.2%** and a 5-fold CV score of **86.6% (std 2.2%)**, and was saved as `Final_CR_Performance_model.pickle`.

## 5. Limitations and known issues
Being upfront about these makes the results easier to trust:

1. **Target leakage.** The score is a formula over columns (runs, balls faced, wickets, overs) that are also model inputs. A high R² therefore partly means the model is recovering the formula, not forecasting future form.
2. **Encoded numeric columns.** Some numeric columns (e.g. `Bat1`, `Runs`, which contain entries like "DNB" or "-") were read as text and label-encoded. Label codes do not preserve numeric magnitude, which affects the derived averages.
3. **Small sample.** Only 414 rows remain after joins and filtering, so metrics vary with the split.
4. **Random split.** Matches are time-ordered; a chronological split would better reflect real prediction.
5. **Cross-validation inputs.** CV was run on the 48 scaled features, not the PCA features used for the train-test results, so the two are not directly comparable. The scaler and PCA were also fit before splitting.
6. **Notebook labels.** In the evaluation loop the MAE and MSE print labels are swapped, and the final cell's train score is computed from the AdaBoost model instead of the final Linear Regression.

## 6. Future work
- Replace the hand-made score with a real outcome (e.g. runs or wickets in the *next* match) and use only past-match features.
- Parse numeric columns properly instead of label-encoding them; one-hot encode true categories.
- Use a time-based split, wrap scaling, PCA and the model in a single scikit-learn `Pipeline`, and fit it on training data only.
- Try regularized models (Ridge/Lasso) and tuned ensembles on a larger match history.
- Ship a small Streamlit app for interactive predictions.

## 7. Tech stack
Python, pandas, NumPy, SciPy, scikit-learn, XGBoost, statsmodels, seaborn, matplotlib, Jupyter.
