'''
RMSD (Root Mean Squared Deviation) Prediction

Dataset:
Physicochemical Properties of Protein Tertiary Structure (CASP)

Objective:
Estimate the quality of predicted protein structures (decoys) by predicting each decoy's RMSD from the true structure
using physicochemical features calculated from the decoy alone.

Models:
- Linear Regression
- Random Forest

Evaluation:
- Shuffled (main) and Unshuffled (kept for comparison) 5-fold cross-validation
- R² score

Results:
Random Forest achieved a mean R² score of approximately 0.67 and Linear Regression achieved approximately 0.28; folds
of both models have a standard deviation of 0.01.

Key Limitation:
Decoy limitation: since dataset doesn't contain target IDs, decoys can't be grouped by protein so decoys for the
same protein end up in both training and test folds. Also, size-related features (e.g. total surface area) may let the
model partly recognize proteins it has already seen. Thus, R² is probably optimistic for decoys of new proteins.
'''

import pandas as pd
import matplotlib.pyplot as plt
pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', None)
pd.set_option('display.max_colwidth', None)
pd.set_option('display.width', None)
pd.set_option('display.expand_frame_repr', False)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score, KFold


# 1. Problem definition

# Estimating the quality of predicted protein structures (decoys): predicting each decoy's RMSD from the true
# structure using physicochemical features calculated from the decoy alone.


# 2. Data loading

df = pd.read_csv('CASP.csv')


# 3. Basic exploration

print(df.shape) # (45730, 10)

print(df.isnull().sum()) # no missing value in whole dataset


# 4. Preprocessing

df = df.rename(columns={
    'F1': 'Total surface area',
    'F2': 'Non polar exposed area',
    'F3': 'Fractional area of exposed non polar residue',
    'F4': 'Fractional area of exposed non polar part of residue',
    'F5': 'Molecular mass weighted exposed area',
    'F6': 'Average deviation from standard exposed area of residue',
    'F7': 'Euclidian distance',
    'F8': 'Secondary structure penalty',
    'F9': 'Spacial Distribution constraints (N,K Value)'
})

y = df['RMSD']
X = df.drop('RMSD', axis=1)


# 5. Multiple models

# Linear Regression
pipeline_lr = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LinearRegression())
])

# Random Forest Regressor
rf_model = RandomForestRegressor(
    random_state=42
)

# Linear Regression models linear relationships, while Random Forest can capture non-linear patterns.


# 6. Evaluation

# 6.1. Unshuffled 5-fold CV (kept for comparison)

scores_lr = cross_val_score(
    pipeline_lr,
    X,
    y,
    cv=5,
    scoring="r2"
)

scores_rf = cross_val_score(
    rf_model,
    X,
    y,
    cv=5,
    scoring="r2"
)

print("Linear Regression:", scores_lr.mean()) # 0.28
print("Random Forest:", scores_rf.mean()) # 0.67


# 6.2. Shuffled 5-fold CV (main)

cv = KFold(
    shuffle=True,
    n_splits=5,
    random_state=42
)

scores_lr_shuffled = cross_val_score(pipeline_lr, X, y, cv=cv, scoring='r2')
scores_rf_shuffled = cross_val_score(rf_model, X, y, cv=cv, scoring='r2')

print(f"Std for Linear Regression (Shuffled): {scores_lr_shuffled.std()}")
print(f"Std for Random Forest Regressor (Shuffled): {scores_rf_shuffled.std()}")

# Cross-validation is used to estimate model performance across different data splits.

# Results table

results = pd.DataFrame({
    "Model": ["Linear Regression", "Random Forest"],
    "Mean R² - Unshuffled": [scores_lr.mean(), scores_rf.mean()],
    "Mean R² - Shuffled": [scores_lr_shuffled.mean(), scores_rf_shuffled.mean()],
    "Std - Shuffled": [scores_lr_shuffled.std(), scores_rf_shuffled.std()]
})

print(results)

# Comparison of models on a plot

results.plot(
    x="Model",
    y="Mean R² - Shuffled",
    kind="bar"
)
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()


# 7. Conclusion

# With 5-fold cross-validation, Linear Regression model got 0.28 mean R² and Random Forest got 0.67. After using
# shuffled 5-fold cross-validation, means for the models stayed almost the same. The scores are stable across folds
# with standard deviation of ~0.01. Because of having no target IDs for the decoys, R² scores are likely optimistic.
# Random Forest is likely better at recognizing protein-specific patterns than Linear Regression, so part of its
# advantage may come from recognizing proteins. The gap is probably real, but its size may be overstated.


# 8. Limitations

# 1. Decoy limitation: since dataset doesn't contain target IDs, decoys can't be grouped by protein so decoys for the
# same protein end up in both training and test folds. Also, size-related features (e.g. total surface area) may let
# the model partly recognize proteins it has already seen. Thus, R² is probably optimistic for decoys of new proteins.
# 2. No external validation dataset. A meaningful external validation can come from decoys of a later CASP round that
# are guaranteed to be new proteins.


