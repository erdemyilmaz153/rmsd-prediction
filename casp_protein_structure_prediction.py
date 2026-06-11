'''
RMSD (Root Mean Squared Deviation) Prediction

Dataset:
Physicochemical Properties of Protein Tertiary Structure (CASP)

Objective:
Predict RMSD values using physicochemical properties of protein tertiary structure.

Models:
- Linear Regression
- Random Forest

Evaluation:
5-fold cross-validation
R² score

Best Result:
Random Forest achieved a mean R² score of approximately 0.67.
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
from sklearn.model_selection import cross_val_score


# 1. Problem definition

# Predicting RMSD (Root Mean Squared Deviation) from physicochemical properties of protein tertiary structure.


# 2. Data loading

df = pd.read_csv('CASP.csv')


# 3. Basic exploration

print(df.shape) # (45730, 10)

print(df.isnull().sum()) # no missing value in whole dataset


# 4. Preprocessing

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

# Cross-validation is used to estimate model performance across different data splits.

results = pd.DataFrame({
    "Model": ["Linear Regression", "Random Forest"],
    "Mean R2": [scores_lr.mean(), scores_rf.mean()]
})

print(results)

results.plot(
    x="Model",
    y="Mean R2",
    kind="bar"
)

plt.show()


# 7. Conclusion

# The relationship between predictors and RMSD is likely non-linear, allowing Random Forest to outperform Linear
# Regression substantially.


# 8. Limitations

# Possible label noise
# No external validation dataset
# Only two regression models were evaluated

