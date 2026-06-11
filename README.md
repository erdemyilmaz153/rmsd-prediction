# RMSD (Root Mean Squared Deviation) Prediction

## Objective
- Predict RMSD values using physicochemical properties of protein tertiary structure.

## Dataset
- Physicochemical Properties of Protein Tertiary Structure (CASP)

## Models Used
- Linear Regression
- Random Forest

## Evaluation Method
- 5-fold cross-validation
- R² score

## Results
| Model | Mean R² Score |
|---------|---------:|
| Linear Regression | 0.28 |
| Random Forest Regressor | 0.67 |

## Best Result
- Random Forest Regressor achieved the highest mean cross-validation R² score (0.67).

## Limitations
- Possible label noise
- No external validation dataset
- Only two regression models were evaluated