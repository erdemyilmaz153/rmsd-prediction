# RMSD (Root Mean Squared Deviation) Prediction

## Objective
- Estimate the quality of predicted protein structures (decoys) by predicting each decoy's RMSD from the true structure using physicochemical features calculated from the decoy alone.

## Dataset
- Rana, P. (2013). Physicochemical Properties of Protein Tertiary Structure [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5QW3H.
- License: CC BY 4.0
- Included in this repo as `CASP.csv`.

## Models Used
- Linear Regression
- Random Forest

## Evaluation Method
- Shuffled (main) and Unshuffled (kept for comparison) 5-fold Cross-Validation
- R² score

## Model Comparison
| Model | Mean R² - Unshuffled | Mean R² - Shuffled | Std - Shuffled | 
|---------|---------|---------|---------:|
| Linear Regression | 0.281 | 0.282 | 0.010 |
| Random Forest | 0.671 | 0.668 | 0.008 | 

## Results
- R² = 0 means always predicting the mean RMSD.
- Random Forest achieved a mean R² score of approximately 0.67 and Linear Regression achieved approximately 0.28.
- Cross-validation folds of both models have a standard deviation of 0.01 (stable across the folds).
- Random Forest is likely better at recognizing protein-specific patterns, so part of its advantage may come from recognizing proteins. The gap is probably real, but its size may be overstated.

## Key Limitation
Decoys of the same protein likely appear in both training and test folds, so R² is probably optimistic for new proteins.

## Limitations
1. Decoy limitation: since dataset doesn't contain target IDs, decoys can't be grouped by protein so decoys for the same protein end up in both training and test folds. Also, size-related features (e.g. total surface area) may let the model partly recognize proteins it has already seen. Thus, R² is probably optimistic for decoys of new proteins.
2. No external validation dataset. A meaningful external validation can come from decoys of a later CASP round that are guaranteed to be new proteins.

## Revision Notes

**December 2026.**

- The task reframed as quality assessment;
- Shuffled KFold added, with the unshuffled comparison;
- Fold standard deviations reported;
- The decoy limitation added;
- 'Possible label noise' removed, because RMSD is calculated;
- 'requirements.txt' added.

## How to Run
- `pip install -r requirements.txt`
- Run casp_protein_structure_prediction.py