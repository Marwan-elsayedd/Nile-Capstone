# Nile Connect - ML Capstone

Customer churn, monthly-bill prediction and customer segmentation for a telecom company.

## Two approaches, same problems

| | Main approach (steps 01-08) | Alternative approach (`alt_approach.py`) |
|---|---|---|
| Churn | 7 classic models, chosen by F1, tuned with grid/random search | Boosting, neural net, stacking (+ calibration), chosen by EGP saved |
| Threshold | Grid search in cross-validation | Cost-sheet rule: offer if P(churn) > 200/1500 |
| Monthly bill | Linear regression | ElasticNet vs gradient boosting |
| Segments | KMeans / Ward / DBSCAN + PCA | Gaussian Mixture Model (BIC elbow) |

## How to run
```
pip install -r requirements.txt
python run_all.py          # all steps, about 2-3 minutes
python alt_approach.py     # only the alternative approach (needs step 01 to have run)
```
Put `customers.csv`, `usage_behavior.csv`, `service_transactions.csv` in `data/raw/` (already there).

## Layout
- `01_eda.py` ... `08_segments_vs_churn.py` - main pipeline, one step per capstone part
- `alt_approach.py` - alternative modelling approach
- `common.py`, `config.py` - shared helpers and settings
- `outputs/` - main results (figures, tables, saved model); `alt_outputs/` - alternative results
- `report/` - written report and ERD
- Random seed 42 everywhere; the test set is touched once, after the model is chosen.

## Key alternative results (locked test set)
Calibrated stacked ensemble: ROC-AUC 0.920; saves 163,200 EGP at threshold 0.133
(offer to everyone: 114,000 EGP). Bill model R2 0.970 (RMSE 32.1 EGP). GMM finds 5 segments.
