"""
alt_approach.py - the SAME Nile Connect problems, solved with DIFFERENT methods.

Original project                      ->  This alternative
-------------------------------------------------------------------------------------------
Churn: 7 classic models, pick by F1   ->  Boosting / neural net / stacking, pick by EGP saved
Threshold: grid-searched in CV        ->  Closed-form rule from the cost sheet (p > 200/1500)
Probabilities: raw                    ->  Isotonic-calibrated probabilities
Bill: OLS linear regression           ->  ElasticNet vs Gradient Boosting (log target)
Segments: KMeans / Ward / DBSCAN      ->  Gaussian Mixture Model, k from BIC elbow (soft clusters)
Segment vs churn: crosstab            ->  Mean churn risk per segment from the final model
Run:  python alt_approach.py     (needs the files made by 01_eda.py in data/clean/)
"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.ensemble import (HistGradientBoostingClassifier, ExtraTreesClassifier,
                              RandomForestClassifier, StackingClassifier,
                              HistGradientBoostingRegressor)
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression, ElasticNetCV
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline
from sklearn.compose import TransformedTargetRegressor
from sklearn.model_selection import cross_val_predict, train_test_split
from sklearn.metrics import (roc_auc_score, average_precision_score, brier_score_loss,
                             r2_score, mean_absolute_error, silhouette_score)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

from config import CLEAN_DIR, RANDOM_STATE, LOSS_EGP, OFFER_EGP
from common import churn_split, preprocessor, stratified_cv, money, load_clean_customers, NUM_COLS, CAT_COLS

OUT = Path(__file__).resolve().parent / "alt_outputs"
OUT.mkdir(exist_ok=True)
RS = RANDOM_STATE
CUT = OFFER_EGP / LOSS_EGP           # 0.133: send an offer when P(churn) x 1500 > 200


def hr(t): print("\n" + "=" * 80 + f"\n{t}\n" + "=" * 80)


def profit_at(y, p, thr, success=1.0):
    return money(y, (p >= thr).astype(int), success)["Money saved"]


# =============================================================== A. CHURN
hr("A. CHURN - boosting, neural net, stacking, chosen by money saved")
cust, X_tr, X_te, y_tr, y_te = churn_split()

def pipe(clf, scale): return Pipeline([("prep", preprocessor(scale)), ("clf", clf)])

base_lr = LogisticRegression(C=3, class_weight="balanced", max_iter=2000, random_state=RS)
models = {
    "Hist Gradient Boosting": pipe(HistGradientBoostingClassifier(learning_rate=0.05, max_iter=250, max_depth=4,
                                   l2_regularization=1.0, random_state=RS), False),
    "Neural Net (MLP)":       pipe(MLPClassifier((32, 16), alpha=1e-2, early_stopping=True, max_iter=600, random_state=RS), True),
    "Extra Trees":            pipe(ExtraTreesClassifier(500, min_samples_leaf=3, n_jobs=-1, random_state=RS), False),
    "Stacking (LR+HGB+RF)":   pipe(StackingClassifier(
        [("lr", base_lr),
         ("hgb", HistGradientBoostingClassifier(learning_rate=0.05, max_iter=150, max_depth=3, random_state=RS)),
         ("rf", RandomForestClassifier(300, min_samples_leaf=3, n_jobs=-1, random_state=RS))],
        final_estimator=LogisticRegression(max_iter=1000), cv=5, n_jobs=1), True),
}
# every model also gets an isotonic-calibrated twin, so its probabilities can be trusted for the cost rule
models.update({f"{k} + calibrated": CalibratedClassifierCV(v, method="isotonic", cv=3) for k, v in list(models.items())})
models["Reference: Logistic Reg."] = pipe(base_lr, True)

cv = stratified_cv()
rows, oof = [], {}
for name, m in models.items():
    p = cross_val_predict(m, X_tr, y_tr, cv=cv, method="predict_proba")[:, 1]
    oof[name] = p
    rows.append({"Model": name, "ROC-AUC": roc_auc_score(y_tr, p), "PR-AUC": average_precision_score(y_tr, p),
                 "Brier": brier_score_loss(y_tr, p),
                 "EGP saved @0.133 (offers 100% work)": profit_at(y_tr, p, CUT, 1.0),
                 "EGP saved @0.133 (offers 50% work)":  profit_at(y_tr, p, CUT, 0.5)})
cvres = pd.DataFrame(rows).set_index("Model").round(3).sort_values("EGP saved @0.133 (offers 100% work)", ascending=False)
print(cvres.to_string()); cvres.to_csv(OUT / "A1_churn_cv_by_money.csv")

best = cvres.index[0]
print(f"\nWinner by out-of-fold money saved: {best}")

# threshold: closed-form cost rule vs searching a grid on out-of-fold data
grid = np.round(np.arange(0.05, 0.81, 0.01), 2)
curve = pd.DataFrame({"threshold": grid,
                      "saved_100": [profit_at(y_tr, oof[best], t, 1.0) for t in grid],
                      "saved_50":  [profit_at(y_tr, oof[best], t, 0.5) for t in grid]})
print(f"Cost-sheet rule says threshold = {OFFER_EGP}/{LOSS_EGP} = {CUT:.3f}; "
      f"grid-search best (offers 100% work) = {curve.loc[curve.saved_100.idxmax(), 'threshold']:.2f}, "
      f"(offers 50% work) = {curve.loc[curve.saved_50.idxmax(), 'threshold']:.2f}")
# with success rate s the rule becomes  p * s * 1500 > 200  ->  p > 200 / (1500 s)
for s in (1.0, 0.75, 0.5):
    print(f"   offer success {int(s*100)}% -> theoretical threshold {min(CUT/s,1):.3f}")

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(curve.threshold, curve.saved_100, label="offers work 100%")
ax.plot(curve.threshold, curve.saved_50, label="offers work 50%")
ax.axvline(CUT, ls="--", c="grey", label=f"theory {CUT:.2f}")
ax.set(title=f"Money saved vs threshold ({best}, train out-of-fold)", xlabel="threshold", ylabel="EGP saved")
ax.legend(); fig.savefig(OUT / "A2_threshold_curve.png", dpi=130, bbox_inches="tight"); plt.close(fig)

# one-time look at the locked test set
final = models[best].fit(X_tr, y_tr)
pt = final.predict_proba(X_te)[:, 1]
test = pd.DataFrame({
    "ROC-AUC": [roc_auc_score(y_te, pt)], "PR-AUC": [average_precision_score(y_te, pt)],
    "EGP saved @0.133 (100%)": [profit_at(y_te, pt, CUT, 1.0)],
    "EGP saved @0.133 (50%)":  [profit_at(y_te, pt, CUT, 0.5)],
    "Offer to everyone (100%)": [money(y_te, np.ones(len(y_te), int), 1.0)["Money saved"]],
    "Offer to everyone (50%)":  [money(y_te, np.ones(len(y_te), int), 0.5)["Money saved"]],
}, index=[best]).round(3)
print("\nLOCKED TEST SET (looked at once):"); print(test.T.to_string()); test.to_csv(OUT / "A3_test_result.csv")

# permutation importance on the winner (works for any model)
from sklearn.inspection import permutation_importance
pi = permutation_importance(final, X_te, y_te, scoring="roc_auc", n_repeats=15, random_state=RS)
imp = pd.Series(pi.importances_mean, index=X_te.columns).sort_values(ascending=False).round(4)
print("\nTop drivers of churn (permutation, AUC drop):"); print(imp.head(8).to_string()); imp.to_csv(OUT / "A4_permutation_importance.csv")

# =============================================================== B. BILL
hr("B. MONTHLY BILL - ElasticNet vs Gradient Boosting (log target)")
y = cust["monthly_bill_egp"]; Xb = cust.drop(columns=["customer_id", "monthly_bill_egp", "churn"])
Xb_tr, Xb_te, yb_tr, yb_te = train_test_split(Xb, y, test_size=0.2, random_state=RS)
num = [c for c in NUM_COLS if c != "monthly_bill_egp"]
prep = lambda sc: preprocessor(sc, num_cols=num, cat_cols=CAT_COLS)
reg = {
    "ElasticNet (CV-tuned)": Pipeline([("prep", prep(True)), ("m", ElasticNetCV(l1_ratio=[.1, .5, .9, 1], cv=5, random_state=RS))]),
    "Gradient Boosting":     Pipeline([("prep", prep(False)), ("m", HistGradientBoostingRegressor(learning_rate=.05, max_iter=300, random_state=RS))]),
    "Gradient Boosting, log target": TransformedTargetRegressor(
        Pipeline([("prep", prep(False)), ("m", HistGradientBoostingRegressor(learning_rate=.05, max_iter=300, random_state=RS))]),
        func=np.log1p, inverse_func=np.expm1),
}
rr = []
for n, m in reg.items():
    p = m.fit(Xb_tr, yb_tr).predict(Xb_te)
    rr.append({"Model": n, "R2": r2_score(yb_te, p), "RMSE (EGP)": np.sqrt(np.mean((yb_te - p) ** 2)), "MAE (EGP)": mean_absolute_error(yb_te, p)})
rr = pd.DataFrame(rr).set_index("Model").round(3); print(rr.to_string()); rr.to_csv(OUT / "B1_bill_models.csv")
print("(original project: multiple linear regression R2 = 0.961, RMSE = 36.8 EGP)")

# =============================================================== C. SEGMENTS
hr("C. SEGMENTS - Gaussian Mixture Model, k from BIC elbow")
usage = pd.read_csv(CLEAN_DIR / "usage_clean.csv")
Z = StandardScaler().fit_transform(usage.drop(columns="customer_id"))
bic = []
for k in range(2, 11):
    g = GaussianMixture(k, covariance_type="diag", n_init=5, random_state=RS).fit(Z)
    bic.append({"k": k, "BIC": g.bic(Z), "silhouette": silhouette_score(Z, g.predict(Z))})
bic = pd.DataFrame(bic).set_index("k").round(2); print(bic.to_string()); bic.to_csv(OUT / "C1_gmm_bic.csv")
# BIC alone keeps falling when you add tiny clusters, so use an elbow rule: stop when the next k gains < 10 %
gain = (-bic.BIC.diff() / bic.BIC.shift()).fillna(1)
K = int(next((k for k in bic.index if k + 1 in gain.index and gain[k + 1] < 0.10), bic.index[-1]))
print(f"\nElbow rule (next gain < 10%) picks k = {K}; silhouette agrees: best k = {int(bic.silhouette.idxmax())}")
gmm = GaussianMixture(K, covariance_type="diag", n_init=10, random_state=RS).fit(Z)
post = gmm.predict_proba(Z); usage["gmm_segment"] = post.argmax(1); usage["confidence"] = post.max(1)
print("Customers with an unclear segment (confidence < 0.8):", int((usage.confidence < .8).sum()))
prof = usage.drop(columns=["customer_id", "confidence"]).groupby("gmm_segment").mean().round(1)
prof.insert(0, "size", usage.gmm_segment.value_counts().sort_index()); print(prof.T.to_string()); prof.to_csv(OUT / "C2_gmm_profiles.csv")
P = PCA(2, random_state=RS).fit_transform(Z)
fig, ax = plt.subplots(figsize=(6.5, 5)); sc = ax.scatter(P[:, 0], P[:, 1], c=usage.gmm_segment, s=10 + 25 * (1 - usage.confidence), cmap="tab10", alpha=.7)
ax.set(title=f"GMM segments (k={K}); bigger dot = less certain", xlabel="PC1", ylabel="PC2")
fig.savefig(OUT / "C3_gmm_pca.png", dpi=130, bbox_inches="tight"); plt.close(fig)

# =============================================================== D. LINK
hr("D. SEGMENT x CHURN RISK (model-based)")
allp = pd.Series(final.predict_proba(Xb.drop(columns=[], errors="ignore").assign(monthly_bill_egp=cust["monthly_bill_egp"])[X_tr.columns])[:, 1], index=cust.customer_id)
link = usage.set_index("customer_id").join(allp.rename("churn_risk"), how="inner").join(cust.set_index("customer_id")["churn"].eq("Yes").rename("actual_churn"))
seg = link.groupby("gmm_segment").agg(customers=("churn_risk", "size"), mean_predicted_risk=("churn_risk", "mean"),
                                       actual_churn_rate=("actual_churn", "mean"), offer_worthy_share=("churn_risk", lambda s: (s >= CUT).mean())).round(3)
print(seg.to_string()); seg.to_csv(OUT / "D1_segment_risk.csv")
json.dump({"best_model": best, "threshold_rule": CUT, "gmm_k": K}, open(OUT / "alt_choices.json", "w"), indent=2)
print("\nDone. Everything is in alt_outputs/")
