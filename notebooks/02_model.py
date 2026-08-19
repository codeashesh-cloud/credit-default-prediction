import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


model_df = pd.read_parquet("data/interim/model_df.parquet")
model_df=model_df.dropna(subset=["CLASSIC FICO","ORIGINAL COMBINED LOAN-TO-VALUE (CLTV)","ORIGINAL DEBT-TO-INCOME (DTI) RATIO","NUMBER OF BORROWERS"])
print(model_df.shape)
print(model_df["defaulted"].mean())
print()


X= model_df.drop(columns=["defaulted"])
y=model_df["defaulted"]
print(X.shape)
print(y.shape)


cols_list=['PREPAYMENT PENALTY INDICATOR','AMORTIZATION TYPE','SUPER CONFORMING FLAG','PROPERTY VALUATION METHOD']

for cols in cols_list:
    
    print(X[cols].value_counts())
    print()


NUMERIC_FEATURES=["CLASSIC FICO",
                    "MORTGAGE INSURANCE PERCENTAGE (MI %)",
                    "NUMBER OF UNITS",
                    "ORIGINAL COMBINED LOAN-TO-VALUE (CLTV)",
                    "ORIGINAL DEBT-TO-INCOME (DTI) RATIO",
                    "ORIGINAL UPB",
                    "ORIGINAL LOAN-TO-VALUE (LTV)",
                    "ORIGINAL INTEREST RATE",
                    "ORIGINAL LOAN TERM",
                    "NUMBER OF BORROWERS"]

CATEGORICAL_FEATURES=["FIRST TIME HOMEBUYER INDICATOR",
                        "OCCUPANCY STATUS",
                        "CHANNEL",
                        "PROPERTY TYPE",
                        "LOAN PURPOSE",
                        "PROPERTY STATE",
                        "INTEREST ONLY (I/O) INDICATOR"]

FEATURES=NUMERIC_FEATURES+CATEGORICAL_FEATURES
print(len(NUMERIC_FEATURES))
print(len(CATEGORICAL_FEATURES))
X=X[FEATURES]
X = pd.get_dummies(X, columns=CATEGORICAL_FEATURES)
print(X.isna().sum().sum())
print(X.isna().sum()[X.isna().sum() > 0])
print()


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
print(X_train.shape)
print(X_test.shape)
print(y_train.shape)
print(y_test.shape)
print(y_train.mean())
print(y_test.mean())


scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = LogisticRegression(max_iter=1000, class_weight="balanced")
model.fit(X_train_scaled, y_train)


from sklearn.metrics import roc_auc_score

y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
print(roc_auc_score(y_test, y_pred_proba))

coefs=pd.Series(model.coef_[0], index=X_train.columns)
print(coefs.sort_values())



from sklearn.metrics import confusion_matrix, classification_report

y_pred = model.predict(X_test_scaled)
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))

y_pred_70 = (y_pred_proba >= 0.7)
print(confusion_matrix(y_test, y_pred_70))
print(classification_report(y_test, y_pred_70))

print()

from xgboost import XGBClassifier

xgb = XGBClassifier(
    n_estimators=300,
    max_depth=4,
    learning_rate=0.1,
    scale_pos_weight=7.8,
    random_state=42,
    eval_metric="logloss"
)
xgb.fit(X_train, y_train)


xgb_proba = xgb.predict_proba(X_test)[:, 1]
print(roc_auc_score(y_test, xgb_proba))



results = pd.DataFrame({
    "actual": y_test,
    "pred_proba": y_pred_proba,
    "predicted": y_pred
}, index=X_test.index)
results["state"] = model_df.loc[results.index, "PROPERTY STATE"]
print(results.head())
print(results.shape)

non_defaulters = results[~results["actual"]]
fpr_by_state = non_defaulters.groupby("state")["predicted"].mean()
counts = non_defaulters.groupby("state")["predicted"].count()

fairness = pd.DataFrame({"fpr": fpr_by_state, "n": counts})
print(fairness[fairness["n"] >= 50].sort_values("fpr"))

defaulters= results[results["actual"]]
tpr_by_state = defaulters.groupby("state")["predicted"].mean()
counts = defaulters.groupby("state")["predicted"].count()
fnr = pd.DataFrame({"fnr": 1 - tpr_by_state, "n": counts})
print(fnr[fnr["n"] >= 20].sort_values("fnr"))