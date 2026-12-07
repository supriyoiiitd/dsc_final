import time
import warnings
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings('ignore')

print("Loading dataset...")
df = pd.read_csv('merged_credit_history_777k.csv')
target_col = 'MONTHLY_SERIOUS_DELINQUENCY'

# Filter to eligible active credit months (drops C and X statuses)
df = df.dropna(subset=[target_col]).copy()
drop_cols = [
    'STATUS',
    'IS_ACTIVE_MONTH',
    'IS_SERIOUS_DELINQUENCY',
    'DAYS_BIRTH',
    'DAYS_EMPLOYED',
]
df = df.drop(columns=[c for c in drop_cols if c in df.columns])

print("One-hot encoding categorical features...")
cat_cols = df.select_dtypes(exclude=['number', 'bool']).columns.tolist()
cat_cols = [c for c in cat_cols if c not in ['ID', target_col]]
df = pd.get_dummies(df, columns=cat_cols, drop_first=True, dtype=int)
df = df.fillna(0)

print("Splitting data 80/20 grouped by Applicant ID...")
gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=2026)
train_idx, test_idx = next(gss.split(df, groups=df['ID']))

train_df = df.iloc[train_idx]
test_df = df.iloc[test_idx]

X_train = train_df.drop(columns=[target_col, 'ID'])
y_train = train_df[target_col].astype(int)
X_test = test_df.drop(columns=[target_col, 'ID'])
y_test = test_df[target_col].astype(int)

print("Scaling features (fitting on train only)...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"Train Rows: {X_train_scaled.shape[0]} | Test Rows: {X_test_scaled.shape[0]}")
print(f"Total Features: {X_train_scaled.shape[1]}")

print("\nTraining Full Logistic Regression...")
lr_model = LogisticRegression(solver='lbfgs', max_iter=2000, random_state=2026)

start_time = time.time()
lr_model.fit(X_train_scaled, y_train)
T_full_lr = time.time() - start_time

y_test_pred_lr = lr_model.predict(X_test_scaled)
y_test_probs_lr = lr_model.predict_proba(X_test_scaled)
y_train_probs_lr = lr_model.predict_proba(X_train_scaled)

acc_lr = accuracy_score(y_test, y_test_pred_lr)
macro_f1_lr = f1_score(y_test, y_test_pred_lr, average='macro')
auc_lr = roc_auc_score(y_test, y_test_probs_lr[:, 1])
test_loss_lr = log_loss(y_test, y_test_probs_lr)

# Total sum loss F(P, w, x*) over training set for coreset math
opt = log_loss(y_train, y_train_probs_lr) * len(y_train)
x_star = np.concatenate((lr_model.intercept_, lr_model.coef_[0]))

print(f"T_full (Train Time) : {T_full_lr:.4f} seconds")
print(f"LR Test Accuracy    : {acc_lr:.4f}")
print(f"LR Test Macro-F1    : {macro_f1_lr:.4f}")
print(f"LR Test AUC         : {auc_lr:.4f}")
print(f"LR Test Log-Loss    : {test_loss_lr:.4f}")
print(f"opt (Train Sum Loss): {opt:.4f}")

print("\nTraining Random Forest comparison...")
rf = RandomForestClassifier(max_depth=5, random_state=2026, n_jobs=-1)
rf.fit(X_train_scaled, y_train)
y_test_pred_rf = rf.predict(X_test_scaled)
y_test_probs_rf = rf.predict_proba(X_test_scaled)
print(f"RF Test Accuracy    : {accuracy_score(y_test, y_test_pred_rf):.4f}")
print(f"RF Test Macro-F1    : {f1_score(y_test, y_test_pred_rf, average='macro'):.4f}")
print(f"RF Test AUC         : {roc_auc_score(y_test, y_test_probs_rf[:, 1]):.4f}")
print(f"RF Test Log-Loss    : {log_loss(y_test, y_test_probs_rf):.4f}")

print("\nSaving baselines to disk...")
joblib.dump(
    {
        'X_train': X_train_scaled,
        'y_train': y_train.to_numpy(),
        'X_test': X_test_scaled,
        'y_test': y_test.to_numpy(),
        'T_full_lr': T_full_lr,
        'test_loss_lr': test_loss_lr,
        'opt': opt,
        'x_star': x_star,
    },
    'baseline_data.pkl',
)
print("Saved baseline_data.pkl")