import time
import warnings
import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

warnings.filterwarnings('ignore')

print("Loading cached baselines...")
data = joblib.load('baseline_data.pkl')
X_train, y_train = data['X_train'], data['y_train']
X_test, y_test = data['X_test'], data['y_test']
T_full_lr, baseline_test_loss = data['T_full_lr'], data['test_loss_lr']
n_train = len(X_train)

summary_sizes = [5000, 10000, 25000, 50000, 100000]
n_repeats = 5
results = {
    'uniform': {'loss': [], 'time_build': [], 'time_train': []},
    'rownorm': {'loss': [], 'time_build': [], 'time_train': []},
}

print("\nComputing row norms for Importance Sampling...")
t0_build = time.time()
row_norms = np.linalg.norm(X_train, axis=1) + 1e-8
p_rownorm = row_norms / np.sum(row_norms)
base_build_time = time.time() - t0_build

for m in summary_sizes:
    print(f"Running experiments for summary size m={m}...")

    u_loss, u_tb, u_tt = [], [], []
    r_loss, r_tb, r_tt = [], [], []

    for seed in range(n_repeats):
        rng = np.random.default_rng(2026 + seed)

        # --- A. UNIFORM SAMPLING ---
        t0 = time.time()
        idx_uni = rng.choice(n_train, size=m, replace=False)
        u_tb.append(time.time() - t0)

        t0 = time.time()
        model_uni = LogisticRegression(
            solver='lbfgs', max_iter=2000, random_state=seed
        )
        weights_uni = np.ones(m) * (n_train / m)
        model_uni.fit(X_train[idx_uni], y_train[idx_uni], sample_weight=weights_uni)
        u_tt.append(time.time() - t0)

        u_loss.append(log_loss(y_test, model_uni.predict_proba(X_test)))

        # --- B. ROW NORM IMPORTANCE SAMPLING ---
        t0 = time.time()
        idx_row = rng.choice(n_train, size=m, p=p_rownorm, replace=True)
        weights_row = 1.0 / (m * p_rownorm[idx_row])
        weights_row = weights_row / np.sum(weights_row) * n_train
        r_tb.append((time.time() - t0) + base_build_time)

        t0 = time.time()
        model_row = LogisticRegression(
            solver='lbfgs', max_iter=2000, random_state=seed
        )
        model_row.fit(X_train[idx_row], y_train[idx_row], sample_weight=weights_row)
        r_tt.append(time.time() - t0)

        r_loss.append(log_loss(y_test, model_row.predict_proba(X_test)))

    results['uniform']['loss'].append(u_loss)
    results['uniform']['time_build'].append(u_tb)
    results['uniform']['time_train'].append(u_tt)

    results['rownorm']['loss'].append(r_loss)
    results['rownorm']['time_build'].append(r_tb)
    results['rownorm']['time_train'].append(r_tt)


def get_stats(data_list):
    arr = np.array(data_list)
    medians = np.median(arr, axis=1)
    mins = np.min(arr, axis=1)
    maxs = np.max(arr, axis=1)
    return medians, medians - mins, maxs - medians


l_uni_med, l_uni_err_lower, l_uni_err_upper = get_stats(results['uniform']['loss'])
l_row_med, l_row_err_lower, l_row_err_upper = get_stats(results['rownorm']['loss'])

time_uni_med = np.median(
    np.array(results['uniform']['time_build'])
    + np.array(results['uniform']['time_train']),
    axis=1,
)
time_row_med = np.median(
    np.array(results['rownorm']['time_build'])
    + np.array(results['rownorm']['time_train']),
    axis=1,
)
time_row_train_only = np.median(np.array(results['rownorm']['time_train']), axis=1)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

# Plot 1: Test Log-Loss vs Summary Size
ax1.axhline(
    baseline_test_loss,
    color='black',
    linestyle='--',
    label=f'Full Model (Loss: {baseline_test_loss:.4f})',
)
ax1.errorbar(
    summary_sizes,
    l_uni_med,
    yerr=[l_uni_err_lower, l_uni_err_upper],
    fmt='-o',
    color='gray',
    capsize=5,
    label='Uniform Sampling',
)
ax1.errorbar(
    summary_sizes,
    l_row_med,
    yerr=[l_row_err_lower, l_row_err_upper],
    fmt='-s',
    color='teal',
    capsize=5,
    label='Importance Sampling (Row Norms)',
)
ax1.set_xlabel('Summary Size (m)')
ax1.set_ylabel('Test Log-Loss (Lower is Better)')
ax1.set_title('Plot 1: Test Log-Loss vs Summary Size')
ax1.legend()
ax1.grid(True, alpha=0.3)

# Plot 2: Time vs Summary Size
ax2.axhline(
    T_full_lr,
    color='black',
    linestyle='--',
    label=f'Full Model ($T_{{full}}$: {T_full_lr:.2f}s)',
)
ax2.plot(
    summary_sizes,
    time_uni_med,
    '-o',
    color='gray',
    label='Uniform ($T_{build} + T_{train}$)',
)
ax2.plot(
    summary_sizes,
    time_row_med,
    '-s',
    color='teal',
    label='Importance Sampling ($T_{build} + T_{train}$)',
)
ax2.plot(
    summary_sizes,
    time_row_train_only,
    ':^',
    color='teal',
    label='Importance Sampling ($T_{train}$ only)',
)
ax2.set_xlabel('Summary Size (m)')
ax2.set_ylabel('Time (Seconds)')
ax2.set_title('Plot 2: Time vs Summary Size')
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('plots_1_and_2.png', dpi=300)
print("\nPlots generated and saved as 'plots_1_and_2.png'")

print("\n--- SPEED-UP TABLE (Slide 4) ---")
print(f"{'Size (m)':<10} | {'Uniform Speed-up':<20} | {'Row Norm Speed-up':<20}")
print("-" * 55)
for i, m in enumerate(summary_sizes):
    speedup_uni = T_full_lr / time_uni_med[i]
    speedup_row = T_full_lr / time_row_med[i]
    print(f"{m:<10} | {speedup_uni:<20.2f} | {speedup_row:<20.2f}")