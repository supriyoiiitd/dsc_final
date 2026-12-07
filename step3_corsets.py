import time
import warnings
import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings('ignore')

print("Loading cached baselines...")
data = joblib.load('baseline_data.pkl')
X_train, y_train = data['X_train'], data['y_train']
X_test, y_test = data['X_test'], data['y_test']
opt, x_star = data['opt'], data['x_star']
T_full_lr = data['T_full_lr']

n_train = len(X_train)


def per_point_log_loss(model, X, y):
    probs = model.predict_proba(X)
    probs = np.clip(probs, 1e-15, 1 - 1e-15)
    p_correct = probs[np.arange(len(y)), y]
    return -np.log(p_correct)


def total_loss(model, X, y):
    return np.sum(per_point_log_loss(model, X, y))


summary_sizes = [5000, 10000, 25000, 50000, 100000]
n_repeats = 5

results = {
    'uniform': {'train_gap': [], 'test_gap': [], 'param_diff': []},
    'coreset': {
        'train_gap': [],
        'test_gap': [],
        'param_diff': [],
        'alpha': [],
        'S': [],
        'time_total': [],
    },
}

last_s_i = None

for m in summary_sizes:
    print(f"\nEvaluating coreset size m={m}...")
    u_train_gap, u_test_gap, u_param_diff = [], [], []
    c_train_gap, c_test_gap, c_param_diff, c_alpha, c_S, c_time = (
        [],
        [],
        [],
        [],
        [],
        [],
    )

    for seed in range(n_repeats):
        rng = np.random.default_rng(2026 + seed + m)

        # --- 1. UNIFORM ---
        idx_uni = rng.choice(n_train, size=m, replace=False)
        model_u = LogisticRegression(
            solver='lbfgs', max_iter=2000, random_state=seed
        )
        weights_uni = np.ones(m) * (n_train / m)
        model_u.fit(X_train[idx_uni], y_train[idx_uni], sample_weight=weights_uni)

        y_star_u = np.concatenate((model_u.intercept_, model_u.coef_[0]))
        u_train_gap.append(total_loss(model_u, X_train, y_train) / opt - 1)
        u_test_gap.append(np.abs(total_loss(model_u, X_test, y_test) / opt - 1))
        u_param_diff.append(
            np.linalg.norm(y_star_u - x_star) / np.linalg.norm(x_star)
        )

        # --- 2. SENSITIVITY CORESET ---
        t0_coreset = time.time()

        # Step A: 5 Rough Approximations on 1% uniform samples
        m_rough = max(1000, int(0.01 * n_train))
        tilde_F = []
        tilde_models = []
        max_alpha = 0

        for t in range(5):
            idx_r = rng.choice(n_train, size=m_rough, replace=False)
            model_t = LogisticRegression(
                solver='lbfgs', max_iter=2000, random_state=t
            )
            model_t.fit(X_train[idx_r], y_train[idx_r])
            tilde_models.append(model_t)

            Ft = total_loss(model_t, X_train, y_train)
            tilde_F.append(Ft)
            max_alpha = max(max_alpha, Ft / opt)

        c_alpha.append(max_alpha)

        # Step B: Sensitivity Scores
        s_i = np.zeros(n_train)
        for t in range(5):
            f_i_t = per_point_log_loss(tilde_models[t], X_train, y_train)
            term = (f_i_t / tilde_F[t]) + (1.0 / n_train)
            s_i = np.maximum(s_i, term)

        S = np.sum(s_i)
        c_S.append(S)
        last_s_i = s_i

        # Step C: Sample & Train
        p_i = s_i / S
        idx_core = rng.choice(n_train, size=m, p=p_i, replace=True)
        weights_core = 1.0 / (m * p_i[idx_core])
        weights_core = weights_core / np.sum(weights_core) * n_train

        model_c = LogisticRegression(
            solver='lbfgs', max_iter=2000, random_state=seed
        )
        model_c.fit(
            X_train[idx_core], y_train[idx_core], sample_weight=weights_core
        )

        c_time.append(time.time() - t0_coreset)

        y_star_c = np.concatenate((model_c.intercept_, model_c.coef_[0]))
        c_train_gap.append(total_loss(model_c, X_train, y_train) / opt - 1)
        c_test_gap.append(np.abs(total_loss(model_c, X_test, y_test) / opt - 1))
        c_param_diff.append(
            np.linalg.norm(y_star_c - x_star) / np.linalg.norm(x_star)
        )

    results['uniform']['train_gap'].append(u_train_gap)
    results['uniform']['test_gap'].append(u_test_gap)
    results['uniform']['param_diff'].append(u_param_diff)

    results['coreset']['train_gap'].append(c_train_gap)
    results['coreset']['test_gap'].append(c_test_gap)
    results['coreset']['param_diff'].append(c_param_diff)
    results['coreset']['alpha'].append(c_alpha)
    results['coreset']['S'].append(c_S)
    results['coreset']['time_total'].append(c_time)

print("\n--- CORESET METRICS ---")
print(f"Median max alpha_t : {np.median(results['coreset']['alpha']):.4f}")
print(f"Median total S     : {np.median(results['coreset']['S']):.4f}")

med_coreset_time = np.median(np.array(results['coreset']['time_total']), axis=1)
print("\n--- CORESET END-TO-END TIMING ---")
print(f"{'Size (m)':<10} | {'Median Time (s)':<16} | {'Speed-up vs T_full':<18}")
print("-" * 50)
for i, m in enumerate(summary_sizes):
    print(
        f"{m:<10} | {med_coreset_time[i]:<16.4f} | {T_full_lr / med_coreset_time[i]:<18.2f}"
    )

p_hist = last_s_i / np.sum(last_s_i)
plt.figure(figsize=(8, 5))
plt.hist(
    p_hist,
    bins=np.logspace(np.log10(np.min(p_hist)), np.log10(np.max(p_hist)), 50),
    color='purple',
    alpha=0.75,
)
plt.xscale('log')
plt.xlabel('Sensitivity Score ($s_i / S$)')
plt.ylabel('Frequency (Number of Data Points)')
plt.title('Distribution of Sensitivity Scores (Log Scale)')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('sensitivity_histogram.png', dpi=300)
print("\n-> Saved 'sensitivity_histogram.png'")


def get_med(data):
    return np.median(np.array(data), axis=1)


fig, axes = plt.subplots(1, 3, figsize=(18, 5))

axes[0].plot(
    summary_sizes,
    get_med(results['uniform']['train_gap']),
    '-o',
    color='gray',
    label='Uniform',
)
axes[0].plot(
    summary_sizes,
    get_med(results['coreset']['train_gap']),
    '-s',
    color='purple',
    label='Sensitivity Coreset',
)
axes[0].set_xlabel('Coreset Size (m)')
axes[0].set_ylabel('Train Gap ($F/opt - 1$)')
axes[0].set_title('Plot 3: Gap vs Coreset Size (Training)')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].plot(
    summary_sizes,
    get_med(results['uniform']['test_gap']),
    '-o',
    color='gray',
    label='Uniform',
)
axes[1].plot(
    summary_sizes,
    get_med(results['coreset']['test_gap']),
    '-s',
    color='purple',
    label='Sensitivity Coreset',
)
axes[1].set_xlabel('Coreset Size (m)')
axes[1].set_ylabel('Test Gap $|F_{test}/opt - 1|$')
axes[1].set_title('Plot 4: Gap vs Coreset Size (Test)')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

axes[2].plot(
    summary_sizes,
    get_med(results['uniform']['param_diff']),
    '-o',
    color='gray',
    label='Uniform',
)
axes[2].plot(
    summary_sizes,
    get_med(results['coreset']['param_diff']),
    '-s',
    color='purple',
    label='Sensitivity Coreset',
)
axes[2].set_xlabel('Coreset Size (m)')
axes[2].set_ylabel('L2 Param Difference $||y^* - x^*||_2 / ||x^*||_2$')
axes[2].set_title('Plot 5: Parameter Difference vs Coreset Size')
axes[2].legend()
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('plots_3_4_5.png', dpi=300)
print("-> Saved 'plots_3_4_5.png'")