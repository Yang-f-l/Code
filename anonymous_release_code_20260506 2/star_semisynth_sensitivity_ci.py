import os
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns

from dataclasses import dataclass
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV


# -----------------------------------------------------------
# 0) Global style
# -----------------------------------------------------------
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
matplotlib.rcParams["font.family"] = "serif"
plt.style.use("default")
sns.set_context("paper", font_scale=1.25)
sns.set_style("whitegrid")


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


# -----------------------------------------------------------
# 1) OT / CP utilities
# -----------------------------------------------------------
try:
    import sys
    sys.path.append("../Conformal_Prediction")
    from functions import sample_grid, learn_psi, RankFunc
except Exception as exc:
    raise ImportError("Cannot import sample_grid/learn_psi/RankFunc from functions.py") from exc


def mk_scores(resid, mu, psi, ksi=0.0):
    ranks = RankFunc(resid, mu, psi, ksi=ksi)
    return np.linalg.norm(ranks, axis=1)


def clip_prob(p, lo=0.02, hi=0.98):
    p = np.asarray(p, float)
    return np.clip(p, lo, hi)


def self_normalize_and_clip(w_raw, lo=0.05, hi=50.0):
    w_raw = np.asarray(w_raw, float)
    mean_raw = float(np.mean(w_raw))
    w = w_raw / max(mean_raw, 1e-12)
    w = np.clip(w, lo, hi)
    return w, mean_raw


def build_weight_lookup(scores, w_norm):
    s = np.asarray(scores, float)
    w = np.asarray(w_norm, float)
    w = np.clip(w, 1e-12, None)

    idx = np.argsort(s)
    s_sorted = s[idx]
    w_sorted = w[idx]
    cw = np.cumsum(w_sorted)
    sw = float(cw[-1])
    cw = cw / sw
    return s_sorted, cw, sw


def conformal_thr_unweighted(scores, alpha):
    s = np.sort(np.asarray(scores, float))
    n = len(s)
    k = int(np.ceil((n + 1) * (1.0 - alpha)))
    k = min(max(k, 1), n)
    return float(s[k - 1])


def lei_pointwise_level(w_test_norm, sum_w_cal, alpha):
    return (1.0 + (w_test_norm / max(sum_w_cal, 1e-12))) * (1.0 - alpha)


def stabilize_level(level, alpha):
    lo = alpha / 2.0
    hi = 1.0 - alpha / 2.0
    return np.clip(level, lo, hi)


def effective_sample_size(w_norm):
    w = np.asarray(w_norm, float)
    return (np.sum(w) ** 2) / max(np.sum(w ** 2), 1e-12)


def weighted_resample(rng, arr, w_norm):
    p = w_norm / max(np.sum(w_norm), 1e-12)
    idx = rng.choice(np.arange(arr.shape[0]), size=arr.shape[0], replace=True, p=p)
    return arr[idx]


def weighted_otcp_pointwise(scores_cal, w_cal_raw, scores_test, w_test_raw, alpha):
    w_cal_norm, mean_w_raw = self_normalize_and_clip(w_cal_raw, lo=0.05, hi=50.0)
    s_sorted, cw, sum_w = build_weight_lookup(scores_cal, w_cal_norm)

    w_test_raw = np.asarray(w_test_raw, float)
    w_test_norm = w_test_raw / max(mean_w_raw, 1e-12)
    w_test_norm = np.clip(w_test_norm, 0.05, 50.0)

    lvl = lei_pointwise_level(w_test_norm, sum_w, alpha)
    lvl = stabilize_level(lvl, alpha)

    j = np.searchsorted(cw, lvl, side="left")
    j = np.clip(j, 0, len(s_sorted) - 1)
    thr_vec = s_sorted[j]
    return float(np.mean(scores_test <= thr_vec))


def learn_ot_geometry(mu_grid, resid_geo, rng, weighted_geo=False, w_geo_norm=None):
    if not weighted_geo:
        psi, _ = learn_psi(mu_grid, resid_geo)
        return psi
    resid_geo_w = weighted_resample(rng, resid_geo, w_geo_norm)
    psi, _ = learn_psi(mu_grid, resid_geo_w)
    return psi


def split_geo_cal(rng, n, geo_frac=0.35, min_geo=30):
    perm = rng.permutation(n)
    n_geo = max(min_geo, int(geo_frac * n))
    return perm[:n_geo], perm[n_geo:]


# -----------------------------------------------------------
# 2) STAR data + semi-synthetic generator
# -----------------------------------------------------------
def load_star(star_path="../Conformal_Prediction/Star.csv"):
    if not os.path.exists(star_path):
        raise FileNotFoundError(f"STAR file not found: {star_path}")

    df = pd.read_csv(star_path)
    df.columns = [str(c).lower() for c in df.columns]
    y_cols = ["tmathssk", "treadssk"]

    if "sex" in df.columns:
        df["is_girl"] = (df["sex"].astype(str).str.lower() == "girl").astype(int)
    if "race" in df.columns:
        df["is_white"] = (df["race"].astype(str).str.lower() == "white").astype(int)
    if "freelunk" in df.columns:
        df["poor"] = (df["freelunk"].astype(str).str.lower() == "yes").astype(int)

    x_cols = ["is_girl", "is_white", "poor"]
    if "totexpk" in df.columns:
        x_cols.append("totexpk")

    df = df[x_cols + y_cols].dropna()
    X = StandardScaler().fit_transform(df[x_cols].values.astype(float))
    Y = StandardScaler().fit_transform(df[y_cols].values.astype(float))
    return X, Y


@dataclass
class SemiSynthSTAR:
    m0: RandomForestRegressor
    q25_models: list
    q75_models: list
    Sigma_sqrt: np.ndarray
    a_dir: np.ndarray
    b_dir: np.ndarray
    tau_scale: float = 0.8
    misalign_delta: float = 0.6

    def sample(self, rng, X, gamma, tau_scale=None, misalign_delta=None):
        n = X.shape[0]
        tau_s = self.tau_scale if tau_scale is None else float(tau_scale)
        mis_s = self.misalign_delta if misalign_delta is None else float(misalign_delta)

        # Shift mechanism
        score = X @ self.a_dir
        b = -np.mean(gamma * score)
        logit = gamma * score + b
        e = np.clip(1.0 / (1.0 + np.exp(-logit)), 0.05, 0.95)
        T = rng.binomial(1, e)

        # Mean functions
        m0x = self.m0.predict(X)
        s1 = X @ self.a_dir
        s2 = X @ self.b_dir
        tau1 = tau_s * np.tanh(s1)
        tau2 = tau_s * (0.55 * np.tanh(s1) + 0.25 * np.sin(1.2 * s2))
        tau = np.stack([tau1, tau2], axis=1)
        m1x = m0x + tau

        # Heteroscedastic scale from STAR quantiles
        s_list = []
        for j in range(2):
            q25 = self.q25_models[j].predict(X)
            q75 = self.q75_models[j].predict(X)
            s_list.append(np.maximum(q75 - q25, 1e-3))
        S = np.stack(s_list, axis=1)

        # Single shared epsilon for both potential outcomes:
        # Y(0)=m0(X)+eps, Y(1)=m0(X)+tau(X)+eps
        # with mild shift-dependent heteroscedastic factor.
        g = 1.0 + mis_s * np.abs(e - 0.5) * 2.0
        z = rng.standard_normal((n, 2))
        eps = (z @ self.Sigma_sqrt.T) * (S * g[:, None])

        Y0 = m0x + eps
        Y1 = m1x + eps
        return Y0, Y1, e, T


def fit_semisynth_generator(X, Y, seed=42):
    rng = np.random.default_rng(seed)
    pca = PCA(n_components=2).fit(X)

    m0 = RandomForestRegressor(
        n_estimators=220,
        min_samples_leaf=10,
        n_jobs=-1,
        random_state=seed
    )
    m0.fit(X, Y)

    resid = Y - m0.predict(X)
    Sigma = np.cov(resid.T)
    eigvals, eigvecs = np.linalg.eigh(Sigma)
    Sigma_sqrt = eigvecs @ np.diag(np.sqrt(np.maximum(eigvals, 1e-8))) @ eigvecs.T

    q25_models, q75_models = [], []
    for j in range(2):
        yj = Y[:, j]
        q25 = GradientBoostingRegressor(loss="quantile", alpha=0.25, n_estimators=120, max_depth=3)
        q75 = GradientBoostingRegressor(loss="quantile", alpha=0.75, n_estimators=120, max_depth=3)
        q25.fit(X, yj)
        q75.fit(X, yj)
        q25_models.append(q25)
        q75_models.append(q75)

    return SemiSynthSTAR(
        m0=m0,
        q25_models=q25_models,
        q75_models=q75_models,
        Sigma_sqrt=Sigma_sqrt,
        a_dir=pca.components_[0],
        b_dir=pca.components_[1],
        tau_scale=0.8,
        misalign_delta=0.6,
    )


# -----------------------------------------------------------
# 3) Experiment
# -----------------------------------------------------------
def run_experiment(
    R_reps=5,
    gammas=(0.0, 0.5, 1.0, 1.5, 2.0, 2.5),
    alphas=(0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50),
    tau_scale=0.8,
    misalign_delta=0.6,
    n_src=4500,
    n_tgt=2000,
    n_grid=600,
    out_dir="outputs_star_semisynth_ci",
):
    ensure_dir(out_dir)
    ensure_dir(os.path.join(out_dir, "figs"))
    ensure_dir(os.path.join(out_dir, "data"))

    X_all, Y_all = load_star()
    idx_z1, idx_z2 = train_test_split(np.arange(len(X_all)), test_size=0.8, random_state=42)

    print("Fitting semi-synthetic generator on Z1 ...")
    gen = fit_semisynth_generator(X_all[idx_z1], Y_all[idx_z1], seed=42)
    X_pool = X_all[idx_z2]
    mu_grid = sample_grid(np.zeros((n_grid, 2)), positive=False)

    rows = []
    print(f"Start STAR semi-synth sensitivity: reps={R_reps}, gammas={list(gammas)}")

    for gamma in gammas:
        print(f"  gamma={gamma}")
        for rep in range(R_reps):
            seed = 10000 * rep + int(100 * gamma) + 17
            rng = np.random.default_rng(seed)

            # Data generation
            idx_exp = rng.choice(len(X_pool), size=n_src + n_tgt, replace=True)
            X_exp = X_pool[idx_exp]
            Y0_exp, Y1_exp, _, T_exp = gen.sample(
                rng, X_exp, gamma=gamma, tau_scale=tau_scale, misalign_delta=misalign_delta
            )
            Y_obs = np.where(T_exp[:, None] == 1, Y1_exp, Y0_exp)

            X_src, X_test = X_exp[:n_src], X_exp[n_src:]
            T_src = T_exp[:n_src]
            Y_src = Y_obs[:n_src]
            Y1_test = Y1_exp[n_src:]

            idx_tr, idx_cal = train_test_split(np.arange(n_src), test_size=0.5, random_state=seed)

            # Propensity model
            prop = LogisticRegression(solver="lbfgs", max_iter=2500)
            prop = CalibratedClassifierCV(prop, method="sigmoid", cv=3)
            prop.fit(X_src[idx_tr], T_src[idx_tr])

            e_cal = clip_prob(prop.predict_proba(X_src[idx_cal])[:, 1], 0.05, 0.95)
            e_test = clip_prob(prop.predict_proba(X_test)[:, 1], 0.05, 0.95)

            # Outcome model (treated arm only)
            rf1 = RandomForestRegressor(
                n_estimators=220,
                min_samples_leaf=10,
                n_jobs=-1,
                random_state=seed
            )
            tr_treated = (T_src[idx_tr] == 1)
            if int(np.sum(tr_treated)) < 50:
                continue
            rf1.fit(X_src[idx_tr][tr_treated], Y_src[idx_tr][tr_treated])

            # Calibration residuals on treated
            cal_treated = (T_src[idx_cal] == 1)
            if int(np.sum(cal_treated)) < 30:
                continue

            X_cal_1 = X_src[idx_cal][cal_treated]
            Y_cal_1 = Y_src[idx_cal][cal_treated]
            mu1_cal = rf1.predict(X_cal_1)
            res_cal_all = Y_cal_1 - mu1_cal

            mu1_test = rf1.predict(X_test)
            res_test = Y1_test - mu1_test

            # Weights: treated-arm correction under shift
            w_cal_raw_all = 1.0 / np.clip(e_cal[cal_treated], 1e-6, None)
            w_test_raw = 1.0 / np.clip(e_test, 1e-6, None)

            # No leakage split: geometry vs score calibration
            idx_geo, idx_score = split_geo_cal(rng, len(res_cal_all))
            res_geo, res_score = res_cal_all[idx_geo], res_cal_all[idx_score]
            w_geo_raw, w_score_raw = w_cal_raw_all[idx_geo], w_cal_raw_all[idx_score]

            # Learn OT geometry
            psi_base = learn_ot_geometry(mu_grid, res_geo, rng, weighted_geo=False)
            w_geo_norm, _ = self_normalize_and_clip(w_geo_raw, lo=0.05, hi=50.0)
            psi_w = learn_ot_geometry(mu_grid, res_geo, rng, weighted_geo=True, w_geo_norm=w_geo_norm)

            # Scores
            s_cal_base = mk_scores(res_score, mu_grid, psi_base)
            s_test_base = mk_scores(res_test, mu_grid, psi_base)
            s_cal_w = mk_scores(res_score, mu_grid, psi_w)
            s_test_w = mk_scores(res_test, mu_grid, psi_w)

            # ESS diagnostic
            w_score_norm, _ = self_normalize_and_clip(w_score_raw, lo=0.05, hi=50.0)
            ess = effective_sample_size(w_score_norm)

            for alpha in alphas:
                target_q = 1.0 - alpha / 2.0
                miss = 1.0 - target_q

                thr_base = conformal_thr_unweighted(s_cal_base, miss)
                cov_base = float(np.mean(s_test_base <= thr_base))

                cov_w = weighted_otcp_pointwise(
                    scores_cal=s_cal_w,
                    w_cal_raw=w_score_raw,
                    scores_test=s_test_w,
                    w_test_raw=w_test_raw,
                    alpha=miss
                )

                rows.append({
                    "gamma": float(gamma),
                    "alpha": float(alpha),
                    "rep": int(rep),
                    "ESS": float(ess),
                    "Method": "Baseline OTCP",
                    "Coverage": float(cov_base),
                })
                rows.append({
                    "gamma": float(gamma),
                    "alpha": float(alpha),
                    "rep": int(rep),
                    "ESS": float(ess),
                    "Method": "Weighted-OTCP",
                    "Coverage": float(cov_w),
                })

    df = pd.DataFrame(rows)
    raw_path = os.path.join(out_dir, "data", "star_results_raw.csv")
    df.to_csv(raw_path, index=False)
    print(f"Saved raw: {raw_path}")
    return df


def summarize_with_ci(df):
    g = df.groupby(["gamma", "alpha", "Method"], as_index=False).agg(
        n=("Coverage", "count"),
        coverage_mean=("Coverage", "mean"),
        coverage_sd=("Coverage", "std"),
        ess_mean=("ESS", "mean"),
        ess_sd=("ESS", "std"),
    )
    g["coverage_sd"] = g["coverage_sd"].fillna(0.0)
    g["ess_sd"] = g["ess_sd"].fillna(0.0)
    g["coverage_ci95"] = 1.96 * g["coverage_sd"] / np.sqrt(np.maximum(g["n"], 1))
    g["ess_ci95"] = 1.96 * g["ess_sd"] / np.sqrt(np.maximum(g["n"], 1))
    return g


# -----------------------------------------------------------
# 4) Plotting
# -----------------------------------------------------------
def _plot_line_with_ci(ax, x, y, ci, color, label, linestyle="-", marker="o", lw=2.4, alpha_fill=0.18):
    ax.plot(x, y, color=color, linestyle=linestyle, marker=marker, linewidth=lw, markersize=5, label=label)
    lo = y - ci
    hi = y + ci
    ax.fill_between(x, lo, hi, color=color, alpha=alpha_fill, linewidth=0)


def plot_coverage_facets(summary, out_pdf):
    alphas = sorted(summary["alpha"].unique())
    n_cols = 3
    n_rows = int(np.ceil(len(alphas) / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15.8, 11.6), sharex=True, sharey=False, facecolor="white")
    axes = np.array(axes).reshape(-1)

    colors = {"Baseline OTCP": "#5f6c7b", "Weighted-OTCP": "#d62828"}
    styles = {"Baseline OTCP": ":", "Weighted-OTCP": "-"}
    markers = {"Baseline OTCP": "s", "Weighted-OTCP": "o"}

    for i, alpha in enumerate(alphas):
        ax = axes[i]
        sub = summary[summary["alpha"] == alpha]
        target = 1.0 - alpha / 2.0

        ax.axhline(target, color="#222222", linestyle="--", linewidth=1.3, alpha=0.85)
        for method in ["Baseline OTCP", "Weighted-OTCP"]:
            s = sub[sub["Method"] == method].sort_values("gamma")
            x = s["gamma"].to_numpy()
            y = s["coverage_mean"].to_numpy()
            ci = s["coverage_ci95"].to_numpy()
            _plot_line_with_ci(
                ax=ax, x=x, y=y, ci=ci,
                color=colors[method], label=method,
                linestyle=styles[method], marker=markers[method],
                lw=2.5 if method == "Weighted-OTCP" else 2.2,
                alpha_fill=0.18 if method == "Weighted-OTCP" else 0.10
            )

        ax.set_title(rf"$\alpha={alpha:.2f}$", fontsize=12)
        ax.set_ylim(max(0.0, target - 0.16), 1.0)
        ax.grid(True, linestyle="-", alpha=0.25)
        if i >= len(alphas) - n_cols:
            ax.set_xlabel(r"Shift strength $\gamma$", fontsize=11.5)
        if i % n_cols == 0:
            ax.set_ylabel("Coverage", fontsize=11.5)
        for sp in ["top", "right"]:
            ax.spines[sp].set_visible(False)

    for k in range(len(alphas), len(axes)):
        axes[k].axis("off")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="center right", bbox_to_anchor=(0.985, 0.5), frameon=False, fontsize=12.5)
    fig.tight_layout(rect=[0, 0, 0.88, 1])
    fig.savefig(out_pdf, dpi=320, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_ess_facets(summary, out_pdf):
    alphas = sorted(summary["alpha"].unique())
    n_cols = 3
    n_rows = int(np.ceil(len(alphas) / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15.8, 11.6), sharex=True, sharey=True, facecolor="white")
    axes = np.array(axes).reshape(-1)

    for i, alpha in enumerate(alphas):
        ax = axes[i]
        s = summary[(summary["alpha"] == alpha) & (summary["Method"] == "Weighted-OTCP")].sort_values("gamma")
        x = s["gamma"].to_numpy()
        y = s["ess_mean"].to_numpy()
        ci = s["ess_ci95"].to_numpy()
        _plot_line_with_ci(
            ax=ax, x=x, y=y, ci=ci,
            color="#1f77b4", label="Weighted-OTCP ESS",
            linestyle="-", marker="o", lw=2.4, alpha_fill=0.16
        )
        ax.set_title(rf"$\alpha={alpha:.2f}$", fontsize=12)
        ax.grid(True, linestyle="-", alpha=0.25)
        if i >= len(alphas) - n_cols:
            ax.set_xlabel(r"Shift strength $\gamma$", fontsize=11.5)
        if i % n_cols == 0:
            ax.set_ylabel("ESS", fontsize=11.5)
        for sp in ["top", "right"]:
            ax.spines[sp].set_visible(False)

    for k in range(len(alphas), len(axes)):
        axes[k].axis("off")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="center right", bbox_to_anchor=(0.985, 0.5), frameon=False, fontsize=12.5)
    fig.tight_layout(rect=[0, 0, 0.88, 1])
    fig.savefig(out_pdf, dpi=320, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    out_dir = "outputs_star_semisynth_ci"
    df = run_experiment(
        R_reps=5,
        gammas=(0.0, 0.5, 1.0, 1.5, 2.0, 2.5),
        alphas=(0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50),
        tau_scale=0.8,
        misalign_delta=0.6,
        n_src=4500,
        n_tgt=2000,
        n_grid=600,
        out_dir=out_dir,
    )
    summary = summarize_with_ci(df)
    summary_path = os.path.join(out_dir, "data", "star_results_summary_ci.csv")
    summary.to_csv(summary_path, index=False)

    cov_pdf = os.path.join(out_dir, "figs", "coverage_facet_star_ci.pdf")
    ess_pdf = os.path.join(out_dir, "figs", "ess_facet_star_ci.pdf")
    plot_coverage_facets(summary, cov_pdf)
    plot_ess_facets(summary, ess_pdf)

    print("Saved:")
    print(summary_path)
    print(cov_pdf)
    print(ess_pdf)


if __name__ == "__main__":
    main()
