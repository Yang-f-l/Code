# ============================================================
#  Ablation experiment for counterfactual prediction (Y0 / Y1)
#  Methods:
#    (1) Baseline OTCP         : unweighted OTCP
#    (2) Weighted-OTCP         : propensity-weighted, pointwise threshold
#    (3) Weighted Elliptical CP: propensity-weighted, Mahalanobis score
#
#  Key design choices:
#    - Strict no-leakage: OT geometry on "geo split", conformal on "cal split".
#    - Weight stabilization: self-normalize (mean=1) + clip [0.05, 20].
#    - Noise: Cross-shape (X-shape) noise to challenge elliptical methods.
#    - Output: Type 1 Font PDFs for academic submission.
# ============================================================

import os
import math
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns

from dataclasses import dataclass
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV

# --- Check: Ensure functions.py exists in the same directory ---
try:
    from functions import sample_grid, learn_psi, RankFunc, get_contourMK
except ImportError:
    raise ImportError("Missing 'functions.py'. Please ensure your OT utility functions are present.")

# ============================================================
# 0) Global configs & Academic Plotting Setup
# ============================================================

# [FIX] Force TrueType fonts (Type 42) which are accepted as Type 1 equivalent
# by most conferences (NeurIPS, ICML, IEEE) to avoid Type 3 bitmap fonts.
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42
matplotlib.rcParams['font.family'] = 'serif'  # Optional: use serif for paper look

CASE_ORDER = [
    "Case 1",
    "Case 2",
    "Case 3",
    "Case 4",
]

METHODS = [
    "OTCP (unweighted)",
    "Weighted-OTCP",
    "Weighted Elliptical CP",
]


def ensure_dir(p):
    os.makedirs(p, exist_ok=True)


# ============================================================
# 1) Utilities: clipping, weighted quantile lookup
# ============================================================

def clip_prob(p, lo=0.05, hi=0.95):
    p = np.asarray(p, float)
    return np.clip(p, lo, hi)


def self_normalize_and_clip(w_raw, lo=0.05, hi=20.0):
    """Self-normalize weights to mean 1, then clip."""
    w_raw = np.asarray(w_raw, float)
    mean_raw = float(np.mean(w_raw))
    w = w_raw / max(mean_raw, 1e-12)
    w = np.clip(w, lo, hi)
    return w, mean_raw


def build_weight_lookup(scores, w_norm):
    """Sort scores, build normalized cumulative weight CDF."""
    s = np.asarray(scores, float)
    w = np.asarray(w_norm, float)
    w = np.clip(w, 1e-12, None)
    idx = np.argsort(s)
    s_sorted = s[idx]
    w_sorted = w[idx]
    cw = np.cumsum(w_sorted)
    sum_w = float(cw[-1])
    cw = cw / sum_w
    return s_sorted, cw, sum_w


def unweighted_conformal_thr(scores, alpha):
    """Standard split conformal upper-quantile."""
    s = np.sort(np.asarray(scores, float))
    n = len(s)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    k = min(max(k, 1), n)
    return float(s[k - 1])


def pointwise_target_level(w_test_norm, sum_w_cal, alpha):
    """Lei-style pointwise level: lvl(x) = (1 + w(x)/sum_w) * (1 - alpha)"""
    return (1.0 + (w_test_norm / max(sum_w_cal, 1e-12))) * (1.0 - alpha)


STABILIZE_LVL = True


def stabilize_level(lvl, alpha):
    if not STABILIZE_LVL:
        return lvl
    lo = alpha / 2.0
    hi = 1.0 - alpha / 2.0
    return np.clip(lvl, lo, hi)


# ============================================================
# 2) Vectorized OT volume
# ============================================================

def compute_volume_vectorized(thr_vec, mu, psi, data_geom, Nmc, seed=0, ksi=0.0):
    thr_vec = np.asarray(thr_vec, float)
    thr_vec = thr_vec[np.isfinite(thr_vec)]
    if thr_vec.size == 0:
        return float("inf")

    rng = np.random.default_rng(seed)

    mins = np.min(data_geom, axis=0)
    maxs = np.max(data_geom, axis=0)
    sides = maxs - mins
    mins = mins - 0.20 * sides
    maxs = maxs + 0.20 * sides
    box_vol = float(np.prod(maxs - mins))

    pts_mc = mins + rng.random((Nmc, data_geom.shape[1])) * (maxs - mins)

    # Note: Use the same ksi as used in calibration
    ranks = RankFunc(pts_mc, mu, psi, ksi=ksi)
    scores_mc = np.linalg.norm(ranks, axis=1)

    scores_sorted = np.sort(scores_mc)
    thr_sorted = np.sort(thr_vec)

    counts = np.searchsorted(scores_sorted, thr_sorted, side="right")
    vols = (counts / float(Nmc)) * box_vol
    return float(np.mean(vols))


# ============================================================
# 3) Propensity models
# ============================================================

class PropensityWrapper:
    def __init__(self, model, cols):
        self.model = model
        self.cols = np.array(cols, dtype=int)

    def predict_proba(self, X):
        Xs = np.asarray(X)[:, self.cols]
        return self.model.predict_proba(Xs)


def fit_propensity_model(X, T, good=True, seed=0):
    X = np.asarray(X)
    T = np.asarray(T).astype(int)

    if not good:
        # Intentionally misspecified: only use first 2 cols
        cols = [0, 1]
        lr = LogisticRegression(max_iter=3000, C=0.03, solver="lbfgs")
        lr.fit(X[:, cols], T)
        return PropensityWrapper(lr, cols)

    # Good model: All cols, calibrated GBM
    base = GradientBoostingClassifier(
        random_state=seed, n_estimators=220, learning_rate=0.06,
        max_depth=3, subsample=0.9
    )
    cal = CalibratedClassifierCV(base, method="sigmoid", cv=3)
    cal.fit(X, T)
    return PropensityWrapper(cal, cols=np.arange(X.shape[1]))


def predict_propensity(model, X):
    p = model.predict_proba(X)[:, 1]
    return clip_prob(p, 0.05, 0.95)


# ============================================================
# 4) DGP: Observational Source + Target
# ============================================================

@dataclass
class DGPConfig:
    dX: int = 6
    kY: int = 2
    prop_clip_lo: float = 0.05
    prop_clip_hi: float = 0.95
    rho: float = 0.35  # base correlation
    mix_m_strength: float = 1.3
    sigma_base: float = 0.35
    sigma_amp: float = 2.8
    sigma_loc: float = 1.6
    sigma_width: float = 0.55
    sigma_x1_amp: float = 0.35  # extra hetero from |x1|
    mu_scale: float = 1.8
    tau_scale: float = 1.2


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def gen_covariates(n, cfg: DGPConfig, rng):
    X = rng.standard_normal((n, cfg.dX))
    # make x0 heavier-tailed to create low-overlap regions
    X[:, 0] = 1.25 * X[:, 0]
    return X


def true_propensity(X, cfg: DGPConfig):
    x0 = X[:, 0]
    x1 = X[:, 1]
    x2 = X[:, 2] if X.shape[1] > 2 else 0.0
    logit = -0.10 + 1.35 * x0 - 0.55 * x1 + 0.30 * x2
    e = sigmoid(logit)
    return clip_prob(e, cfg.prop_clip_lo, cfg.prop_clip_hi)


def make_latent_basis(k, rng):
    V = rng.standard_normal((k, 2))
    Q, _ = np.linalg.qr(V)
    return Q[:, 0], Q[:, 1]


def mean_functions(X, cfg: DGPConfig, v1, v2):
    x0 = X[:, 0]
    x1 = X[:, 1]
    x2 = X[:, 2] if X.shape[1] > 2 else 0.0

    u1 = cfg.mu_scale * (2.0 * np.tanh(0.9 * x0) + 0.6 * (x1 ** 2))
    u2 = cfg.mu_scale * (1.2 * np.cos(0.7 * x1) + 0.35 * np.tanh(x2))

    mu0 = (u1[:, None] * v1[None, :]) + (u2[:, None] * v2[None, :])

    # Heterogeneous Treatment Effect (Tau)
    t1 = cfg.tau_scale * (1.2 + 0.8 * np.tanh(0.8 * x0) + 0.45 * np.sin(0.6 * x1))
    t2 = cfg.tau_scale * (0.35 * np.tanh(0.6 * x2))
    tau = (t1[:, None] * v1[None, :]) + (t2[:, None] * v2[None, :])

    mu1 = mu0 + tau
    return mu0, mu1


def sigma_arm(x0, x1, treated, cfg: DGPConfig):
    # Misalignment: variance peaks where arm is rare
    center = -cfg.sigma_loc if treated else +cfg.sigma_loc
    bump = np.exp(-0.5 * ((x0 - center) / cfg.sigma_width) ** 2)
    sig = cfg.sigma_base + cfg.sigma_amp * bump + cfg.sigma_x1_amp * np.abs(x1)
    return sig


def sample_cross_noise(n, k, cfg: DGPConfig, rng):
    """Generates X-shaped noise, challenging for ellipses."""
    z = rng.standard_normal((n, k))
    scale_long = 2.5
    scale_short = 0.15
    mask = rng.random(n) < 0.5

    # Arm 1: Horizontal-ish
    z[mask, 0] *= scale_long
    z[mask, 1] *= scale_short
    # Arm 2: Vertical-ish
    z[~mask, 0] *= scale_short
    z[~mask, 1] *= scale_long

    # Rotate 45 deg
    theta = np.pi / 4
    c, s = np.cos(theta), np.sin(theta)
    rot = np.array([[c, -s], [s, c]])
    if k >= 2:
        z[:, :2] = z[:, :2] @ rot.T
    return z


def gen_potential_outcomes(X, cfg: DGPConfig, rng, v1, v2):
    mu0, mu1 = mean_functions(X, cfg, v1, v2)
    x0, x1 = X[:, 0], X[:, 1]

    # Use Cross Noise (Non-Elliptical)
    eps_common = sample_cross_noise(len(X), cfg.kY, cfg, rng)
    eta_ind = 0.1
    eps0 = eps_common + eta_ind * rng.standard_normal((len(X), cfg.kY))
    eps1 = eps_common + eta_ind * rng.standard_normal((len(X), cfg.kY))

    sig0 = sigma_arm(x0, x1, False, cfg)
    sig1 = sigma_arm(x0, x1, True, cfg)

    Y0 = mu0 + sig0[:, None] * eps0
    Y1 = mu1 + sig1[:, None] * eps1
    return Y0, Y1


def gen_observational_source(n, cfg: DGPConfig, rng, v1, v2):
    X = gen_covariates(n, cfg, rng)
    e = true_propensity(X, cfg)
    T = rng.binomial(1, e)
    Y0, Y1 = gen_potential_outcomes(X, cfg, rng, v1, v2)
    Yobs = np.where(T[:, None] == 1, Y1, Y0)
    return X, T, Yobs, Y0, Y1, e


def gen_target_population(n, cfg: DGPConfig, rng, v1, v2):
    X = gen_covariates(n, cfg, rng)
    Y0, Y1 = gen_potential_outcomes(X, cfg, rng, v1, v2)
    e = true_propensity(X, cfg)
    return X, Y0, Y1, e


# ============================================================
# 5) Outcome models
# ============================================================

def fit_outcome_models(X_tr, T_tr, Y_tr, e_true_tr, cfg: DGPConfig, mu_good=True, seed=0):
    rf0 = RandomForestRegressor(n_estimators=280, random_state=seed, n_jobs=-1, min_samples_leaf=10)
    rf1 = RandomForestRegressor(n_estimators=280, random_state=seed + 17, n_jobs=-1, min_samples_leaf=10)

    idx0, idx1 = (T_tr == 0), (T_tr == 1)

    if mu_good:
        w0_raw = 1.0 / np.clip(1.0 - e_true_tr[idx0], 1e-6, None)
        w1_raw = 1.0 / np.clip(e_true_tr[idx1], 1e-6, None)
        w0, _ = self_normalize_and_clip(w0_raw, 0.05, 20.0)
        w1, _ = self_normalize_and_clip(w1_raw, 0.05, 20.0)
        rf0.fit(X_tr[idx0], Y_tr[idx0], sample_weight=w0)
        rf1.fit(X_tr[idx1], Y_tr[idx1], sample_weight=w1)
    else:
        rf0.fit(X_tr[idx0], Y_tr[idx0])
        rf1.fit(X_tr[idx1], Y_tr[idx1])
    return rf0, rf1


# ============================================================
# 6) OTCP Calibration
# ============================================================

def mk_scores(resid, mu, psi):
    ranks = RankFunc(resid, mu, psi, ksi=0.0)
    return np.linalg.norm(ranks, axis=1)


def QuantFunc_regularized(u, data, psi_star, ksi=0.1):
    """Soft Inverse Map for visualization."""
    ksi = max(ksi, 1e-6)
    if len(u.shape) == 1:
        scores = (data @ u) - psi_star
        to_max = (scores / ksi)
        to_max = to_max - np.max(to_max)
        weights = np.exp(to_max)
        weights = weights / np.sum(weights)
        res = np.sum(data * weights.reshape(-1, 1), axis=0)
    else:
        scores = (data @ u.T).T - psi_star
        to_max = (scores / ksi)
        to_max = to_max - np.max(to_max, axis=1, keepdims=True)
        weights = np.exp(to_max)
        weights = weights / np.sum(weights, axis=1, keepdims=True)
        res = weights @ data
    return res


def get_contourMK_regularized(Quantile_Treshold, psi_star, data_geom, ksi, N=260):
    contour = []
    angles = 2 * np.pi * np.linspace(0, 1, N)
    for theta in angles:
        us = np.array([np.cos(theta), np.sin(theta)])
        contour.append(us)
    contour = np.array(contour) * Quantile_Treshold
    contourMK = QuantFunc_regularized(contour, data_geom, psi_star, ksi=ksi)
    return contourMK


@dataclass
class ArmCalibOT:
    mu: np.ndarray
    psi: np.ndarray
    psi_star: np.ndarray
    data_geom: np.ndarray
    thr_baseline: float
    scores_sorted: np.ndarray
    cumw_sorted: np.ndarray
    sum_w_cal: float
    mean_w_raw_cal: float
    alpha: float


def calibrate_otcp(resid_all, w_all_raw, alpha, n_grid=450, geo_frac=0.25, seed=0, weighted=False):
    rng = np.random.default_rng(seed)
    resid_all = np.asarray(resid_all, float)
    n = resid_all.shape[0]
    k = resid_all.shape[1]

    perm = rng.permutation(n)
    n_geo = max(20, int(geo_frac * n))
    idx_geo, idx_cal = perm[:n_geo], perm[n_geo:]
    resid_geo_pool, resid_cal = resid_all[idx_geo], resid_all[idx_cal]

    mu = sample_grid(np.zeros((n_grid, k)), positive=False)

    if weighted and (w_all_raw is not None):
        w_geo_raw = np.asarray(w_all_raw, float)[idx_geo]
        w_geo_norm, _ = self_normalize_and_clip(w_geo_raw, 0.05, 20.0)
        p = w_geo_norm / np.sum(w_geo_norm)
        resamp_idx = rng.choice(np.arange(resid_geo_pool.shape[0]), size=resid_geo_pool.shape[0], replace=True, p=p)
        resid_geo = resid_geo_pool[resamp_idx]
    else:
        resid_geo = resid_geo_pool

    psi, psi_star = learn_psi(mu, resid_geo)
    s_cal = mk_scores(resid_cal, mu, psi)
    thr_baseline = unweighted_conformal_thr(s_cal, alpha)

    if weighted and (w_all_raw is not None):
        w_cal_raw = np.asarray(w_all_raw, float)[idx_cal]
        w_cal_norm, mean_w_raw = self_normalize_and_clip(w_cal_raw, 0.05, 20.0)
        s_sorted, cw_sorted, sum_w = build_weight_lookup(s_cal, w_cal_norm)
    else:
        mean_w_raw = 1.0
        s_sorted, cw_sorted, sum_w = build_weight_lookup(s_cal, np.ones_like(s_cal))

    return ArmCalibOT(
        mu=mu, psi=psi, psi_star=psi_star, data_geom=resid_geo,
        thr_baseline=float(thr_baseline),
        scores_sorted=s_sorted, cumw_sorted=cw_sorted, sum_w_cal=float(sum_w),
        mean_w_raw_cal=float(mean_w_raw), alpha=float(alpha)
    )


def eval_otcp_baseline(cal: ArmCalibOT, resid_test):
    s = mk_scores(resid_test, cal.mu, cal.psi)
    return (s <= cal.thr_baseline), cal.thr_baseline


def eval_otcp_weighted(cal: ArmCalibOT, resid_test, w_test_raw):
    s = mk_scores(resid_test, cal.mu, cal.psi)
    w_test_raw = np.asarray(w_test_raw, float)
    w_test_norm = w_test_raw / max(cal.mean_w_raw_cal, 1e-12)
    w_test_norm = np.clip(w_test_norm, 0.05, 20.0)

    lvl = pointwise_target_level(w_test_norm, cal.sum_w_cal, cal.alpha)
    lvl = stabilize_level(lvl, cal.alpha)

    j = np.searchsorted(cal.cumw_sorted, lvl, side="left")
    j = np.clip(j, 0, len(cal.scores_sorted) - 1)
    thr = cal.scores_sorted[j]
    return (s <= thr), thr


# ============================================================
# 7) Weighted Elliptical CP
# ============================================================

@dataclass
class EllipseCalib:
    inv_cov: np.ndarray
    scores_sorted: np.ndarray
    cumw_sorted: np.ndarray
    sum_w_cal: float
    mean_w_raw_cal: float
    alpha: float
    det_inv: float


def safe_inv_cov(C, ridge=1e-6):
    C2 = C + ridge * np.eye(C.shape[0])
    try:
        return np.linalg.inv(C2)
    except np.linalg.LinAlgError:
        return np.linalg.pinv(C2)


def ellipsoidal_score(err, inv_cov):
    E = np.asarray(err, float)
    return np.sqrt(np.sum(E * (E @ inv_cov), axis=1))


def k_ball_volume(k):
    return (math.pi ** (k / 2.0)) / math.gamma(k / 2.0 + 1.0)


def calibrate_ellipse(err_train, err_cal, w_cal_raw, alpha, ridge=1e-6):
    cov = np.cov(np.asarray(err_train).T, bias=False)
    inv_cov = safe_inv_cov(cov, ridge=ridge)
    det_inv = float(max(np.linalg.det(inv_cov), 1e-18))

    w_cal_norm, mean_w_raw = self_normalize_and_clip(w_cal_raw, 0.05, 20.0)
    s_cal = ellipsoidal_score(err_cal, inv_cov)
    s_sorted, cw_sorted, sum_w = build_weight_lookup(s_cal, w_cal_norm)

    return EllipseCalib(
        inv_cov=inv_cov, scores_sorted=s_sorted, cumw_sorted=cw_sorted,
        sum_w_cal=float(sum_w), mean_w_raw_cal=float(np.mean(w_cal_raw)),
        alpha=float(alpha), det_inv=det_inv
    )


def eval_ellipse(cal: EllipseCalib, err_test, w_test_raw):
    s = ellipsoidal_score(err_test, cal.inv_cov)
    w_test_raw = np.asarray(w_test_raw, float)
    w_test_norm = w_test_raw / max(cal.mean_w_raw_cal, 1e-12)
    w_test_norm = np.clip(w_test_norm, 0.05, 20.0)

    lvl = pointwise_target_level(w_test_norm, cal.sum_w_cal, cal.alpha)
    lvl = stabilize_level(lvl, cal.alpha)

    j = np.searchsorted(cal.cumw_sorted, lvl, side="left")
    j = np.clip(j, 0, len(cal.scores_sorted) - 1)
    thr = cal.scores_sorted[j]
    return (s <= thr), thr


def ellipse_volume_from_thr(thr_vec, det_inv, k):
    thr_vec = np.asarray(thr_vec, float)
    thr_vec = thr_vec[np.isfinite(thr_vec)]
    if thr_vec.size == 0: return float("inf")
    Vball = k_ball_volume(k)
    return float(np.mean(Vball * (thr_vec ** k) / math.sqrt(det_inv)))


def ellipse_contour_2d(inv_cov, thr, n=300):
    A = np.asarray(inv_cov, float)
    eigvals, eigvecs = np.linalg.eigh(A)
    eigvals = np.clip(eigvals, 1e-12, None)
    angles = np.linspace(0, 2 * np.pi, n)
    circle = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    scale = (thr / np.sqrt(eigvals))[None, :]
    pts = (circle * scale) @ eigvecs.T
    return pts


# ============================================================
# 8) Plotting (Updated for PDF output)
# ============================================================

def _legend_right(fig, handles, labels, x=1.02):
    fig.legend(handles, labels, loc="center right", frameon=False, bbox_to_anchor=(x, 0.5))


def plot_shift_yspace(Yobs0, Yobs1, Y0_true, Y1_true, outpath, max_pts=2500):
    sns.set_style("whitegrid")
    rng = np.random.default_rng(0)

    def subsample(A, m):
        if A.shape[0] <= m: return A
        return A[rng.choice(A.shape[0], size=m, replace=False)]

    Yobs0, Yobs1 = subsample(Yobs0, max_pts), subsample(Yobs1, max_pts)
    Y0_true, Y1_true = subsample(Y0_true, max_pts), subsample(Y1_true, max_pts)

    c_obs, c_real = "#8ecae6", "#023047"
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.2))

    for ax, yo, yt, t in zip(axes, [Yobs0, Yobs1], [Y0_true, Y1_true], ["Y(0)", "Y(1)"]):
        ax.set_aspect("equal", adjustable="box")
        ax.scatter(yo[:, 0], yo[:, 1], s=8, alpha=0.35, color=c_obs, label=f"Observed {t}")
        ax.scatter(yt[:, 0], yt[:, 1], s=8, alpha=0.45, color=c_real, label=f"True {t}")
        ax.set_title(f"{t} Distribution")
        ax.set_xlabel("Y[0]");
        ax.set_ylabel("Y[1]")

    H, L = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=[0, 0, 0.82, 1])
    _legend_right(fig, H, L, x=0.98)
    fig.savefig(outpath, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_coverage_bars(raw, outpath, alpha_total):
    sns.set_style("whitegrid")
    df = raw.melt(id_vars=["rep", "case", "method", "kY"], value_vars=["covY0", "covY1"],
                  var_name="metric", value_name="coverage")
    df["metric"] = df["metric"].map({"covY0": "Y(0)", "covY1": "Y(1)"})

    fig, axes = plt.subplots(1, 2, figsize=(16.5, 4.6), sharey=True)
    nom = 1 - alpha_total / 2.0
    palette = ["#000000", "#fb8500", "#2a9d8f"]

    for ax, m in zip(axes, ["Y(0)", "Y(1)"]):
        sub = df[df["metric"] == m]
        sns.barplot(data=sub, x="case", y="coverage", hue="method", ax=ax,
                    errorbar="sd", palette=palette)
        ax.axhline(nom, linestyle="--", linewidth=1)
        ax.set_title(f"Coverage for {m}")
        ax.set_ylim(0.0, 1.0)
        ax.get_legend().remove()

    H, L = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=[0, 0, 0.84, 1])
    _legend_right(fig, H, L, x=0.98)
    fig.savefig(outpath, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_volume_bars(raw, outpath):
    sns.set_style("whitegrid")
    df = raw.melt(id_vars=["rep", "case", "method", "kY"], value_vars=["volY0", "volY1"],
                  var_name="metric", value_name="volume")
    df["metric"] = df["metric"].map({"volY0": "Y(0)", "volY1": "Y(1)"})

    fig, axes = plt.subplots(1, 2, figsize=(16.5, 4.6))
    palette = ["#000000", "#fb8500", "#2a9d8f"]

    for ax, m in zip(axes, ["Y(0)", "Y(1)"]):
        sub = df[df["metric"] == m]
        sns.barplot(data=sub, x="case", y="volume", hue="method", ax=ax,
                    errorbar="sd", palette=palette)
        ax.set_title(f"Volume for {m}")
        ax.get_legend().remove()

    H, L = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=[0, 0, 0.84, 1])
    _legend_right(fig, H, L, x=0.98)
    fig.savefig(outpath, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_residual_contours(plot_pack, outpath, max_points=2000):
    if plot_pack is None: return
    Y0t, Y1t = plot_pack["Y0_true"], plot_pack["Y1_true"]
    yhat0, yhat1 = plot_pack["yhat0"], plot_pack["yhat1"]
    R0, R1 = Y0t - yhat0, Y1t - yhat1

    rng = np.random.default_rng(0)
    idx = rng.choice(len(R0), size=min(len(R0), max_points), replace=False)
    R0_plot, R1_plot = R0[idx], R1[idx]

    sns.set_style("whitegrid")
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.2))
    c_scatter, c_base, c_w, c_e = "#023047", "#000000", "#fb8500", "#2a9d8f"

    # Layout: Row=Arm, Col=Method
    methods = ["Baseline OTCP", "Weighted-OTCP", "Weighted Ellipse"]
    contours = [
        [plot_pack["C0_base_res"], plot_pack["C0_w_res"], plot_pack["C0_e_res"]],
        [plot_pack["C1_base_res"], plot_pack["C1_w_res"], plot_pack["C1_e_res"]]
    ]
    colors = [c_base, c_w, c_e]
    data = [R0_plot, R1_plot]

    for r in range(2):
        for c in range(3):
            ax = axes[r, c]
            ax.set_aspect("equal", adjustable="datalim")
            ax.scatter(data[r][:, 0], data[r][:, 1], s=6, alpha=0.3, color=c_scatter, label="Test Resid")
            ax.scatter([0], [0], c='red', marker='+', s=100)

            C = contours[r][c]
            if C is not None:
                ax.plot(C[:, 0], C[:, 1], lw=2.5, color=colors[c], label="Pred Region")

            ax.set_title(f"Y({r}) - {methods[c]}")

    H, L = axes[0, 1].get_legend_handles_labels()
    fig.legend(H, L, loc="center right", bbox_to_anchor=(0.98, 0.5))
    fig.tight_layout(rect=[0, 0, 0.85, 1])
    fig.savefig(outpath, dpi=300, bbox_inches="tight")
    plt.close(fig)


# ============================================================
# 9) Single Replicate Logic
# ============================================================

def run_one(rep_seed, cfg, n_src, n_tgt, alpha_total, n_grid, geo_frac, Nmc_vol,
            contour_case, contour_point_index):
    rng = np.random.default_rng(rep_seed)
    v1, v2 = make_latent_basis(cfg.kY, rng)

    # Data Gen
    Xs, Ts, Ys, Y0s, Y1s, e_s = gen_observational_source(n_src, cfg, rng, v1, v2)
    Xt, Y0t, Y1t, e_t = gen_target_population(n_tgt, cfg, rng, v1, v2)

    # Split
    idx_tr, idx_cal = train_test_split(np.arange(n_src), test_size=0.5, random_state=rep_seed)
    X_tr, T_tr, Y_tr, e_tr = Xs[idx_tr], Ts[idx_tr], Ys[idx_tr], e_s[idx_tr]
    X_cal, T_cal, Y_cal = Xs[idx_cal], Ts[idx_cal], Ys[idx_cal]

    # Propensity Models
    prop_good = fit_propensity_model(X_tr, T_tr, good=True, seed=rep_seed + 11)
    prop_bad = fit_propensity_model(X_tr, T_tr, good=False, seed=rep_seed + 13)

    # Pre-compute propensity
    ps_map = {
        'good': (predict_propensity(prop_good, X_cal), predict_propensity(prop_good, Xt)),
        'bad': (predict_propensity(prop_bad, X_cal), predict_propensity(prop_bad, Xt))
    }

    Yobs0, Yobs1 = Y_tr[T_tr == 0], Y_tr[T_tr == 1]
    alpha_arm = alpha_total / 2.0
    rows, plot_pack = [], None

    for case in CASE_ORDER:
        w_good = ("Case 1" in case) or ("Case 3" in case)
        mu_good = ("Case 1" in case) or ("Case 2" in case)

        m0, m1 = fit_outcome_models(X_tr, T_tr, Y_tr, e_tr, cfg, mu_good=mu_good, seed=rep_seed + 101)

        yhat0_cal, yhat1_cal = m0.predict(X_cal), m1.predict(X_cal)
        yhat0_tst, yhat1_tst = m0.predict(Xt), m1.predict(Xt)

        R0_cal = Y_cal[T_cal == 0] - yhat0_cal[T_cal == 0]
        R1_cal = Y_cal[T_cal == 1] - yhat1_cal[T_cal == 1]
        R0_tr = Y_tr[T_tr == 0] - m0.predict(X_tr[T_tr == 0])
        R1_tr = Y_tr[T_tr == 1] - m1.predict(X_tr[T_tr == 1])
        R0_tst, R1_tst = Y0t - yhat0_tst, Y1t - yhat1_tst

        # Weight Selection
        ehat_cal, ehat_tst = ps_map['good'] if w_good else ps_map['bad']

        # Raw IPW
        w_cal_raw = np.where(T_cal == 1, 1. / np.clip(ehat_cal, 1e-6, None), 1. / np.clip(1. - ehat_cal, 1e-6, None))
        w_tst_t1 = 1.0 / np.clip(ehat_tst, 1e-6, None)
        w_tst_t0 = 1.0 / np.clip(1.0 - ehat_tst, 1e-6, None)
        W0_raw, W1_raw = w_cal_raw[T_cal == 0], w_cal_raw[T_cal == 1]

        # --- Method 1: Baseline OTCP ---
        cal0 = calibrate_otcp(R0_cal, None, alpha_arm, n_grid, geo_frac, rep_seed + 2001, False)
        cal1 = calibrate_otcp(R1_cal, None, alpha_arm, n_grid, geo_frac, rep_seed + 3001, False)
        h0, t0 = eval_otcp_baseline(cal0, R0_tst)
        h1, t1 = eval_otcp_baseline(cal1, R1_tst)
        v0 = compute_volume_vectorized([t0], cal0.mu, cal0.psi, cal0.data_geom, Nmc_vol, rep_seed + 1)
        v1 = compute_volume_vectorized([t1], cal1.mu, cal1.psi, cal1.data_geom, Nmc_vol, rep_seed + 2)
        rows.append(dict(rep=rep_seed, kY=cfg.kY, case=case, method=METHODS[0],
                         covY0=np.mean(h0), covY1=np.mean(h1), volY0=v0, volY1=v1))

        # --- Method 2: Weighted-OTCP ---
        cal0w = calibrate_otcp(R0_cal, W0_raw, alpha_arm, n_grid, geo_frac, rep_seed + 4001, True)
        cal1w = calibrate_otcp(R1_cal, W1_raw, alpha_arm, n_grid, geo_frac, rep_seed + 5001, True)
        h0w, t0w = eval_otcp_weighted(cal0w, R0_tst, w_tst_t0)
        h1w, t1w = eval_otcp_weighted(cal1w, R1_tst, w_tst_t1)
        v0w = compute_volume_vectorized(t0w, cal0w.mu, cal0w.psi, cal0w.data_geom, Nmc_vol, rep_seed + 11)
        v1w = compute_volume_vectorized(t1w, cal1w.mu, cal1w.psi, cal1w.data_geom, Nmc_vol, rep_seed + 12)
        rows.append(dict(rep=rep_seed, kY=cfg.kY, case=case, method=METHODS[1],
                         covY0=np.mean(h0w), covY1=np.mean(h1w), volY0=v0w, volY1=v1w))

        # --- Method 3: Weighted Ellipse ---
        ell0 = calibrate_ellipse(R0_tr, R0_cal, W0_raw, alpha_arm)
        ell1 = calibrate_ellipse(R1_tr, R1_cal, W1_raw, alpha_arm)
        h0e, t0e = eval_ellipse(ell0, R0_tst, w_tst_t0)
        h1e, t1e = eval_ellipse(ell1, R1_tst, w_tst_t1)
        v0e = ellipse_volume_from_thr(t0e, ell0.det_inv, cfg.kY)
        v1e = ellipse_volume_from_thr(t1e, ell1.det_inv, cfg.kY)
        rows.append(dict(rep=rep_seed, kY=cfg.kY, case=case, method=METHODS[2],
                         covY0=np.mean(h0e), covY1=np.mean(h1e), volY0=v0e, volY1=v1e))

        # --- Contours (Only for kY=2, one case) ---
        if (cfg.kY == 2) and (case == contour_case) and (plot_pack is None):
            # Median thresholds for visualization
            t0b_val, t1b_val = float(t0), float(t1)
            t0w_med, t1w_med = np.nanmedian(t0w), np.nanmedian(t1w)
            t0e_med, t1e_med = np.nanmedian(t0e), np.nanmedian(t1e)

            # Use ksi=0.05 for smooth viz
            ksi_viz = 0.05

            pp = dict(
                Y0_true=Y0t, Y1_true=Y1t, yhat0=yhat0_tst, yhat1=yhat1_tst,
                C0_base_res=get_contourMK(t0b_val, cal0.psi_star, cal0.data_geom),
                C1_base_res=get_contourMK(t1b_val, cal1.psi_star, cal1.data_geom),
                C0_w_res=get_contourMK_regularized(t0w_med, cal0w.psi_star, cal0w.data_geom, ksi=ksi_viz),
                C1_w_res=get_contourMK_regularized(t1w_med, cal1w.psi_star, cal1w.data_geom, ksi=ksi_viz),
                C0_e_res=ellipse_contour_2d(ell0.inv_cov, t0e_med),
                C1_e_res=ellipse_contour_2d(ell1.inv_cov, t1e_med)
            )
            plot_pack = pp

    shift_pack = dict(Yobs0=Yobs0, Yobs1=Yobs1, Y0_true=Y0t, Y1_true=Y1t)
    return pd.DataFrame(rows), shift_pack, plot_pack


# ============================================================
# 10) Main Runner
# ============================================================

def run_mc(R, cfg, **kwargs):
    frames, sp, pp = [], None, None
    for r in range(R):
        df, s, p = run_one(rep_seed=r, cfg=cfg, **kwargs)
        frames.append(df)
        if r == 0: sp, pp = s, p
        print(f"Finished rep {r + 1}/{R}")

    raw = pd.concat(frames, ignore_index=True)
    summ = raw.groupby(["kY", "method", "case"]).agg(
        n=("rep", "count"),
        covY0_mean=("covY0", "mean"), covY1_mean=("covY1", "mean"),
        volY0_mean=("volY0", "mean"), volY1_mean=("volY1", "mean"),
        covY0_sd=("covY0", "std"), covY1_sd=("covY1", "std"),
        volY0_sd=("volY0", "std"), volY1_sd=("volY1", "std"),
    ).reset_index()
    return raw, summ, sp, pp


if __name__ == "__main__":
    ensure_dir("outputs")
    ensure_dir("figs")

    R = 20
    alpha_total = 0.20
    n_src, n_tgt = 12000, 4000
    n_grid = 1200
    geo_frac = 0.5
    Nmc_vol = 25000

    for kY in [2, 4]:
        print(f"\nRunning for kY={kY}...")
        cfg = DGPConfig(dX=6, kY=kY)
        raw, summ, sp, pp = run_mc(
            R=R, cfg=cfg,
            n_src=n_src, n_tgt=n_tgt, alpha_total=alpha_total,
            n_grid=n_grid, geo_frac=geo_frac, Nmc_vol=Nmc_vol,
            contour_case="Case 1", contour_point_index=0
        )

        raw.to_csv(f"outputs/raw_k{kY}.csv", index=False)
        summ.to_csv(f"outputs/summary_k{kY}.csv", index=False)

        # [FIX] All output paths changed to .pdf for Type 1 font support
        if kY == 2:
            plot_shift_yspace(sp["Yobs0"], sp["Yobs1"], sp["Y0_true"], sp["Y1_true"],
                              f"figs/shift_k{kY}.pdf")
            if pp:
                plot_residual_contours(pp, f"figs/yspace_contours_k2.pdf")

        plot_coverage_bars(raw, f"figs/coverage_k{kY}.pdf", alpha_total)
        plot_volume_bars(raw, f"figs/volume_k{kY}.pdf")
