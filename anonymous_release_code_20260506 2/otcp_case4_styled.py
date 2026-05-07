"""
    "Case 1",
    "Case 2: Robustness I (w bad, mu good)",
    "Case 3: Robustness II (w good, mu bad)",
    "Case 4: Both Bad"
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.lines import Line2D
import sys

from dataclasses import dataclass
from sklearn.model_selection import train_test_split
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression

# ---- your OT/MK tools ----
sys.path.append('../Conformal_Prediction')
from functions import sample_grid, learn_psi, RankFunc, get_contourMK, get_volume_QR


# ============================================================
# 0) Global configs
# ============================================================

CASE_ORDER = [
    "Case 1",
    "Case 2",
    "Case 3",
    "Case 4",
]

METHODS = [
    "Baseline",
    "Proposed",
]

CASE_LABELS = {
    "Case 1": "Case 1",
    "Case 2": "Case 2",
    "Case 3": "Case 3",
    "Case 4": "Case 4",
}

METHOD_COLORS = {
    "Baseline": "#2F6DA5",
    "Proposed": "#D62828",
}
POINT_COLOR = "#5E6C84"
GRID_COLOR = "#E6E8ED"

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "font.size": 12,
    "axes.titlesize": 14,
    "axes.labelsize": 13,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 11,
})


def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)


# ============================================================
# 1) Numeric utilities
# ============================================================

def weighted_quantile(values, weights, q):
    v = np.asarray(values, float)
    w = np.asarray(weights, float)
    w = np.clip(w, 1e-12, None)

    idx = np.argsort(v)
    v = v[idx]
    w = w[idx]
    cw = np.cumsum(w) / np.sum(w)

    q = float(q)
    if q <= 0.0:
        return float(v[0])
    if q >= 1.0:
        return float(v[-1])

    j = np.searchsorted(cw, q, side="left")
    j = min(max(j, 0), len(v) - 1)
    return float(v[j])


def self_normalize_and_truncate(w_raw, lo=0.05, hi=20.0):
    w_raw = np.asarray(w_raw, float)
    mean_raw = float(np.mean(w_raw))
    w = w_raw / max(mean_raw, 1e-12)
    w = np.clip(w, lo, hi)
    return w, mean_raw


def split_conformal_quantile_unweighted(scores, q):
    """
    Split conformal empirical quantile with (n+1) correction.
    q in [0,1].
    """
    s = np.sort(np.asarray(scores, float))
    n = len(s)
    k = int(np.ceil((n + 1) * q))
    k = min(max(k, 1), n)
    return float(s[k - 1])



# ============================================================
# 2) DGP (covariates + potential outcomes)
# ============================================================

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def gaussian_bump(x, center, width):
    return np.exp(-0.5 * ((x - center) / width) ** 2)


def gen_covariates(n, d, rng, mode="source",
                   x0_source_sd=0.9,
                   x0_target_mix=0.5,
                   x0_target_left=0.5,
                   x0_target_right=0.5,
                   x0_target_sd=0.8,
                   x_rest_shift=0.8,
                   p_shift=2):
    """
    X0: source ~ N(0, sd^2)
        target ~ mixture of N(left,sd^2) and N(right,sd^2)
    X_rest: standard normal; target mean shift in first p_shift dims
    """
    if mode == "source":
        x0 = rng.normal(0.0, x0_source_sd, size=n)
    else:
        u = rng.random(n) < x0_target_mix
        x0 = np.empty(n)
        x0[u] = rng.normal(x0_target_left, x0_target_sd, size=u.sum())
        x0[~u] = rng.normal(x0_target_right, x0_target_sd, size=(~u).sum())

    X_rest = rng.standard_normal((n, d - 1))
    if mode == "target":
        X_rest[:, :p_shift] += x_rest_shift

    return np.column_stack([x0, X_rest])


def gen_potential_outcomes(X, rng,
                           k=2,
                           rho=0.4,
                           mu_strength=1.2,
                           sig_base=0.25,
                           sig_amp=3.0,
                           sig_width=0.35,
                           sig1_center=0.5,
                           sig0_center=0.5):
    """
    Arm-specific heteroscedasticity aligned to arm rarity:
      e(x) increases with x0 -> treated rare at negative x0.
      sigma1 peak at negative x0; sigma0 peak at positive x0.
    """
    n, d = X.shape
    x0 = X[:, 0]
    x1 = X[:, 1]

    # propensity (true, only used for generating observational source)
    logit = -0.2 + 1.1 * x0
    e_true = sigmoid(logit)

    # mean functions
    mu0_scalar = 2.0 * np.sin(np.pi * 0.35 * x0) + mu_strength * (x1 ** 2)
    tau_scalar = 1.0 + 0.7 * np.tanh(x0) + 0.4 * np.tanh(x1)

    mu0 = np.tile(mu0_scalar[:, None], (1, k))
    mu1 = np.tile((mu0_scalar + tau_scalar)[:, None], (1, k))

    # heteroscedastic scales
    sig1 = sig_base + sig_amp * gaussian_bump(x0, sig1_center, sig_width)
    sig0 = sig_base + sig_amp * gaussian_bump(x0, sig0_center, sig_width)

    # correlated k-dim noise
    Sigma = (1 - rho) * np.eye(k) + rho * np.ones((k, k))
    eps0 = rng.multivariate_normal(np.zeros(k), Sigma, size=n)
    eps1 = rng.multivariate_normal(np.zeros(k), Sigma, size=n)

    Y0 = mu0 + sig0[:, None] * eps0
    Y1 = mu1 + sig1[:, None] * eps1
    return Y0, Y1, e_true


def gen_observational_source(n, d, k, rng, cov_kwargs, out_kwargs):
    X = gen_covariates(n, d, rng, mode="source", **cov_kwargs)
    Y0, Y1, e_true = gen_potential_outcomes(X, rng, k=k, **out_kwargs)
    T = rng.binomial(1, e_true)
    Yobs = np.where(T[:, None] == 1, Y1, Y0)
    return X, T, Yobs, Y0, Y1, e_true


def gen_target_population(n, d, k, rng, cov_kwargs, out_kwargs):
    X = gen_covariates(n, d, rng, mode="target", **cov_kwargs)
    Y0, Y1, e_true = gen_potential_outcomes(X, rng, k=k, **out_kwargs)
    return X, Y0, Y1, e_true


# ============================================================
# 3) Prob models: propensity + domain-ratio (calibrated)
# ============================================================

@dataclass
class ProbModel:
    clf: object

    def proba(self, X):
        p = self.clf.predict_proba(X)[:, 1]
        return np.clip(p, 1e-4, 1 - 1e-4)


def fit_propensity_model(X, T, seed=0, good=True):
    if good:
        base = GradientBoostingClassifier(random_state=seed, n_estimators=200, max_depth=3)
        clf = CalibratedClassifierCV(base, method="sigmoid", cv=3)
    else:
        base = LogisticRegression(max_iter=2000, C=0.02, solver="lbfgs")
        clf = CalibratedClassifierCV(base, method="sigmoid", cv=3)

    clf.fit(X, T)
    return ProbModel(clf)


def fit_domain_ratio_model(X_src, X_tgt, seed=0, good=True, max_train=12000):
    """
    Domain classifier for density ratio r(x)=q(x)/p(x) up to a constant.
    We use calibrated probabilities to avoid overconfident odds blow-up.
    """
    rng = np.random.default_rng(seed)

    ns, nt = len(X_src), len(X_tgt)
    m = min(ns, nt, max_train)

    idx_s = rng.choice(ns, size=m, replace=False)
    idx_t = rng.choice(nt, size=m, replace=False)

    X = np.vstack([X_src[idx_s], X_tgt[idx_t]])
    y = np.hstack([np.zeros(m), np.ones(m)])

    if good:
        base = GradientBoostingClassifier(random_state=seed, n_estimators=300, max_depth=3)
        clf = CalibratedClassifierCV(base, method="sigmoid", cv=3)
    else:
        base = LogisticRegression(max_iter=2000, C=0.02, solver="lbfgs")
        clf = CalibratedClassifierCV(base, method="sigmoid", cv=3)

    clf.fit(X, y)
    model = ProbModel(clf)

    # balanced training => constant factor cancels after self-normalization
    prior_correction = 1.0
    return model, prior_correction


def density_ratio_raw(X, dom_model: ProbModel, prior_corr=1.0):
    """
    r(x) = q/p proportional to odds(P(domain=1|x)).
    Constant factor cancels after self-normalization.
    """
    p = dom_model.proba(X)
    odds = p / (1.0 - p)
    return odds * prior_corr


def ipw_weights_raw(X, e_model: ProbModel, dom_model: ProbModel, prior_corr=1.0, clip_e=(0.05, 0.95)):
    """
    Counterfactual / selection-corrected weights for conformal:
      w1(x) ∝ r(x)/e(x)
      w0(x) ∝ r(x)/(1-e(x))
    """
    e = np.clip(e_model.proba(X), clip_e[0], clip_e[1])
    r = density_ratio_raw(X, dom_model, prior_corr)

    w1 = r / e
    w0 = r / (1.0 - e)
    return w0, w1


# ============================================================
# 4) Outcome models: μ-good uses r(x) only (NOT IPW)
# ============================================================

def fit_outcome_models(X_tr, Y_tr, T_tr, r_tr_raw, seed=0, good=True):
    """
    μ-good: weighted regression with density ratio r(x)=q/p (covariate shift correction).
    μ-bad : unweighted regression (and weaker model).
    """
    if good:
        m0 = RandomForestRegressor(
            n_estimators=300, random_state=seed, n_jobs=-1,
            min_samples_leaf=8, max_depth=14
        )
        m1 = RandomForestRegressor(
            n_estimators=300, random_state=seed, n_jobs=-1,
            min_samples_leaf=8, max_depth=14
        )

        r_tr, _ = self_normalize_and_truncate(r_tr_raw, lo=0.05, hi=20.0)
        w0 = r_tr[T_tr == 0]
        w1 = r_tr[T_tr == 1]

        m0.fit(X_tr[T_tr == 0], Y_tr[T_tr == 0], sample_weight=w0)
        m1.fit(X_tr[T_tr == 1], Y_tr[T_tr == 1], sample_weight=w1)
    else:
        m0 = LinearRegression()
        m1 = LinearRegression()
        m0.fit(X_tr[T_tr == 0], Y_tr[T_tr == 0])
        m1.fit(X_tr[T_tr == 1], Y_tr[T_tr == 1])

    return m0, m1


# ============================================================
# 5) OTCP calibration (NO leakage): geometry split
# ============================================================

@dataclass
class ArmCalib:
    mu_grid: np.ndarray
    psi: np.ndarray
    psi_star: np.ndarray
    resid_geom: np.ndarray
    scores_cal: np.ndarray
    w_cal: np.ndarray
    mean_w_raw: float
    sum_w_cal: float


def mk_scores(resid, mu_grid, psi, ksi=0):
    ranks = RankFunc(resid, mu_grid, psi, ksi=ksi)
    return np.linalg.norm(ranks, axis=1)


def calibrate_arm_otcp(resid_all, w_raw_all, seed,
                       geom_frac=0.3, max_geom=500, ksi=0):
    rng = np.random.default_rng(seed)

    n = len(resid_all)
    idx = np.arange(n)
    rng.shuffle(idx)

    m_geom = min(max_geom, int(np.floor(geom_frac * n)))
    m_geom = max(m_geom, 60)
    idx_geom = idx[:m_geom]
    idx_cal = idx[m_geom:]

    resid_geom = resid_all[idx_geom]
    resid_cal = resid_all[idx_cal]
    w_raw_cal = w_raw_all[idx_cal]

    # normalize+truncate weights on CALIBRATION part only
    w_cal, mean_w_raw = self_normalize_and_truncate(w_raw_cal, lo=0.05, hi=20.0)
    sum_w_cal = float(np.sum(w_cal))

    # learn OT geometry on GEOMETRY part only (no leakage)
    mu_grid = sample_grid(resid_geom, positive=False)
    psi, psi_star = learn_psi(mu_grid, resid_geom)

    scores_cal = mk_scores(resid_cal, mu_grid, psi, ksi=ksi)

    return ArmCalib(
        mu_grid=mu_grid,
        psi=psi,
        psi_star=psi_star,
        resid_geom=resid_geom,
        scores_cal=scores_cal,
        w_cal=w_cal,
        mean_w_raw=mean_w_raw,
        sum_w_cal=sum_w_cal
    )


def pointwise_threshold_weighted(scores_cal, w_cal, w_test, alpha):
    """
    Algorithm-1 style pointwise level:
      level = (1-alpha) * (1 + w_test / sum_w_cal)
    and if level >= 1 => +infty (full set).
    """
    sum_w = float(np.sum(w_cal))
    w_test = float(w_test)

    level = (1.0 - alpha / 2.0) * (1.0 + w_test / max(sum_w, 1e-12))

    if level >= 1.0:
        return np.inf

    return weighted_quantile(scores_cal, w_cal, level)


def eval_arm_membership(cal: ArmCalib, resid_test, w_test_raw, method, alpha, ksi=0):
    scores_test = mk_scores(resid_test, cal.mu_grid, cal.psi, ksi=ksi)

    if method == METHODS[0]:
        q_hi = 1.0 - alpha / 2.0
        thr = split_conformal_quantile_unweighted(cal.scores_cal, q_hi)

        return scores_test <= thr, np.full(len(scores_test), thr, dtype=float)

    # Proposed: scale by calibration raw mean, then truncate
    w_test = np.asarray(w_test_raw, float) / max(cal.mean_w_raw, 1e-12)
    w_test = np.clip(w_test, 0.05, 20.0)

    thr_vec = np.empty(len(scores_test), dtype=float)
    for i in range(len(scores_test)):
        thr_vec[i] = pointwise_threshold_weighted(cal.scores_cal, cal.w_cal, w_test[i], alpha)

    hit = scores_test <= thr_vec
    return hit, thr_vec


# ============================================================
# 6) Minkowski ITE (k=2 only) for coverage + volume
# ============================================================

def convex_hull_vertices(points):
    from scipy.spatial import ConvexHull
    pts = np.asarray(points, float)
    if pts.shape[0] < 3:
        return pts
    hull = ConvexHull(pts)
    return pts[hull.vertices]


def polygon_area(poly):
    P = np.asarray(poly, float)
    if len(P) < 3:
        return 0.0
    x = P[:, 0]
    y = P[:, 1]
    return 0.5 * np.abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def minkowski_sum_hull(P, Q):
    P = np.asarray(P, float)
    Q = np.asarray(Q, float)
    sums = (P[:, None, :] + Q[None, :, :]).reshape(-1, 2)
    return convex_hull_vertices(sums)


def residual_set_polygon(cal: ArmCalib, thr, N=240):
    contour = get_contourMK(thr, cal.psi_star, cal.resid_geom, N=N)
    return convex_hull_vertices(contour)


def ite_membership_minkowski(cal0, thr0, cal1, thr1, r_tau):
    from matplotlib.path import Path

    S0 = residual_set_polygon(cal0, thr0)
    S1 = residual_set_polygon(cal1, thr1)
    D = minkowski_sum_hull(S1, -S0)

    hit = Path(D, closed=True).contains_points(r_tau)
    vol = polygon_area(D)
    return hit, vol


# ============================================================
# 7) One replicate: 4 cases × 2 methods
# ============================================================

def run_one(seed=0,
            n_src=12000,
            n_tgt=6000,
            d=6,
            k=2,
            alpha_ite=0.20,
            geom_frac=0.30,
            max_geom=500,
            ksi=0,
            cov_kwargs=None,
            out_kwargs=None,
            return_vis=False):
    """
    ITE target 0.90 => Bonferroni => arm target 0.95 => alpha_arm=0.05
    """
    cov_kwargs = {} if cov_kwargs is None else cov_kwargs
    out_kwargs = {} if out_kwargs is None else out_kwargs

    rng = np.random.default_rng(seed)

    # --- data ---
    Xs, Ts, Ys, _, _, _ = gen_observational_source(n_src, d, k, rng, cov_kwargs, out_kwargs)
    Xt, Y0t, Y1t, _ = gen_target_population(n_tgt, d, k, rng, cov_kwargs, out_kwargs)

    # --- split source into train vs pool (no leakage) ---
    idx_tr, idx_pool = train_test_split(np.arange(n_src), test_size=0.50, random_state=seed)
    X_tr, T_tr, Y_tr = Xs[idx_tr], Ts[idx_tr], Ys[idx_tr]
    X_pool, T_pool, Y_pool = Xs[idx_pool], Ts[idx_pool], Ys[idx_pool]

    alpha_arm = alpha_ite / 2.0  # 0.05

    # --- GOOD models (fit on training only) ---
    e_good = fit_propensity_model(X_tr, T_tr, seed=seed, good=True)
    dom_good, corr_good = fit_domain_ratio_model(X_tr, Xt, seed=seed, good=True)

    r_tr_good_raw = density_ratio_raw(X_tr, dom_good, corr_good)
    r_pool_good_raw = density_ratio_raw(X_pool, dom_good, corr_good)

    w0_pool_good_raw, w1_pool_good_raw = ipw_weights_raw(X_pool, e_good, dom_good, corr_good)
    w0_test_good_raw, w1_test_good_raw = ipw_weights_raw(Xt, e_good, dom_good, corr_good)

    # --- BAD models (fit on training only) ---
    e_bad = fit_propensity_model(X_tr, T_tr, seed=seed + 1, good=False)
    dom_bad, corr_bad = fit_domain_ratio_model(X_tr, Xt, seed=seed + 1, good=False)

    r_tr_bad_raw = density_ratio_raw(X_tr, dom_bad, corr_bad)
    r_pool_bad_raw = density_ratio_raw(X_pool, dom_bad, corr_bad)

    w0_pool_bad_raw, w1_pool_bad_raw = ipw_weights_raw(X_pool, e_bad, dom_bad, corr_bad)
    w0_test_bad_raw, w1_test_bad_raw = ipw_weights_raw(Xt, e_bad, dom_bad, corr_bad)

    # Light optimization: two mu settings are reused across 4 cases.
    model_cache = {}
    resid_cache = {}
    X0p = X_pool[T_pool == 0]
    X1p = X_pool[T_pool == 1]

    for mu_good in [True, False]:
        m0, m1 = fit_outcome_models(
            X_tr, Y_tr, T_tr,
            r_tr_raw=r_tr_good_raw,
            seed=seed,
            good=mu_good
        )
        model_cache[mu_good] = (m0, m1)
        resid_cache[mu_good] = dict(
            R0_all=Y_pool[T_pool == 0] - m0.predict(X0p),
            R1_all=Y_pool[T_pool == 1] - m1.predict(X1p),
            Rt0=Y0t - m0.predict(Xt),
            Rt1=Y1t - m1.predict(Xt),
            tau_hat=m1.predict(Xt) - m0.predict(Xt),
        )

    rows = []
    vis = {} if return_vis else None

    for case in CASE_ORDER:
        w_good = ("Case 1" in case) or ("Case 3" in case)
        mu_good = ("Case 1" in case) or ("Case 2" in case)

        m0, m1 = model_cache[mu_good]
        R0_all = resid_cache[mu_good]["R0_all"]
        R1_all = resid_cache[mu_good]["R1_all"]

        # --- choose weight quality for conformal (case dependent) ---
        if w_good:
            w0_pool_raw = w0_pool_good_raw[T_pool == 0]
            w1_pool_raw = w1_pool_good_raw[T_pool == 1]
            w0_test_raw = w0_test_good_raw
            w1_test_raw = w1_test_good_raw
        else:
            w0_pool_raw = w0_pool_bad_raw[T_pool == 0]
            w1_pool_raw = w1_pool_bad_raw[T_pool == 1]
            w0_test_raw = w0_test_bad_raw
            w1_test_raw = w1_test_bad_raw

        # --- calibrate OTCP per arm (no leakage inside) ---
        cal0 = calibrate_arm_otcp(R0_all, w0_pool_raw, seed, geom_frac, max_geom, ksi=ksi)
        cal1 = calibrate_arm_otcp(R1_all, w1_pool_raw, seed, geom_frac, max_geom, ksi=ksi)

        # --- test residuals ---
        Rt0 = resid_cache[mu_good]["Rt0"]
        Rt1 = resid_cache[mu_good]["Rt1"]

        # --- ITE residual ---
        tau_true = Y1t - Y0t
        tau_hat = resid_cache[mu_good]["tau_hat"]
        r_tau = tau_true - tau_hat

        for method in METHODS:
            hit0, thr0_vec = eval_arm_membership(cal0, Rt0, w0_test_raw, method, alpha_arm, ksi=ksi)
            hit1, thr1_vec = eval_arm_membership(cal1, Rt1, w1_test_raw, method, alpha_arm, ksi=ksi)

            covY0 = float(np.mean(hit0))
            covY1 = float(np.mean(hit1))

            # summarize thresholds for volume (median finite)
            if method == METHODS[0]:
                thr0 = float(np.unique(thr0_vec)[0])
                thr1 = float(np.unique(thr1_vec)[0])
            else:
                thr0 = float(np.nanmedian(np.where(np.isfinite(thr0_vec), thr0_vec, np.nan)))
                thr1 = float(np.nanmedian(np.where(np.isfinite(thr1_vec), thr1_vec, np.nan)))

            # residual-set volumes for Y0 and Y1
            volY0 = float(get_volume_QR(thr0, cal0.mu_grid, cal0.psi, cal0.resid_geom, N=15000)) if np.isfinite(thr0) else np.inf
            volY1 = float(get_volume_QR(thr1, cal1.mu_grid, cal1.psi, cal1.resid_geom, N=15000)) if np.isfinite(thr1) else np.inf

            # ITE (k=2 Minkowski)
            if k != 2:
                covITE = float(np.mean(hit0 & hit1))
                volITE = np.nan
            else:
                if (not np.isfinite(thr0)) or (not np.isfinite(thr1)):
                    covITE = 1.0
                    volITE = np.inf
                else:
                    hit_tau, volITE = ite_membership_minkowski(cal0, thr0, cal1, thr1, r_tau)
                    covITE = float(np.mean(hit_tau))

            rows.append(dict(
                rep=seed,
                case=case,
                method=method,
                covY0=covY0,
                covY1=covY1,
                covITE=covITE,
                volY0=volY0,
                volY1=volY1,
                volITE=volITE
            ))

            if return_vis and method == METHODS[0]:
                vis[(case, method)] = dict(
                    points=Rt1,
                    contour=get_contourMK(float(thr1), cal1.psi_star, cal1.resid_geom, N=280),
                )
            if return_vis and method == METHODS[1]:
                vis[(case, method)] = dict(
                    points=Rt1,
                    contour=get_contourMK(float(thr1), cal1.psi_star, cal1.resid_geom, N=280),
                )
    if return_vis:
        return pd.DataFrame(rows), (Xs[:, 0], Xt[:, 0]), vis
    return pd.DataFrame(rows), (Xs[:, 0], Xt[:, 0])


def run_mc(R=10, seed0=0, **kwargs):
    frames = []
    shift_pack = None
    vis0 = None
    for r in range(R):
        if r == 0:
            df_r, sp, vis_r = run_one(seed=seed0 + r, return_vis=True, **kwargs)
            vis0 = vis_r
        else:
            df_r, sp = run_one(seed=seed0 + r, return_vis=False, **kwargs)
        frames.append(df_r)
        if shift_pack is None:
            shift_pack = sp

    raw = pd.concat(frames, ignore_index=True)

    summ = raw.groupby(["method", "case"]).agg(
        n=("rep", "count"),
        covY0_mean=("covY0", "mean"),
        covY1_mean=("covY1", "mean"),
        covITE_mean=("covITE", "mean"),
        covY0_sd=("covY0", "std"),
        covY1_sd=("covY1", "std"),
        covITE_sd=("covITE", "std"),
        volY0_mean=("volY0", "mean"),
        volY1_mean=("volY1", "mean"),
        volITE_mean=("volITE", "mean"),
    ).reset_index()

    summ["case"] = pd.Categorical(summ["case"], categories=CASE_ORDER, ordered=True)
    summ["method"] = pd.Categorical(summ["method"], categories=METHODS, ordered=True)
    summ = summ.sort_values(["method", "case"]).reset_index(drop=True)
    return raw, summ, shift_pack, vis0


# ============================================================
# 8) Plots
# ============================================================

def _global_xy_limits(vis_map):
    x_all, y_all = [], []
    for case in CASE_ORDER:
        for method in METHODS:
            pack = vis_map[(case, method)]
            x_all.extend(pack["points"][:, 0].tolist())
            x_all.extend(pack["contour"][:, 0].tolist())
            y_all.extend(pack["points"][:, 1].tolist())
            y_all.extend(pack["contour"][:, 1].tolist())
    x_all = np.asarray(x_all)
    y_all = np.asarray(y_all)
    xmin, xmax = np.quantile(x_all, [0.01, 0.99])
    ymin, ymax = np.quantile(y_all, [0.01, 0.99])
    padx = 0.12 * (xmax - xmin)
    pady = 0.12 * (ymax - ymin)
    return xmin - padx, xmax + padx, ymin - pady, ymax + pady


def plot_contour_panel_case4(vis_map, out_pdf, max_points=1400):
    sns.set_theme(
        style="whitegrid",
        rc={
            "axes.facecolor": "white",
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "grid.color": GRID_COLOR,
        },
    )
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(2, 4, figsize=(17.5, 8.5), facecolor="white")
    xmin, xmax, ymin, ymax = _global_xy_limits(vis_map)

    for i, method in enumerate(METHODS):
        for j, case in enumerate(CASE_ORDER):
            ax = axes[i, j]
            pack = vis_map[(case, method)]
            pts = pack["points"]
            ctr = pack["contour"]
            if len(pts) > max_points:
                idx = rng.choice(len(pts), size=max_points, replace=False)
                pts = pts[idx]

            col = METHOD_COLORS[method]
            ax.set_facecolor("white")
            ax.grid(color=GRID_COLOR, lw=0.8, alpha=0.85)
            ax.scatter(pts[:, 0], pts[:, 1], s=10, alpha=0.18, color=POINT_COLOR, rasterized=True)
            ax.fill(ctr[:, 0], ctr[:, 1], color=col, alpha=0.16, zorder=2)
            ax.plot(ctr[:, 0], ctr[:, 1], color=col, lw=2.2, zorder=3)
            ax.scatter([0], [0], marker="+", c="#222222", s=54, zorder=4)
            ax.set_aspect("equal", adjustable="box")
            ax.set_xlim(xmin, xmax)
            ax.set_ylim(ymin, ymax)

            if i == 0:
                ax.set_title(CASE_LABELS[case], pad=10)
            if j == 0:
                ax.set_ylabel(method)
            if i == 0:
                ax.set_xticklabels([])
            if j > 0:
                ax.set_yticklabels([])
            for spine in ["top", "right"]:
                ax.spines[spine].set_visible(False)

    handles = [
        Line2D([0], [0], color=METHOD_COLORS["Baseline"], lw=2.5, label="Baseline"),
        Line2D([0], [0], color=METHOD_COLORS["Proposed"], lw=2.5, label="Proposed"),
        Line2D([0], [0], marker="o", color=POINT_COLOR, lw=0, markersize=6, alpha=0.6, label="Y(1) residual points"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.01))
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_pdf, dpi=320, facecolor="white")
    plt.close(fig)


def plot_coverage_case4(raw, out_pdf, alpha_ite=0.20):
    sns.set_theme(
        style="whitegrid",
        rc={
            "axes.facecolor": "white",
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "grid.color": GRID_COLOR,
        },
    )
    df = raw.copy()
    df["case"] = pd.Categorical(df["case"], categories=CASE_ORDER, ordered=True)
    df["method"] = pd.Categorical(df["method"], categories=METHODS, ordered=True)

    fig, ax = plt.subplots(figsize=(11.5, 5.0), facecolor="white")
    sns.barplot(
        data=df,
        x="case",
        y="covITE",
        hue="method",
        palette=METHOD_COLORS,
        ci="sd",
        capsize=0.08,
        ax=ax,
    )
    ax.axhline(1.0 - alpha_ite, linestyle="--", linewidth=1.6, color="#222222")
    ax.set_xlabel("")
    ax.set_ylabel("ITE Coverage")
    ax.set_ylim(0.0, 1.02)
    ax.set_xticklabels([CASE_LABELS[c] for c in CASE_ORDER], rotation=0)
    ax.grid(axis="y", color=GRID_COLOR, lw=0.8)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right", frameon=False, title=None)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_pdf, dpi=320, facecolor="white")
    plt.close(fig)


def plot_volume_case4(raw, out_pdf):
    sns.set_theme(
        style="whitegrid",
        rc={
            "axes.facecolor": "white",
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "grid.color": GRID_COLOR,
        },
    )
    df = raw.copy()
    df["case"] = pd.Categorical(df["case"], categories=CASE_ORDER, ordered=True)
    df["method"] = pd.Categorical(df["method"], categories=METHODS, ordered=True)

    fig, ax = plt.subplots(figsize=(11.5, 5.0), facecolor="white")
    sns.barplot(
        data=df,
        x="case",
        y="volITE",
        hue="method",
        palette=METHOD_COLORS,
        ci="sd",
        capsize=0.08,
        ax=ax,
    )
    ax.set_xlabel("")
    ax.set_ylabel("ITE Volume (Area)")
    ax.set_xticklabels([CASE_LABELS[c] for c in CASE_ORDER], rotation=0)
    ax.grid(axis="y", color=GRID_COLOR, lw=0.8)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right", frameon=False, title=None)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_pdf, dpi=320, facecolor="white")
    plt.close(fig)


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":
    outdir = "./outputs_otcp_covshift_case4_styled"
    figdir = os.path.join(outdir, "figs")
    datadir = os.path.join(outdir, "data")
    ensure_dir(outdir)
    ensure_dir(figdir)
    ensure_dir(datadir)

    # ---- IMPORTANT: split kwargs correctly ----
    cov_kwargs = dict(
        x0_source_sd=0.8,
        x0_target_mix=0.65,
        x0_target_left=-1.5,
        x0_target_right=1.5,
        x0_target_sd=0.5,
        x_rest_shift=0.7,
        p_shift=2
    )

    out_kwargs = dict(
        rho= 0.4,
        mu_strength= 1.2,
        sig_base= 0.25,
        sig_amp= 3.0,
        sig_width= 0.35,
        sig1_center= -1.5,
        sig0_center= 1.5
    )

    raw, summ, shift_pack, vis_panel = run_mc(
        R=10,
        seed0=42,
        n_src=8000,
        n_tgt=6000,
        d=50,
        k=2,
        alpha_ite=0.20,
        geom_frac=0.50,
        max_geom=600,
        ksi=0,
        cov_kwargs=cov_kwargs,
        out_kwargs=out_kwargs
    )

    raw.to_csv(os.path.join(datadir, "raw_results_case4.csv"), index=False)
    summ.to_csv(os.path.join(datadir, "summary_results_case4.csv"), index=False)

    print("\n=== Summary ===")
    print(summ[[
        "method", "case", "n",
        "covY0_mean", "covY1_mean", "covITE_mean",
        "covY0_sd", "covY1_sd", "covITE_sd",
        "volY0_mean", "volY1_mean", "volITE_mean",
    ]])

    plot_contour_panel_case4(vis_panel, os.path.join(figdir, "panel_case4_contours.pdf"))
    plot_coverage_case4(raw, os.path.join(figdir, "bar_case4_coverage.pdf"), alpha_ite=0.20)
    plot_volume_case4(raw, os.path.join(figdir, "bar_case4_volume.pdf"))

    print("\nSaved figures:")
    print(os.path.join(figdir, "panel_case4_contours.pdf"))
    print(os.path.join(figdir, "bar_case4_coverage.pdf"))
    print(os.path.join(figdir, "bar_case4_volume.pdf"))
    print("Saved data:")
    print(os.path.join(datadir, "raw_results_case4.csv"))
    print(os.path.join(datadir, "summary_results_case4.csv"))
