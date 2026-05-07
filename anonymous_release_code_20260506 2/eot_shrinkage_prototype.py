import os
os.environ.setdefault('MPLBACKEND', 'Agg')
os.environ.setdefault('MPLCONFIGDIR', '/tmp/mplcache')
os.environ.setdefault('XDG_CACHE_HOME', '/tmp')

import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.neighbors import KernelDensity
from scipy import ndimage
import ot

sys.path.append('../Conformal_Prediction')
from functions import sample_grid, learn_psi, RankFunc, get_volume_QR

# -----------------------------
# Config
# -----------------------------
GAMMA = 0.05
ALPHA0 = 0.05  # arm 0 miscoverage -> coverage 0.95
ALPHA1 = 0.05  # arm 1 miscoverage -> coverage 0.95
TARGET_COV_ARM = 0.95

SCENARIOS = [
    dict(name='Scenario A (Weak Dependence)', rho=0.20, s0=0.80, s1=0.80),
    dict(name='Scenario B (Medium Dependence)', rho=0.55, s0=0.65, s1=0.65),
    dict(name='Scenario C (Strong Dependence)', rho=0.85, s0=0.50, s1=0.50),
]

METHODS = ['Minkowski', 'EOT-L2', 'EOT-L1']


def ensure_dir(p):
    os.makedirs(p, exist_ok=True)


def rot(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def sample_population(n, rho=0.6, s0=0.7, s1=0.7, seed=0):
    """
    Causal-simulation population:
      - observed covariate X (2D)
      - potential outcomes Y(0), Y(1)
      - treatment T ~ Bernoulli(e(X))
      - observed outcome Yobs = T*Y(1) + (1-T)*Y(0)
    Outcome geometry is mildly non-linear/concave.
    """
    rng = np.random.default_rng(seed)

    mu0 = np.array([-0.7, 0.0])
    mu1 = np.array([0.8, 0.8])

    X = rng.standard_normal((n, 2))
    E0 = rng.standard_normal((n, 2))
    E1 = rng.standard_normal((n, 2))

    u = X[:, 0]
    v = X[:, 1]
    bend = (u ** 2 - 1.0)

    base0 = np.column_stack([
        1.05 * u + 0.15 * v,
        0.85 * v + 0.28 * bend
    ])
    base1 = np.column_stack([
        0.90 * u + 0.35 * v,
        0.95 * v + 0.22 * bend + 0.10 * u
    ])

    Y0 = mu0 + rho * base0 + s0 * E0
    Y1 = mu1 + rho * base1 + s1 * E1

    # observational assignment mechanism
    e = sigmoid(0.10 + 0.85 * u - 0.55 * v)
    e = np.clip(e, 0.05, 0.95)
    T = rng.binomial(1, e, size=n)
    Yobs = np.where(T[:, None] == 1, Y1, Y0)

    tau = Y1 - Y0
    return X, T, Yobs, Y0, Y1, tau, e


def sample_joint(n, rho=0.6, s0=0.7, s1=0.7, seed=0):
    """
    Backward-compat wrapper (returns full potential outcomes only).
    """
    _, _, _, Y0, Y1, tau, _ = sample_population(n, rho=rho, s0=s0, s1=s1, seed=seed)
    return Y0, Y1, tau


def sample_joint_legacy(n, rho=0.6, s0=0.7, s1=0.7, seed=0):
    """
    Mildly non-linear/concave DGP with shared latent dependence:
      Z,E0,E1 ~ N(0, I2)
      base0/base1 include a quadratic bend in the 2nd coordinate.
    """
    rng = np.random.default_rng(seed)

    mu0 = np.array([-0.7, 0.0])
    mu1 = np.array([0.8, 0.8])

    Z = rng.standard_normal((n, 2))
    E0 = rng.standard_normal((n, 2))
    E1 = rng.standard_normal((n, 2))

    u = Z[:, 0]
    v = Z[:, 1]
    bend = (u ** 2 - 1.0)

    base0 = np.column_stack([
        1.05 * u + 0.15 * v,
        0.85 * v + 0.28 * bend
    ])
    base1 = np.column_stack([
        0.90 * u + 0.35 * v,
        0.95 * v + 0.22 * bend + 0.10 * u
    ])

    # dependence via shared latent part; idiosyncratic noise via s0/s1
    Y0 = mu0 + rho * base0 + s0 * E0
    Y1 = mu1 + rho * base1 + s1 * E1
    tau = Y1 - Y0
    return Y0, Y1, tau


def otcp_set_from_samples(Y, target_cov=0.95, seed=0, max_ot_points=120, weights_raw=None):
    """
    Build known prediction set C_t by OTCP final contour:
      - split Y into geometry fold and quantile fold
      - learn OT rank map on geometry fold
      - calibrate radial threshold on quantile fold
    """
    Y = np.asarray(Y, float)
    n = len(Y)
    rng = np.random.default_rng(seed)
    if weights_raw is None:
        w_all = np.ones(n, dtype=float)
    else:
        w_all = np.asarray(weights_raw, float).reshape(-1)
        if len(w_all) != n:
            raise ValueError("weights_raw length mismatch.")
        w_all = np.clip(w_all, 1e-12, None)
        w_all = w_all / np.mean(w_all)

    perm = rng.permutation(n)
    n_geo = max(80, int(0.75 * n))
    idx_geo = perm[:n_geo]
    idx_q = perm[n_geo:]
    Y_geo = Y[idx_geo]
    Y_q = Y[idx_q]
    w_geo = w_all[idx_geo]
    w_q = w_all[idx_q]

    # OT learning is O(n^2); use a representative subset for geometry
    if len(Y_geo) > max_ot_points:
        p_geo = w_geo / np.sum(w_geo)
        sel = rng.choice(len(Y_geo), size=max_ot_points, replace=False, p=p_geo)
        Y_geo_ot = Y_geo[sel]
        w_geo_ot = w_geo[sel]
    else:
        Y_geo_ot = Y_geo
        w_geo_ot = w_geo

    # Weighted geometry by importance-resampling (approximate weighted empirical measure).
    p_res = w_geo_ot / np.sum(w_geo_ot)
    ridx = rng.choice(len(Y_geo_ot), size=len(Y_geo_ot), replace=True, p=p_res)
    Y_geo_ot = Y_geo_ot[ridx]

    mu_grid = sample_grid(Y_geo_ot, positive=False)
    psi, psi_star = learn_psi(mu_grid, Y_geo_ot)

    ranks_q = RankFunc(Y_q, mu_grid, psi, ksi=0.0)
    s_q = np.linalg.norm(ranks_q, axis=1)

    # split-conformal quantile level
    n_q = len(s_q)
    q_level = min(np.ceil((n_q + 1) * target_cov) / n_q, 1.0)
    w_q = np.clip(w_q, 1e-12, None)
    w_q = w_q / np.mean(w_q)
    thr = weighted_quantile(s_q, w_q, q_level)

    def inside(X):
        X = np.asarray(X, float)
        ranks = RankFunc(X, mu_grid, psi, ksi=0.0)
        scores = np.linalg.norm(ranks, axis=1)
        return scores <= thr

    area = float(get_volume_QR(thr, mu_grid, psi, Y_geo_ot, N=12000))
    return mu_grid, psi, psi_star, thr, inside, area


def _scott_bandwidth(points):
    """
    Scott-like bandwidth with robust scaling for 2D KDE.
    """
    X = np.asarray(points, float)
    n, d = X.shape
    scale = np.mean(np.std(X, axis=0, ddof=1))
    bw = scale * (n ** (-1.0 / (d + 4.0)))
    return float(max(bw, 0.12))


def weighted_quantile(values, weights, q):
    v = np.asarray(values, float).reshape(-1)
    w = np.asarray(weights, float).reshape(-1)
    w = np.clip(w, 1e-15, None)
    idx = np.argsort(v)
    v = v[idx]
    w = w[idx]
    cw = np.cumsum(w)
    cw = cw / cw[-1]
    j = np.searchsorted(cw, q, side='left')
    j = min(max(j, 0), len(v) - 1)
    return float(v[j])


def weighted_core_by_mahalanobis(deltas, weights, mass=0.95):
    """
    Keep a 1-gamma high-mass core under weighted Mahalanobis score in delta-space.
    Returns subset points and effective quantile threshold.
    """
    D = np.asarray(deltas, float)
    w = np.asarray(weights, float).reshape(-1)
    w = np.clip(w, 1e-15, None)
    w = w / w.sum()

    mu = np.average(D, axis=0, weights=w)
    X = D - mu
    # weighted covariance
    cov = (X * w[:, None]).T @ X
    cov = cov / np.clip(w.sum(), 1e-15, None)
    inv = np.linalg.inv(cov + 1e-8 * np.eye(2))
    score = np.sum(X * (X @ inv), axis=1)

    thr = weighted_quantile(score, w, mass)
    keep = score <= thr
    return D[keep], thr


def weighted_subset(points, weights, max_points, seed=0):
    """
    Select a representative weighted subset without replacement and
    return renormalized weights on selected support.
    """
    X = np.asarray(points, float)
    w = np.asarray(weights, float).reshape(-1)
    w = np.clip(w, 1e-15, None)
    w = w / w.sum()
    if len(X) <= max_points:
        return X, w
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), size=max_points, replace=False, p=w)
    Xs = X[idx]
    ws = w[idx]
    ws = ws / ws.sum()
    return Xs, ws


def build_adaptive_kde_region(
    points,
    tau_eval,
    mass_keep,
    weights=None,
    seed=0,
    max_fit=1200,
    grid_n=110,
    pad_ratio=0.22,
    enforce_connected=False
):
    """
    Adaptive region via KDE level-set:
      R = {x : log p_hat(x) >= t}
    where threshold t is chosen so that empirical mass_keep is retained.
    """
    rng = np.random.default_rng(seed)
    P = np.asarray(points, float)
    T = np.asarray(tau_eval, float)

    if weights is None:
        w = np.ones(len(P), dtype=float) / len(P)
    else:
        w = np.asarray(weights, float).reshape(-1)
        w = np.clip(w, 1e-15, None)
        w = w / w.sum()

    # Subsample for fit speed if needed.
    if len(P) > max_fit:
        idx = rng.choice(len(P), size=max_fit, replace=False, p=w)
        X_fit = P[idx]
        w_fit = w[idx]
        w_fit = w_fit / w_fit.sum()
    else:
        X_fit = P
        w_fit = w

    bw = _scott_bandwidth(X_fit)
    kde = KernelDensity(kernel='gaussian', bandwidth=bw)
    try:
        kde.fit(X_fit, sample_weight=w_fit)
    except TypeError:
        # fallback for older sklearn
        kde.fit(X_fit)

    # threshold on fitted sample density
    logd_fit = kde.score_samples(X_fit)
    thr = weighted_quantile(logd_fit, w_fit, q=1.0 - mass_keep)

    # area on grid
    all_pts = np.vstack([P, T])
    mins = all_pts.min(axis=0)
    maxs = all_pts.max(axis=0)
    span = maxs - mins
    mins = mins - pad_ratio * span
    maxs = maxs + pad_ratio * span

    gx = np.linspace(mins[0], maxs[0], grid_n)
    gy = np.linspace(mins[1], maxs[1], grid_n)
    XX, YY = np.meshgrid(gx, gy)
    G = np.column_stack([XX.ravel(), YY.ravel()])
    logd_grid = kde.score_samples(G).reshape(grid_n, grid_n)
    mask = logd_grid >= thr

    if enforce_connected and np.any(mask):
        # Keep largest connected component to avoid fragmented numerical artifacts.
        lbl, n_comp = ndimage.label(mask)
        if n_comp > 1:
            counts = np.bincount(lbl.ravel())
            counts[0] = 0
            keep_id = np.argmax(counts)
            mask = (lbl == keep_id)

    box_area = float((maxs[0] - mins[0]) * (maxs[1] - mins[1]))
    area = float(mask.mean() * box_area)

    # coverage on true tau, evaluated against the selected region mask.
    ix = np.searchsorted(gx, T[:, 0], side='right') - 1
    iy = np.searchsorted(gy, T[:, 1], side='right') - 1
    ix = np.clip(ix, 0, grid_n - 2)
    iy = np.clip(iy, 0, grid_n - 2)
    in_box = (
        (T[:, 0] >= gx[0]) & (T[:, 0] <= gx[-1]) &
        (T[:, 1] >= gy[0]) & (T[:, 1] <= gy[-1])
    )
    inside = np.zeros(len(T), dtype=bool)
    inside[in_box] = mask[iy[in_box], ix[in_box]]
    cov = float(np.mean(inside))

    return dict(
        area=area,
        coverage_tau=cov,
        log_thr=float(thr),
        grid_x=gx,
        grid_y=gy,
        logd_grid=logd_grid,
        mask=mask,
        bandwidth=bw,
    )


def eot_coupling(X0, X1, cost='l2', eps=0.40, a=None, b=None):
    n0 = len(X0)
    n1 = len(X1)
    if a is None:
        a = np.ones(n0) / n0
    if b is None:
        b = np.ones(n1) / n1
    a = np.asarray(a, float).reshape(-1)
    b = np.asarray(b, float).reshape(-1)
    a = np.clip(a, 1e-15, None)
    b = np.clip(b, 1e-15, None)
    a = a / a.sum()
    b = b / b.sum()

    if cost == 'l2':
        # use Euclidean distance (not squared) for a less aggressive shrinkage
        C = ot.dist(X0, X1, metric='euclidean')
    elif cost == 'l1':
        # cityblock
        C = ot.dist(X0, X1, metric='cityblock')
    else:
        raise ValueError(cost)

    # adaptive regularization scale (stabilize)
    reg = eps * np.median(C)
    reg = max(reg, 1e-3)

    P = ot.sinkhorn(a, b, C, reg=reg, method='sinkhorn_stabilized', numItermax=4000)
    return P, C, reg


def run_scenario(cfg, seed=0, n_src=2500, n_tgt=2500, n_set=140):
    # source observational data (only T, Yobs are used for set construction)
    Xs, Ts, Yobs_s, Y0_s, Y1_s, tau_s, es = sample_population(
        n_src, rho=cfg['rho'], s0=cfg['s0'], s1=cfg['s1'], seed=seed
    )
    # target population (for simulation-only evaluation of true coverage)
    Xt, Tt, Yobs_t, Y0_t, Y1_t, tau_t, et = sample_population(
        n_tgt, rho=cfg['rho'], s0=cfg['s0'], s1=cfg['s1'], seed=seed + 991
    )
    tau = tau_t

    Y0_obs = Yobs_s[Ts == 0]
    Y1_obs = Yobs_s[Ts == 1]
    w0_raw = 1.0 / np.clip(1.0 - es[Ts == 0], 1e-6, None)
    w1_raw = 1.0 / np.clip(es[Ts == 1], 1e-6, None)
    if (len(Y0_obs) < 120) or (len(Y1_obs) < 120):
        raise RuntimeError("Too few observed samples in one arm; increase n_src or adjust propensity.")

    # Arm-wise sets from observable data only
    mu0, psi0, psi0_star, thr0, inside0_fn, area0 = otcp_set_from_samples(
        Y0_obs, target_cov=TARGET_COV_ARM, seed=seed + 1001, weights_raw=w0_raw
    )
    mu1, psi1, psi1_star, thr1, inside1_fn, area1 = otcp_set_from_samples(
        Y1_obs, target_cov=TARGET_COV_ARM, seed=seed + 1002, weights_raw=w1_raw
    )

    # evaluate true potential outcome coverage on target (simulation privilege)
    m0 = inside0_fn(Y0_t)
    m1 = inside1_fn(Y1_t)
    cov0_emp = float(np.mean(m0))
    cov1_emp = float(np.mean(m1))

    # conditional event E for theorem context
    E = m0 & m1
    p_E = float(np.mean(E))

    # For set arithmetic, use observed source arm samples falling in each arm set
    mask0_obs = inside0_fn(Y0_obs)
    mask1_obs = inside1_fn(Y1_obs)
    S0 = Y0_obs[mask0_obs]
    S1 = Y1_obs[mask1_obs]
    w0_c = w0_raw[mask0_obs]
    w1_c = w1_raw[mask1_obs]
    w0_c = np.clip(w0_c, 1e-12, None)
    w1_c = np.clip(w1_c, 1e-12, None)
    w0_c = w0_c / w0_c.sum()
    w1_c = w1_c / w1_c.sum()
    if (len(S0) < 80) or (len(S1) < 80):
        raise RuntimeError("Too few in-set arm samples for EOT; increase n_src or n_set.")

    # Support points and their conditional weights for \hat P_t^C
    X0, a = weighted_subset(S0, w0_c, max_points=min(n_set, len(S0)), seed=seed + 123)
    X1, b = weighted_subset(S1, w1_c, max_points=min(n_set, len(S1)), seed=seed + 124)

    # ---------- Method 1: Minkowski (all pair differences) ----------
    D_all = (X1[:, None, :] - X0[None, :, :]).reshape(-1, 2)
    w_prod = (a[:, None] * b[None, :]).reshape(-1)
    reg_m = build_adaptive_kde_region(
        D_all,
        tau_eval=tau,
        mass_keep=0.995,  # near-full Minkowski support
        weights=w_prod,
        seed=seed + 3001,
        enforce_connected=True
    )
    area_m = reg_m['area']
    cov_m = reg_m['coverage_tau']

    results = [
        dict(
            scenario=cfg['name'],
            method='Minkowski',
            area=area_m,
            coverage_tau=cov_m,
            area_ratio=1.0,
            set_cov_y0=cov0_emp,
            set_cov_y1=cov1_emp,
            p_event_E=p_E,
            gamma=GAMMA,
            reg=np.nan,
            eps=np.nan,
        )
    ]

    regions = {
        'Minkowski': reg_m,
    }

    # ---------- Method 2/3: EOT shrinkage ----------
    for meth, ctype in [('EOT-L2', 'l2'), ('EOT-L1', 'l1')]:
        eps_used = 0.40
        P, C, reg = eot_coupling(X0, X1, cost=ctype, eps=eps_used, a=a, b=b)

        # induced delta distribution under coupling P
        ii, jj = np.indices(P.shape)
        w = P.reshape(-1)
        deltas = (X1[jj.reshape(-1)] - X0[ii.reshape(-1)])

        # adaptive KDE core level-set with target mass 1-gamma
        reg_r = build_adaptive_kde_region(
            deltas,
            tau_eval=tau,
            mass_keep=1.0 - GAMMA,
            weights=w,
            seed=seed + (4101 if ctype == 'l2' else 4201)
        )
        area_r = reg_r['area']
        cov_r = reg_r['coverage_tau']

        results.append(
            dict(
                scenario=cfg['name'],
                method=meth,
                area=area_r,
                coverage_tau=cov_r,
                area_ratio=area_r / max(area_m, 1e-12),
                set_cov_y0=cov0_emp,
                set_cov_y1=cov1_emp,
                p_event_E=p_E,
                gamma=GAMMA,
                reg=reg,
                eps=eps_used,
            )
        )
        regions[meth] = reg_r

    pack = dict(
        tau=tau,
        regions=regions,
        set_y0_area=area0,
        set_y1_area=area1,
        set_cov_y0=cov0_emp,
        set_cov_y1=cov1_emp,
        p_event_E=p_E,
    )

    return pd.DataFrame(results), pack


def run_all(seed0=2026):
    frames = []
    packs = {}
    for k, cfg in enumerate(SCENARIOS):
        df, pack = run_scenario(cfg, seed=seed0 + 17 * k)
        frames.append(df)
        packs[cfg['name']] = pack
    out = pd.concat(frames, ignore_index=True)
    return out, packs


def plot_unified(results_df, packs, out_pdf, max_tau_plot=2000):
    rng = np.random.default_rng(0)
    scenarios = list(packs.keys())

    fig, axes = plt.subplots(3, len(scenarios), figsize=(16, 13))

    for c, sname in enumerate(scenarios):
        pack = packs[sname]
        tau = pack['tau']

        if len(tau) > max_tau_plot:
            idx = rng.choice(len(tau), size=max_tau_plot, replace=False)
            tau_plot = tau[idx]
        else:
            tau_plot = tau

        for r, method in enumerate(METHODS):
            ax = axes[r, c]
            region = pack['regions'][method]
            rec = results_df[(results_df['scenario'] == sname) & (results_df['method'] == method)].iloc[0]

            ax.scatter(tau_plot[:, 0], tau_plot[:, 1], s=4, alpha=0.2, color='#3a86ff')
            XX, YY = np.meshgrid(region['grid_x'], region['grid_y'])
            ax.contour(XX, YY, region['logd_grid'], levels=[region['log_thr']], colors=['#d90429'], linewidths=2.0)
            ax.scatter([0], [0], marker='+', c='black', s=55)
            ax.set_aspect('equal', adjustable='box')
            ax.set_title(f"{sname}\n{method}", fontsize=10)
            ax.text(
                0.02, 0.98,
                f"cov={rec.coverage_tau:.3f}\narea={rec.area:.2f}\nratio={rec.area_ratio:.2f}",
                transform=ax.transAxes, va='top', ha='left', fontsize=8,
                bbox=dict(boxstyle='round,pad=0.2', fc='white', alpha=0.75, lw=0.4)
            )

    fig.suptitle(
        'EOT Shrinkage vs Minkowski Difference (gamma=0.05, known 95% arm-wise sets)',
        fontsize=14
    )
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out_pdf, dpi=320)
    plt.close(fig)


def main():
    root = './outputs_eot_shrinkage'
    figdir = os.path.join(root, 'figs')
    datadir = os.path.join(root, 'data')
    ensure_dir(root)
    ensure_dir(figdir)
    ensure_dir(datadir)

    results, packs = run_all(seed0=2026)

    # summary
    summary = results.pivot_table(
        index=['scenario'],
        columns='method',
        values=['coverage_tau', 'area', 'area_ratio'],
        aggfunc='mean'
    )
    summary = summary.sort_index()

    # save
    results.to_csv(os.path.join(datadir, 'eot_shrinkage_results.csv'), index=False)
    summary.to_csv(os.path.join(datadir, 'eot_shrinkage_summary.csv'))

    plot_unified(
        results,
        packs,
        out_pdf=os.path.join(figdir, 'eot_shrinkage_unified.pdf')
    )

    # also save regions and samples
    npz_store = {}
    for sname, pack in packs.items():
        key = sname.replace(' ', '_').replace('(', '').replace(')', '')
        npz_store[f'{key}__tau'] = pack['tau']
        for m, region in pack['regions'].items():
            mkey = m.replace('-', '_')
            npz_store[f'{key}__grid_x__{mkey}'] = region['grid_x']
            npz_store[f'{key}__grid_y__{mkey}'] = region['grid_y']
            npz_store[f'{key}__logd__{mkey}'] = region['logd_grid']
            npz_store[f'{key}__logthr__{mkey}'] = np.array([region['log_thr']])
    np.savez_compressed(os.path.join(datadir, 'eot_shrinkage_regions.npz'), **npz_store)

    print('Saved:')
    print(os.path.join(figdir, 'eot_shrinkage_unified.pdf'))
    print(os.path.join(datadir, 'eot_shrinkage_results.csv'))
    print(os.path.join(datadir, 'eot_shrinkage_summary.csv'))
    print(os.path.join(datadir, 'eot_shrinkage_regions.npz'))
    print('\nResults:')
    print(results.to_string(index=False))


if __name__ == '__main__':
    main()
