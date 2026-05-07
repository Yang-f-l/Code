import os
os.environ.setdefault('MPLBACKEND', 'Agg')
os.environ.setdefault('MPLCONFIGDIR', '/tmp/mplcache')
os.environ.setdefault('XDG_CACHE_HOME', '/tmp')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import sys
sys.path.append('.')
import eot_shrinkage_prototype as ex

SCENARIO = ex.SCENARIOS[1]  # Medium dependence
X_STARS = [np.array([-1.0, -0.8]), np.array([0.0, 0.0]), np.array([1.0, 0.8])]
METHODS = ['Minkowski', 'EOT-L2', 'EOT-L1']


def ensure_dir(p):
    os.makedirs(p, exist_ok=True)


def kernel_weights(X, x_star, h=0.75):
    D2 = np.sum((X - x_star[None, :]) ** 2, axis=1)
    w = np.exp(-0.5 * D2 / (h ** 2))
    w = np.clip(w, 1e-14, None)
    return w


def region_membership(region, points):
    P = np.asarray(points, float)
    gx, gy = region['grid_x'], region['grid_y']
    mask = region['mask']
    grid_nx = len(gx)
    grid_ny = len(gy)

    ix = np.searchsorted(gx, P[:, 0], side='right') - 1
    iy = np.searchsorted(gy, P[:, 1], side='right') - 1
    ix = np.clip(ix, 0, grid_nx - 2)
    iy = np.clip(iy, 0, grid_ny - 2)

    in_box = (
        (P[:, 0] >= gx[0]) & (P[:, 0] <= gx[-1]) &
        (P[:, 1] >= gy[0]) & (P[:, 1] <= gy[-1])
    )

    inside = np.zeros(len(P), dtype=bool)
    inside[in_box] = mask[iy[in_box], ix[in_box]]
    return inside


def weighted_mean_bool(indicator, weights):
    w = np.asarray(weights, float)
    w = np.clip(w, 1e-15, None)
    w = w / w.sum()
    return float(np.sum(w * indicator.astype(float)))


def run_local_x(seed=2026, n_src=3500, n_tgt=7000, n_set=130, h=0.75):
    Xs, Ts, Yobs_s, Y0_s, Y1_s, tau_s, es = ex.sample_population(
        n_src, rho=SCENARIO['rho'], s0=SCENARIO['s0'], s1=SCENARIO['s1'], seed=seed
    )
    Xt, Tt, Yobs_t, Y0_t, Y1_t, tau_t, et = ex.sample_population(
        n_tgt, rho=SCENARIO['rho'], s0=SCENARIO['s0'], s1=SCENARIO['s1'], seed=seed + 991
    )

    X0_obs = Xs[Ts == 0]
    X1_obs = Xs[Ts == 1]
    Y0_obs = Yobs_s[Ts == 0]
    Y1_obs = Yobs_s[Ts == 1]
    e0 = es[Ts == 0]
    e1 = es[Ts == 1]

    rows = []
    plot_pack = {}

    for j, x_star in enumerate(X_STARS):
        # Local target weights for evaluation at x*
        w_tgt = kernel_weights(Xt, x_star, h=h)
        w_tgt = w_tgt / w_tgt.sum()

        # Local source arm weights for set construction and conditional marginals
        k0 = kernel_weights(X0_obs, x_star, h=h)
        k1 = kernel_weights(X1_obs, x_star, h=h)
        w0_raw = k0 / np.clip(1.0 - e0, 1e-6, None)
        w1_raw = k1 / np.clip(e1, 1e-6, None)

        # OTCP local arm sets C_t(x*)
        _, _, _, _, inside0_fn, _ = ex.otcp_set_from_samples(
            Y0_obs, target_cov=ex.TARGET_COV_ARM, seed=seed + 1001 + 7 * j, weights_raw=w0_raw
        )
        _, _, _, _, inside1_fn, _ = ex.otcp_set_from_samples(
            Y1_obs, target_cov=ex.TARGET_COV_ARM, seed=seed + 1002 + 7 * j, weights_raw=w1_raw
        )

        # Local arm coverage on target (weighted by kernel around x*)
        m0_t = inside0_fn(Y0_t)
        m1_t = inside1_fn(Y1_t)
        cov0_local = weighted_mean_bool(m0_t, w_tgt)
        cov1_local = weighted_mean_bool(m1_t, w_tgt)

        # Restrict to C_t and normalize to get P_t^C(x*)
        m0_obs = inside0_fn(Y0_obs)
        m1_obs = inside1_fn(Y1_obs)
        S0 = Y0_obs[m0_obs]
        S1 = Y1_obs[m1_obs]
        w0_c = np.clip(w0_raw[m0_obs], 1e-12, None)
        w1_c = np.clip(w1_raw[m1_obs], 1e-12, None)
        w0_c = w0_c / w0_c.sum()
        w1_c = w1_c / w1_c.sum()

        X0, a = ex.weighted_subset(S0, w0_c, max_points=min(n_set, len(S0)), seed=seed + 210 + j)
        X1, b = ex.weighted_subset(S1, w1_c, max_points=min(n_set, len(S1)), seed=seed + 220 + j)

        # Minkowski reference (product coupling)
        D_all = (X1[:, None, :] - X0[None, :, :]).reshape(-1, 2)
        w_prod = (a[:, None] * b[None, :]).reshape(-1)
        reg_m = ex.build_adaptive_kde_region(
            D_all, tau_eval=tau_t, mass_keep=0.995, weights=w_prod,
            seed=seed + 300 + j, enforce_connected=True
        )
        inside_m = region_membership(reg_m, tau_t)
        cov_m_local = weighted_mean_bool(inside_m, w_tgt)

        rows.append(dict(
            x_star_1=float(x_star[0]), x_star_2=float(x_star[1]), method='Minkowski',
            local_cov_tau=cov_m_local, area=reg_m['area'], area_ratio=1.0,
            local_cov_y0=cov0_local, local_cov_y1=cov1_local,
            gamma=ex.GAMMA, eps=np.nan, reg=np.nan
        ))
        plot_pack[(j, 'Minkowski')] = reg_m

        # EOT methods
        for meth, ctype in [('EOT-L2', 'l2'), ('EOT-L1', 'l1')]:
            eps_used = 0.40
            P, _, reg = ex.eot_coupling(X0, X1, cost=ctype, eps=eps_used, a=a, b=b)
            ii, jj = np.indices(P.shape)
            w = P.reshape(-1)
            deltas = (X1[jj.reshape(-1)] - X0[ii.reshape(-1)])

            reg_r = ex.build_adaptive_kde_region(
                deltas, tau_eval=tau_t, mass_keep=1.0 - ex.GAMMA, weights=w,
                seed=seed + (410 + j if ctype == 'l2' else 420 + j),
                enforce_connected=False
            )
            inside_r = region_membership(reg_r, tau_t)
            cov_r_local = weighted_mean_bool(inside_r, w_tgt)

            rows.append(dict(
                x_star_1=float(x_star[0]), x_star_2=float(x_star[1]), method=meth,
                local_cov_tau=cov_r_local, area=reg_r['area'],
                area_ratio=reg_r['area'] / max(reg_m['area'], 1e-12),
                local_cov_y0=cov0_local, local_cov_y1=cov1_local,
                gamma=ex.GAMMA, eps=eps_used, reg=reg
            ))
            plot_pack[(j, meth)] = reg_r

    df = pd.DataFrame(rows)
    return df, plot_pack, tau_t, Xt


def plot_localx_3x3(df, plot_pack, tau_t, Xt, out_pdf):
    fig, axes = plt.subplots(3, 3, figsize=(16, 14))
    methods = METHODS

    # local point clouds for each x* (visual only)
    for c, x_star in enumerate(X_STARS):
        w_vis = kernel_weights(Xt, x_star, h=0.75)
        w_vis = w_vis / w_vis.sum()
        rng = np.random.default_rng(100 + c)
        idx = rng.choice(len(tau_t), size=min(1800, len(tau_t)), replace=False, p=w_vis)
        tau_loc = tau_t[idx]

        for r, m in enumerate(methods):
            ax = axes[r, c]
            region = plot_pack[(c, m)]
            rec = df[(df['x_star_1'] == x_star[0]) & (df['x_star_2'] == x_star[1]) & (df['method'] == m)].iloc[0]

            ax.scatter(tau_loc[:, 0], tau_loc[:, 1], s=4, alpha=0.20, color='#3a86ff')
            XX, YY = np.meshgrid(region['grid_x'], region['grid_y'])
            ax.contour(XX, YY, region['logd_grid'], levels=[region['log_thr']], colors=['#d90429'], linewidths=2.0)
            ax.scatter([0], [0], marker='+', c='black', s=50)
            ax.set_aspect('equal', adjustable='box')
            ax.set_title(f"x*=({x_star[0]:.1f},{x_star[1]:.1f}) | {m}", fontsize=10)
            ax.text(
                0.02, 0.98,
                f"cov_tau={rec.local_cov_tau:.3f}\narea={rec.area:.2f}\nratio={rec.area_ratio:.2f}",
                transform=ax.transAxes, va='top', ha='left', fontsize=8,
                bbox=dict(boxstyle='round,pad=0.2', fc='white', alpha=0.75, lw=0.4)
            )

    fig.suptitle('Local x* ITE Regions: Minkowski vs EOT-L2/L1 (OTCP arm-wise sets)', fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out_pdf, dpi=320)
    plt.close(fig)


def main():
    out_root = './outputs_eot_localx'
    fig_dir = os.path.join(out_root, 'figs')
    data_dir = os.path.join(out_root, 'data')
    ensure_dir(out_root)
    ensure_dir(fig_dir)
    ensure_dir(data_dir)

    df, plot_pack, tau_t, Xt = run_local_x(seed=2026)
    df.to_csv(os.path.join(data_dir, 'localx_results.csv'), index=False)

    out_pdf = os.path.join(fig_dir, 'localx_unified_3x3.pdf')
    plot_localx_3x3(df, plot_pack, tau_t, Xt, out_pdf)

    print('Saved:')
    print(out_pdf)
    print(os.path.join(data_dir, 'localx_results.csv'))
    print('\nResults:')
    print(df.to_string(index=False))


if __name__ == '__main__':
    main()
