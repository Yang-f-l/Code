import os
import json
import math
import time
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.utils.parametrizations as parametrizations
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns


# ---------------------------------------------------------
# Plot style
# ---------------------------------------------------------
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
matplotlib.rcParams["font.family"] = "serif"
sns.set_style("whitegrid")
sns.set_context("paper", font_scale=1.25)


# ---------------------------------------------------------
# Model
# ---------------------------------------------------------
class WPPStiefel(nn.Module):
    def __init__(self, d, k):
        super().__init__()
        self.linear = nn.Linear(d, k, bias=False)
        parametrizations.orthogonal(self.linear, "weight")

    def forward(self, x):
        return self.linear(x)


# ---------------------------------------------------------
# Config
# ---------------------------------------------------------
@dataclass
class ExperimentConfig:
    d_grid: tuple = (100, 200, 400, 600)
    k_grid: tuple = (1, 2, 5, 10, 20, 50)
    dims: tuple = ()
    n: int = 2000
    noise_std: float = 0.5
    s0_std: float = 1.0
    s1_std: float = 2.0
    s1_shift: float = 2.0
    epochs: int = 220
    lr: float = 1e-2
    num_projections: int = 192
    reps: int = 5
    base_seed: int = 42
    device: str = "cpu"
    projection_batch_size: int = 192


# ---------------------------------------------------------
# Utils
# ---------------------------------------------------------
def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def maybe_cuda_sync(device):
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def projection_subspace_error(u_star, u_hat):
    # Error = ||P_star - P_hat||_F / sqrt(2k)
    k = u_star.shape[1]
    p_star = u_star @ u_star.T
    p_hat = u_hat @ u_hat.T
    err = torch.linalg.norm(p_star - p_hat, ord="fro").item() / math.sqrt(2.0 * k)
    return float(err)


def sliced_wasserstein_distance(
    x_proj,
    y_proj,
    num_projections=256,
    projection_batch_size=256,
):
    """
    Approximate SWD in projected space:
    1) sample random directions on unit sphere
    2) project to 1D
    3) sort and compute mean squared difference
    """
    nx = x_proj.shape[0]
    ny = y_proj.shape[0]
    n = min(nx, ny)
    if n <= 1:
        raise ValueError("Need at least 2 samples in each group to compute SWD.")

    # If unequal sample size, compare first n order statistics.
    if nx != n:
        idx = torch.randperm(nx, device=x_proj.device)[:n]
        x_use = x_proj[idx]
    else:
        x_use = x_proj
    if ny != n:
        idx = torch.randperm(ny, device=y_proj.device)[:n]
        y_use = y_proj[idx]
    else:
        y_use = y_proj

    k = x_proj.shape[1]
    remaining = num_projections
    total = 0.0
    cnt = 0
    while remaining > 0:
        m = min(projection_batch_size, remaining)
        theta = torch.randn(k, m, device=x_proj.device)
        theta = theta / (torch.linalg.norm(theta, dim=0, keepdim=True) + 1e-12)

        x_1d = x_use @ theta
        y_1d = y_use @ theta
        x_sorted, _ = torch.sort(x_1d, dim=0)
        y_sorted, _ = torch.sort(y_1d, dim=0)
        total = total + torch.mean((x_sorted - y_sorted) ** 2) * m
        cnt += m
        remaining -= m

    return total / max(cnt, 1)


# ---------------------------------------------------------
# DGP: Spiked Transport Model residuals
# ---------------------------------------------------------
def generate_stm_residuals(
    n,
    d,
    k,
    noise_std=0.5,
    s0_std=1.0,
    s1_std=2.0,
    s1_shift=2.0,
    device="cpu",
):
    """
    R(t) = U_* S(t) + Z_t
    U_* : true signal subspace (d x k), orthonormal
    S(0): N(0, s0_std^2 I_k)
    S(1): N(s1_shift * 1_k, s1_std^2 I_k)
    Z_t : N(0, noise_std^2 I_d)
    """
    random_matrix = torch.randn(d, k, device=device)
    u_star, _ = torch.linalg.qr(random_matrix)

    s0 = torch.randn(n, k, device=device) * s0_std
    s1 = torch.randn(n, k, device=device) * s1_std + s1_shift

    z0 = torch.randn(n, d, device=device) * noise_std
    z1 = torch.randn(n, d, device=device) * noise_std

    r0 = s0 @ u_star.T + z0
    r1 = s1 @ u_star.T + z1
    return r0, r1, u_star


# ---------------------------------------------------------
# Training
# ---------------------------------------------------------
def run_single(d, k, cfg: ExperimentConfig, seed):
    set_seed(seed)
    device = cfg.device
    r0, r1, u_star = generate_stm_residuals(
        n=cfg.n,
        d=d,
        k=k,
        noise_std=cfg.noise_std,
        s0_std=cfg.s0_std,
        s1_std=cfg.s1_std,
        s1_shift=cfg.s1_shift,
        device=device,
    )

    model = WPPStiefel(d, k).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)

    history = []
    maybe_cuda_sync(device)
    t0 = time.perf_counter()
    for epoch in range(cfg.epochs):
        optimizer.zero_grad(set_to_none=True)
        r0_proj = model(r0)
        r1_proj = model(r1)

        swd = sliced_wasserstein_distance(
            r0_proj,
            r1_proj,
            num_projections=cfg.num_projections,
            projection_batch_size=cfg.projection_batch_size,
        )
        loss = -swd
        loss.backward()
        optimizer.step()
        scheduler.step()

        if (epoch == 0) or ((epoch + 1) % 10 == 0) or (epoch + 1 == cfg.epochs):
            u_hat = model.linear.weight.detach().T
            sub_err = projection_subspace_error(u_star, u_hat)
            history.append(
                {
                    "epoch": epoch + 1,
                    "loss": float(loss.item()),
                    "swd": float(swd.item()),
                    "subspace_error": float(sub_err),
                }
            )
    maybe_cuda_sync(device)
    t1 = time.perf_counter()
    runtime = t1 - t0

    u_hat = model.linear.weight.detach().T
    final_sub_err = projection_subspace_error(u_star, u_hat)

    run_metrics = {
        "d": d,
        "k": k,
        "n": cfg.n,
        "epochs": cfg.epochs,
        "lr": cfg.lr,
        "num_projections": cfg.num_projections,
        "noise_std": cfg.noise_std,
        "s0_std": cfg.s0_std,
        "s1_std": cfg.s1_std,
        "s1_shift": cfg.s1_shift,
        "seed": seed,
        "runtime_sec": float(runtime),
        "subspace_error": float(final_sub_err),
        "final_swd": float(history[-1]["swd"]),
    }
    return run_metrics, history


def summarize_runs(df_runs):
    grp = (
        df_runs.groupby(["d", "k"], as_index=False)
        .agg(
            reps=("seed", "count"),
            runtime_mean=("runtime_sec", "mean"),
            runtime_sd=("runtime_sec", "std"),
            subspace_error_mean=("subspace_error", "mean"),
            subspace_error_sd=("subspace_error", "std"),
            final_swd_mean=("final_swd", "mean"),
            final_swd_sd=("final_swd", "std"),
        )
        .sort_values(["d", "k"])
        .reset_index(drop=True)
    )
    for c in ["runtime_sd", "subspace_error_sd", "final_swd_sd"]:
        grp[c] = grp[c].fillna(0.0)
    return grp


# ---------------------------------------------------------
# Plots
# ---------------------------------------------------------
def _set_ax_clean(ax):
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    ax.grid(axis="y", color="#e7ebf0", linewidth=0.9)
    ax.grid(axis="x", color="#f2f4f7", linewidth=0.6, alpha=0.8)


def plot_error_runtime(summary, out_pdf):
    summ = summary.copy()
    summ["subspace_error_ci95"] = 1.96 * summ["subspace_error_sd"] / np.sqrt(np.maximum(summ["reps"], 1))
    summ["runtime_ci95"] = 1.96 * summ["runtime_sd"] / np.sqrt(np.maximum(summ["reps"], 1))
    summ = summ.sort_values(["k", "d"]).reset_index(drop=True)

    k_vals = sorted(summ["k"].unique())
    palette = sns.color_palette("Set2", n_colors=len(k_vals))
    color_map = {k: palette[i] for i, k in enumerate(k_vals)}

    fig, axes = plt.subplots(1, 2, figsize=(14.8, 5.6), facecolor="white", sharex=True)

    # Left: subspace error
    ax = axes[0]
    for k in k_vals:
        s = summ[summ["k"] == k].sort_values("d")
        ax.plot(
            s["d"], s["subspace_error_mean"],
            marker="o", linewidth=2.2, markersize=5,
            color=color_map[k], label=f"k={k}"
        )
        ax.fill_between(
            s["d"],
            s["subspace_error_mean"] - s["subspace_error_ci95"],
            s["subspace_error_mean"] + s["subspace_error_ci95"],
            color=color_map[k], alpha=0.16, linewidth=0
        )
    ax.set_title("Subspace Error vs Dimension")
    ax.set_xlabel("Ambient dimension d")
    ax.set_ylabel("Subspace error")
    _set_ax_clean(ax)

    # Right: runtime
    ax = axes[1]
    for k in k_vals:
        s = summ[summ["k"] == k].sort_values("d")
        ax.plot(
            s["d"], s["runtime_mean"],
            marker="o", linewidth=2.2, markersize=5,
            color=color_map[k], label=f"k={k}"
        )
        ax.fill_between(
            s["d"],
            s["runtime_mean"] - s["runtime_ci95"],
            s["runtime_mean"] + s["runtime_ci95"],
            color=color_map[k], alpha=0.16, linewidth=0
        )
    ax.set_title("Runtime vs Dimension")
    ax.set_xlabel("Ambient dimension d")
    ax.set_ylabel("Runtime (seconds)")
    _set_ax_clean(ax)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="center right", bbox_to_anchor=(0.985, 0.5), frameon=False)
    fig.tight_layout(rect=[0, 0, 0.93, 1])
    fig.savefig(out_pdf, dpi=320, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------
def main():
    cfg = ExperimentConfig()
    cfg.device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg.dims = tuple((d, k) for d in cfg.d_grid for k in cfg.k_grid)

    out_root = Path("outputs_wpp_stiefel")
    out_root.mkdir(parents=True, exist_ok=True)
    run_tag = time.strftime("%Y%m%d_%H%M%S")
    out_dir = out_root / run_tag
    fig_dir = out_dir / "figs"
    data_dir = out_dir / "data"
    fig_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    print(f"Device: {cfg.device}")
    print(f"Output dir: {out_dir}")

    all_runs = []
    all_hist = []
    valid_dims = [(d, k) for (d, k) in cfg.dims if k < d]
    if len(valid_dims) != len(cfg.dims):
        print("Warning: found invalid (d,k) with k>=d; they will be skipped.")
    cfg.dims = tuple(valid_dims)

    for d, k in cfg.dims:
        for rep in range(cfg.reps):
            seed = cfg.base_seed + 1000 * rep + 31 * d + 7 * k
            print(f"Running d={d}, k={k}, rep={rep + 1}/{cfg.reps}, seed={seed}")
            run_metrics, history = run_single(d=d, k=k, cfg=cfg, seed=seed)
            run_metrics["rep"] = rep
            all_runs.append(run_metrics)
            for h in history:
                hh = dict(h)
                hh["d"] = d
                hh["k"] = k
                hh["rep"] = rep
                hh["seed"] = seed
                all_hist.append(hh)

    df_runs = pd.DataFrame(all_runs)
    df_hist = pd.DataFrame(all_hist)
    summary = summarize_runs(df_runs)

    df_runs.to_csv(data_dir / "run_metrics.csv", index=False)
    df_hist.to_csv(data_dir / "history_metrics.csv", index=False)
    summary.to_csv(data_dir / "summary_by_dimension.csv", index=False)

    with open(data_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, indent=2)

    panel_pdf = fig_dir / "wpp_stiefel_error_runtime.pdf"
    plot_error_runtime(summary, panel_pdf)

    print("\nSaved files:")
    print(data_dir / "config.json")
    print(data_dir / "run_metrics.csv")
    print(data_dir / "history_metrics.csv")
    print(data_dir / "summary_by_dimension.csv")
    print(panel_pdf)


if __name__ == "__main__":
    main()
