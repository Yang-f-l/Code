import os
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt


matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
matplotlib.rcParams["font.family"] = "serif"
plt.style.use("default")


SUMMARY_CSV = "../Conformal_Prediction/outputs_star_semisynth/summary.csv"
OUT_DIR = "./outputs_star_from_summary"
FIG_DIR = os.path.join(OUT_DIR, "figs")
DATA_DIR = os.path.join(OUT_DIR, "data")


def ensure_dir(p):
    os.makedirs(p, exist_ok=True)


def add_ci_columns(df, mean_col, sd_col, n_col):
    out = df.copy()
    out["ci95"] = 1.96 * out[sd_col] / np.sqrt(np.maximum(out[n_col], 1))
    out["lo"] = out[mean_col] - out["ci95"]
    out["hi"] = out[mean_col] + out["ci95"]
    return out


def plot_facets(df, mean_col, sd_col, out_pdf, ylabel):
    alphas = sorted(df["alpha_total"].unique())
    gammas = sorted(df["gamma"].unique())
    n_cols = 3
    n_rows = int(np.ceil(len(alphas) / n_cols))

    colors = {
        "Baseline OTCP": "#4a6fa5",
        "Weighted-OTCP": "#d62828",
    }
    line_styles = {
        "Baseline OTCP": ":",
        "Weighted-OTCP": "-",
    }
    markers = {
        "Baseline OTCP": "s",
        "Weighted-OTCP": "o",
    }

    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(15.8, 11.7), sharex=True, sharey=False, facecolor="white"
    )
    axes = np.array(axes).reshape(-1)

    for i, a in enumerate(alphas):
        ax = axes[i]
        sub = df[df["alpha_total"] == a].copy()
        target = 1.0 - a / 2.0
        ax.axhline(target, color="#222222", linestyle="--", linewidth=1.3, alpha=0.85)

        # Baseline
        b = sub.sort_values("gamma")
        b = add_ci_columns(b, f"{mean_col}_unweighted_mean", f"{sd_col}_unweighted_sd", "n")
        ax.plot(
            b["gamma"], b[f"{mean_col}_unweighted_mean"],
            color=colors["Baseline OTCP"], linestyle=line_styles["Baseline OTCP"],
            marker=markers["Baseline OTCP"], linewidth=2.1, markersize=5, label="Baseline OTCP"
        )
        ax.fill_between(
            b["gamma"], b["lo"], b["hi"], color=colors["Baseline OTCP"], alpha=0.10, linewidth=0
        )

        # Weighted
        w = sub.sort_values("gamma")
        w = add_ci_columns(w, f"{mean_col}_weighted_mean", f"{sd_col}_weighted_sd", "n")
        ax.plot(
            w["gamma"], w[f"{mean_col}_weighted_mean"],
            color=colors["Weighted-OTCP"], linestyle=line_styles["Weighted-OTCP"],
            marker=markers["Weighted-OTCP"], linewidth=2.6, markersize=5.5, label="Weighted-OTCP"
        )
        ax.fill_between(
            w["gamma"], w["lo"], w["hi"], color=colors["Weighted-OTCP"], alpha=0.16, linewidth=0
        )

        ax.set_title(rf"$\alpha={a:.2f}$", fontsize=12.5)
        ax.set_xticks(gammas)
        ax.set_ylim(max(0.0, target - 0.15), 1.0)
        ax.grid(axis="y", color="#e8ecf2", linewidth=0.9)
        ax.grid(axis="x", color="#f3f5f8", linewidth=0.6, alpha=0.65)
        if i >= len(alphas) - n_cols:
            ax.set_xlabel(r"Shift strength $\gamma$", fontsize=12)
        if i % n_cols == 0:
            ax.set_ylabel(ylabel, fontsize=12)
        for sp in ["top", "right"]:
            ax.spines[sp].set_visible(False)

    for k in range(len(alphas), len(axes)):
        axes[k].axis("off")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="center right", bbox_to_anchor=(0.985, 0.5), frameon=False, fontsize=12.8)
    fig.tight_layout(rect=[0, 0, 0.88, 1])
    fig.savefig(out_pdf, dpi=320, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def plot_facets_y0_y1_side_by_side(df, out_pdf):
    alphas = sorted(df["alpha_total"].unique())
    gammas = sorted(df["gamma"].unique())
    n_alpha_cols = 3
    n_rows = int(np.ceil(len(alphas) / n_alpha_cols))
    n_cols = 2 * n_alpha_cols  # (Y0, Y1) pair per alpha-slot

    colors = {
        "Baseline OTCP": "#4a6fa5",
        "Weighted-OTCP": "#d62828",
    }
    line_styles = {
        "Baseline OTCP": ":",
        "Weighted-OTCP": "-",
    }
    markers = {
        "Baseline OTCP": "s",
        "Weighted-OTCP": "o",
    }

    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(25.0, 11.8), sharex=True, sharey=False, facecolor="white"
    )
    axes = np.asarray(axes)
    if n_rows == 1:
        axes = axes.reshape(1, -1)

    for i, a in enumerate(alphas):
        r = i // n_alpha_cols
        c_pair = (i % n_alpha_cols) * 2
        sub = df[df["alpha_total"] == a].copy()
        target = 1.0 - a / 2.0

        for c_offset, y_name in enumerate(["covY0", "covY1"]):
            ax = axes[r, c_pair + c_offset]
            ax.axhline(target, color="#222222", linestyle="--", linewidth=1.2, alpha=0.85)

            b = sub.sort_values("gamma")
            b = add_ci_columns(b, f"{y_name}_unweighted_mean", f"{y_name}_unweighted_sd", "n")
            ax.plot(
                b["gamma"], b[f"{y_name}_unweighted_mean"],
                color=colors["Baseline OTCP"], linestyle=line_styles["Baseline OTCP"],
                marker=markers["Baseline OTCP"], linewidth=2.0, markersize=4.8, label="Baseline OTCP"
            )
            ax.fill_between(
                b["gamma"], b["lo"], b["hi"], color=colors["Baseline OTCP"], alpha=0.10, linewidth=0
            )

            w = sub.sort_values("gamma")
            w = add_ci_columns(w, f"{y_name}_weighted_mean", f"{y_name}_weighted_sd", "n")
            ax.plot(
                w["gamma"], w[f"{y_name}_weighted_mean"],
                color=colors["Weighted-OTCP"], linestyle=line_styles["Weighted-OTCP"],
                marker=markers["Weighted-OTCP"], linewidth=2.5, markersize=5.2, label="Weighted-OTCP"
            )
            ax.fill_between(
                w["gamma"], w["lo"], w["hi"], color=colors["Weighted-OTCP"], alpha=0.16, linewidth=0
            )

            title_y = "Y(0)" if y_name == "covY0" else "Y(1)"
            ax.set_title(rf"$\alpha={a:.2f}$, {title_y}", fontsize=11.3)
            ax.set_xticks(gammas)
            ax.set_ylim(max(0.0, target - 0.15), 1.0)
            ax.grid(axis="y", color="#e8ecf2", linewidth=0.8)
            ax.grid(axis="x", color="#f3f5f8", linewidth=0.55, alpha=0.65)
            if r == n_rows - 1:
                ax.set_xlabel(r"Shift strength $\gamma$", fontsize=10.8)
            if c_pair == 0 and c_offset == 0:
                ax.set_ylabel("Coverage", fontsize=11.2)
            for sp in ["top", "right"]:
                ax.spines[sp].set_visible(False)

    total_slots = n_rows * n_alpha_cols
    for j in range(len(alphas), total_slots):
        rr = j // n_alpha_cols
        cc = (j % n_alpha_cols) * 2
        axes[rr, cc].axis("off")
        axes[rr, cc + 1].axis("off")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="center right", bbox_to_anchor=(0.985, 0.5),
        frameon=False, fontsize=12.6
    )
    fig.tight_layout(rect=[0, 0, 0.93, 1])
    fig.savefig(out_pdf, dpi=320, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def build_tidy_summary(df):
    rows = []
    for _, r in df.iterrows():
        for method, mkey, skey in [
            ("Baseline OTCP", "unweighted", "unweighted"),
            ("Weighted-OTCP", "weighted", "weighted"),
        ]:
            rows.append({
                "gamma": r["gamma"],
                "alpha_total": r["alpha_total"],
                "n": r["n"],
                "method": method,
                "covY0_mean": r[f"covY0_{mkey}_mean"],
                "covY0_sd": r[f"covY0_{skey}_sd"],
                "covY1_mean": r[f"covY1_{mkey}_mean"],
                "covY1_sd": r[f"covY1_{skey}_sd"],
            })
    out = pd.DataFrame(rows)
    out["covY0_ci95"] = 1.96 * out["covY0_sd"] / np.sqrt(np.maximum(out["n"], 1))
    out["covY1_ci95"] = 1.96 * out["covY1_sd"] / np.sqrt(np.maximum(out["n"], 1))
    return out


def main():
    ensure_dir(OUT_DIR)
    ensure_dir(FIG_DIR)
    ensure_dir(DATA_DIR)

    df = pd.read_csv(SUMMARY_CSV)
    df = df.sort_values(["alpha_total", "gamma"]).reset_index(drop=True)

    y1_pdf = os.path.join(FIG_DIR, "star_sensitivity_y1_from_summary.pdf")
    y0_pdf = os.path.join(FIG_DIR, "star_sensitivity_y0_from_summary.pdf")
    side_pdf = os.path.join(FIG_DIR, "star_sensitivity_y0_y1_side_by_side_from_summary.pdf")
    tidy_csv = os.path.join(DATA_DIR, "star_summary_tidy_with_ci.csv")

    plot_facets(df, mean_col="covY1", sd_col="covY1", out_pdf=y1_pdf, ylabel="Coverage for $Y(1)$")
    plot_facets(df, mean_col="covY0", sd_col="covY0", out_pdf=y0_pdf, ylabel="Coverage for $Y(0)$")
    plot_facets_y0_y1_side_by_side(df, side_pdf)

    tidy = build_tidy_summary(df)
    tidy.to_csv(tidy_csv, index=False)

    print("Saved:")
    print(y1_pdf)
    print(y0_pdf)
    print(side_pdf)
    print(tidy_csv)


if __name__ == "__main__":
    main()
