# Anonymous Reproducibility Code Bundle (Paper-Only Experiments)

## Included experiments

### Experiment I: Validity of weighted OT-CP under covariate shift
- `otcp_case4_styled.py`
  - Implements the four robustness cases and compares baseline vs weighted OT-CP.
  - Produces coverage/volume outputs and publication-style figures.

### Experiment II: EOT-based interval fusion
- `eot_shrinkage_prototype.py`
  - Main EOT-vs-Minkowski comparison (area/coverage under simulation).
- `eot_shrinkage_localx.py`
  - Local-`x` EOT analysis with kernel localization.

### Experiment III: Dimensional reduction (WPP)
- `wpp_stiefel_benchmark.py`
  - WPP/Stiefel subspace recovery benchmark.
  - Saves runtime and subspace-error summaries and figures.

### Real-world experiment: STAR semi-synthetic robustness
- `star_semisynth_sensitivity_ci.py`
  - STAR semi-synthetic sensitivity experiment.
- `plot_star_from_summary.py`
  - Replot utility from an existing STAR summary table.

## Dependency note
Some scripts import from a sibling folder:
- `functions.py`

## Recommended Python packages
- `numpy`, `pandas`, `matplotlib`, `seaborn`, `scikit-learn`, `scipy`
- `torch` 
- `pot` 

## Typical outputs
Each script writes results to local `./outputs_*` directories (CSV + PDF figures).

## Quick run examples
```bash
python otcp_case4_styled.py
python eot_shrinkage_prototype.py
python eot_shrinkage_localx.py
python wpp_stiefel_benchmark.py
python star_semisynth_sensitivity_ci.py
```
