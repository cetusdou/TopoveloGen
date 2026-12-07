# Numerical results for PRE Figures 4-6

These tables accompany Jingyu Dou and Chunhe Li, *RNA kinetic memory and the
limits of low-dimensional velocity representations*
([article DOI](https://doi.org/10.1103/j49m-c6vb)). They contain archived
numerical outputs from the synthetic-data experiments. The steps below recover
the plotted numerical summaries from the CSVs. Compute means across seeds
before rounding. For seed standard deviations, use the sample standard deviation.

## Figure 4 and Supplemental Figure S23

- [Velocity eigenvalues](kinetic_memory_velocity_spectrum/eigenvalues.csv) and
  [seed metrics](kinetic_memory_velocity_spectrum/seed_metrics.csv) support
  panels A, B, and D. Select `window=full`. In A, average the raw-reference
  eigenvalue `fraction` by `rate_scale` and `mode`. In B and D, average
  `participation_rank`, `top2_retention`, and `state_pca_retention` as
  applicable by `rate_scale` and `reference_kind`. The `raw` reference is
  the sampled RNA derivative and `fixed_count` is its fixed-neighborhood
  smoothed counterpart.
- [Fourier-band metrics](kinetic_memory_frequency_covariance/band_metrics.csv)
  support panel C. Select `panel=matched_snapshots` and `cutoff=3` (rad/time).
  For the high-frequency contributions, select `band=high` and average
  `trace_share` and `total_share_modes3_6` by `rate_scale`.
  The corresponding [frequency seed metrics](kinetic_memory_frequency_covariance/seed_metrics.csv)
  include `baseline_top2_overlap` and the dense and matched-snapshot results
  used in Supplemental Figure S23.

## Figure 5C-E

- The [dataset scores](revision_m10_audit/converged_benchmark/per_seed.csv)
  contain three methods evaluated on 18 simulated datasets, with six seeds
  per topology. Group by `topology` and `method` and calculate the mean and
  standard deviation for `cosine_similarity` (C), `fitted_nrmse` (D), and
  `raw_norm_ratio` (E). The [summary](revision_m10_audit/converged_benchmark/summary.csv)
  stores these aggregates.
- The [training checks](revision_m10_audit/converged_benchmark/provenance.csv)
  record the selected training settings and late-training stability metrics.
  Panels A and B show vector fields from a representative dataset and require
  the corresponding cell-level fields.

## Figure 6

- A uses [matched-projection seed metrics](revision_projection_closure/seed_metrics.csv).
  Select `region=all` and operators `pca_linear`,
  `umap_positive_cosine_kernel`, and `scvelo_native_umap`. Group by
  `topology` and `operator` and summarize `mean_delta_vs_gene`.
- B uses the [PCA decomposition by seed](projection_error_decomposition/seed_metrics.csv)
  and its [summary](projection_error_decomposition/summary.csv). Average
  `mean_retained_term`, `mean_discarded_term`, and their sum `mean_delta`
  by topology.
- C and D use [input-control seed metrics](scvelo_error_origin/variant_metrics.csv).
  Select `variant=ideal` for continuous RNA-state input and
  `variant=observed` for capture-corrected observed input. In C, summarize
  `mean_cosine_gene` and `mean_cosine_pca` for the cycle and subtract the
  continuous-input mean from the observed-input mean. In D, average
  `prediction_pca_energy_fraction` and `prediction_off_pca_energy_fraction`
  by topology and input.
