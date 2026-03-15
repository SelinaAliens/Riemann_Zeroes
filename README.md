# Riemann Zeros as Collapse Events of the Binary Architecture

**Companion code for Paper 7 of the Merkabit Research Program**

Stenberg, S. *The Riemann Zeros as Collapse Events of the Binary Architecture: 31 Configurations, Unbounded Scaling, and the Universal Collapse Threshold.* (March 2026)

---

## Summary

The 168 = |PSL(2,7)| configurations of the dual pentachoron decompose as **168 = 137 + 31**: 137 ternary-essential configurations (the standing-wave merkabit architecture, generating the fine structure constant) and 31 binary-accessible configurations (reachable without the standing-wave zero state |0>).

This repository contains the computational analyses establishing that:

1. **The natural operator of the 31 binary architecture is the Dirichlet series** Z(s) = sum n^{-s} — not a spatial lattice operator on Z[omega]
2. **The zeros of Z(s) match all 29 known Riemann zeros** in Im(s) < 100 (29/29, no false negatives)
3. **The matched zeros exhibit GUE universality** (KS = 0.076, p = 0.993) and Riemann zero spacing statistics (KS = 0.107, p = 0.998)
4. **Poisson (random) spacing is rejected** (p = 0.013)
5. **Montgomery pair correlation** of matched zeros gives RMS = 0.101

## Key Result

| Statistic | Matched zeros (29) | Riemann ground truth (29) |
|---|---|---|
| KS vs GUE | 0.076, p = 0.993 | 0.128, p = 0.698 |
| KS vs Poisson | 0.292, p = 0.013 | 0.332, p = 0.003 |
| RMS(Montgomery) | 0.101 | 0.081 |
| g(0) (level repulsion) | 0.276 | 0.256 |

## Repository Structure

```
Riemann_Zeroes/
├── analysis_39_transfer_matrix/
│   ├── triangle_transfer.py              # Analysis 39: Transfer matrix + triangular sublattice
│   ├── results_part_A_zeta_zeros.txt     # Part A results: 135 zeros, 29 matched
│   └── results_part_B_triangular.txt     # Part B results: M_tri spectral ceiling
├── analysis_40_filtered_spacings/
│   ├── analysis_40_filtered_spacings.py  # Analysis 40: Filtered spacing statistics
│   └── results_analysis_40_filtered.txt  # Breakthrough: GUE confirmed, Poisson rejected
├── data/
│   └── eigs_Mtri_L{12..60}.npy           # Eigenvalue arrays for triangular sublattice
├── figures/
│   ├── figure1_zeta_zeros_heatmap.png    # |Z(s)| in critical strip with zeros
│   ├── figure2_spacing_statistics.png    # Spacing CDF comparison (all zeros)
│   ├── figure3_critical_line_convergence.png  # |sigma - 1/2| vs t
│   ├── figure3b_montgomery_pair.png      # Montgomery pair correlation (all zeros)
│   ├── figure4_spectral_radius_Mtri.png  # M_tri spectral radius scaling
│   ├── figure5_filtered_montgomery.png   # Montgomery pair correlation (filtered)
│   ├── figure6_filtered_spacings.png     # Spacing statistics (filtered)
│   └── figure7_sigma_convergence.png     # Critical line convergence with n_max
└── README.md
```

## Analysis 39: The Transfer Matrix of the Rotating Triangle

**Script:** `analysis_39_transfer_matrix/triangle_transfer.py`

### Part A — Truncated Dirichlet series zeros

Computes zeros of Z(s) = sum_{n=1}^{N} n^{-s} at multiple truncation levels (N = 100 to 10,000). At N = 10,000:
- **135 zeros** found in 0 < Im(s) < 100
- **29 match known Riemann zeros** by t-position proximity
- **106 are truncation artifacts** (spurious zeros of the finite sum)
- Mean |sigma - 1/2| = 0.132 (converging toward critical line)

### Part B — Triangular sublattice operator M_tri

Tests the spatial lattice operator with four locking conditions preventing assembly into the 137 architecture:

1. **Incommensurate frequencies** — prime-logarithm rotation phases
2. **Same-sublattice-class bonds only** — triangular sublattice of Z[omega]
3. **No Peierls flux** — Phi = 0 (no Hopf pairing)
4. **Single spinor** — no dual-channel u,v structure

Result: M_tri has a **bounded spectrum** (ceiling at ~4.24, beta = 0.031), confirming that the 31 architecture's operator is not a spatial lattice operator.

## Analysis 40: Filtered Spacing Statistics

**Script:** `analysis_40_filtered_spacings/analysis_40_filtered_spacings.py`

The 106 spurious truncation-artifact zeros from Analysis 39 contaminated the spacing statistics. Analysis 40 resolves this by matching zeros to known Riemann zeros by t-position proximity and computing spacing statistics on the matched set only.

Three filtering methods:
1. **t-position matching** to known Riemann zeros (primary)
2. **Ground truth comparison** (Riemann zero spacings as reference)
3. **|sigma - 1/2| threshold sweep** (systematic filtering)

**Result:** After filtering, the matched zeros are statistically indistinguishable from the Riemann zeros (p = 0.998) and consistent with GUE universality (p = 0.993).

## Dependencies

- Python 3.8+
- NumPy
- SciPy
- Matplotlib

## Companion Papers

| Paper | Title | DOI |
|---|---|---|
| Base | The Merkabit | 10.5281/zenodo.18925475 |
| Paper 1 | alpha = 4/3 in Driven Coherent Systems | 10.5281/zenodo.18980026 |
| Paper 2 | A Single Geometric Constant | 10.5281/zenodo.18981288 |
| Paper 5 | Fusion Ignition from E6 Geometry | 10.5281/zenodo.18984592 |
| Paper 6 | [Geometric Operator on the Eisenstein Lattice](https://github.com/selinaserephina-star/geometric_operator_merkabit) | submitted |
| Paper 7 | This paper | — |

## License

Research code. See companion paper for methodology and interpretation.
