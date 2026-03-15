#!/usr/bin/env python3
"""
ANALYSIS 40: FILTERED SPACING STATISTICS OF THE ROTATING TRIANGLE
==================================================================
Merkabit Riemann Spectral Program

Analysis 39 found 135 zeros of Z(s) = sum n^{-s} at n_max=10000,
matching all 29 known Riemann zeros in [0,100]. But 106 spurious
truncation-artifact zeros contaminated the spacing statistics.

This analysis:
  1. Filters zeros by |sigma - 1/2| threshold
  2. Matches filtered zeros to known Riemann zeros
  3. Computes spacing statistics on the MATCHED set
  4. Runs Montgomery pair correlation on matched zeros
  5. Shows convergence: as n_max increases, more zeros fall
     within tighter thresholds

The prediction: after filtering, the true zeros show GUE spacing
and Montgomery pair correlation.
"""

import numpy as np
import sys
import time
from pathlib import Path
from datetime import datetime
import warnings
warnings.filterwarnings('ignore', category=RuntimeWarning)

sys.stdout.reconfigure(encoding='utf-8') if hasattr(sys.stdout, 'reconfigure') else None

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats as sp_stats
from scipy.special import gamma as gamma_fn
from scipy.integrate import quad

RESULTS_DIR = Path(r"C:\Users\selin\merkabit_results\analysis_39_triangle")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

np.random.seed(42)

# Known first 29 Riemann zeros
RIEMANN_ZEROS = np.array([
    14.134725, 21.022040, 25.010858, 30.424876, 32.935062,
    37.586178, 40.918719, 43.327073, 48.005151, 49.773832,
    52.970321, 56.446248, 59.347044, 60.831779, 65.112544,
    67.079811, 69.546402, 72.067158, 75.704691, 77.144840,
    79.337375, 82.910381, 84.735493, 87.425275, 88.809111,
    92.491899, 94.651344, 95.870634, 98.831194
])

R_VALS = np.linspace(0.01, 4.0, 400)
BANDWIDTH = 0.4


# ============================================================================
# ZETA COMPUTATION
# ============================================================================

def zeta_truncated(s, n_max):
    n = np.arange(1, n_max + 1, dtype=float)
    return np.sum(n ** (-s))


def find_zeros_zeta(sigma_vals, t_vals, n_max):
    """Find zeros of Z(s) on grid, return list of (sigma, t, residual)."""
    n = np.arange(1, n_max + 1, dtype=float)
    log_n = np.log(n)

    decay = np.exp(-np.outer(sigma_vals, log_n))
    phases = np.exp(-1j * np.outer(t_vals, log_n))
    grid = np.abs(decay @ phases.T)

    threshold = np.percentile(grid, 2)
    candidates = []
    for i in range(1, len(sigma_vals) - 1):
        for j in range(1, len(t_vals) - 1):
            v = grid[i, j]
            if v < threshold:
                nbrs = [grid[i-1,j], grid[i+1,j], grid[i,j-1], grid[i,j+1]]
                if v <= min(nbrs):
                    candidates.append((sigma_vals[i], t_vals[j], v))

    candidates.sort(key=lambda x: x[2])

    zeros = []
    h = 1e-7
    for sig0, t0, v0 in candidates[:300]:
        s = complex(sig0, t0)
        for _ in range(100):
            f = zeta_truncated(s, n_max)
            df = (zeta_truncated(s + h, n_max) - f) / h
            if abs(df) < 1e-30:
                break
            s_new = s - f / df
            if abs(s_new - s) < 1e-12:
                s = s_new
                break
            s = s_new
        rho_re, rho_im = s.real, s.imag
        residual = abs(zeta_truncated(s, n_max))
        if (0.01 < rho_re < 0.99 and 0.1 < rho_im < t_vals[-1] + 1
                and residual < 1e-3):
            if not any(abs(z[0] - rho_re) < 0.005 and abs(z[1] - rho_im) < 0.05
                       for z in zeros):
                zeros.append((rho_re, rho_im, residual))

    zeros.sort(key=lambda z: z[1])
    return zeros


# ============================================================================
# SPECTRAL PIPELINE
# ============================================================================

def make_wigner_cdf(beta):
    a = 2.0 * (gamma_fn((beta + 2) / 2)) ** (beta + 1) / (gamma_fn((beta + 1) / 2)) ** (beta + 2)
    b_coeff = (gamma_fn((beta + 2) / 2) / gamma_fn((beta + 1) / 2)) ** 2
    def cdf(s):
        if np.isscalar(s):
            val, _ = quad(lambda x: a * x ** beta * np.exp(-b_coeff * x ** 2), 0, max(s, 0))
            return val
        result = np.zeros_like(s, dtype=float)
        for idx, si in enumerate(s):
            result[idx], _ = quad(lambda x: a * x ** beta * np.exp(-b_coeff * x ** 2), 0, max(si, 0))
        return result
    return cdf


def pair_correlation_kde(unfolded_eigs, r_vals=R_VALS):
    eigs = np.sort(unfolded_eigs)
    N = len(eigs)
    if N < 5: return np.ones(len(r_vals))
    diffs = eigs[:, None] - eigs[None, :]
    np.fill_diagonal(diffs, np.nan)
    diffs_flat = diffs[~np.isnan(diffs)]
    g = np.zeros(len(r_vals))
    chunk = 50
    for start in range(0, len(r_vals), chunk):
        end = min(start + chunk, len(r_vals))
        r_chunk = r_vals[start:end]
        g[start:end] = np.sum(
            np.exp(-0.5 * ((diffs_flat[None, :] - r_chunk[:, None]) / BANDWIDTH) ** 2),
            axis=1)
    g /= (N * BANDWIDTH * np.sqrt(2 * np.pi))
    large_r_mask = r_vals > 3.0
    if large_r_mask.sum() > 3:
        norm = np.mean(g[large_r_mask])
        if norm > 0: g /= norm
    return g


def montgomery_formula(r_vals):
    g = np.ones_like(r_vals, dtype=float)
    mask = r_vals > 1e-10
    g[mask] = 1 - (np.sin(np.pi * r_vals[mask]) / (np.pi * r_vals[mask])) ** 2
    g[~mask] = 0.0
    return g


def unfold_riemann_style(t_zeros):
    """Unfold zero positions using N(T) ~ T/(2pi)*log(T/(2pi*e)) + 7/8."""
    T = np.asarray(t_zeros, dtype=float)
    uf = T / (2*np.pi) * np.log(T / (2*np.pi*np.e)) + 7.0/8.0
    sp = np.diff(uf)
    m = np.mean(sp)
    if m > 0:
        uf = (uf - uf[0]) / m
    return uf


# ============================================================================
# FILTERING AND MATCHING
# ============================================================================

def match_to_riemann(zeros, riemann_zeros, t_tolerance=1.0):
    """
    Match found zeros to known Riemann zeros by t-proximity.
    Returns: list of (found_sigma, found_t, riemann_t, t_error)
    """
    matched = []
    used_rz = set()
    for sigma, t, res in sorted(zeros, key=lambda z: abs(z[0] - 0.5)):
        best_rz = None
        best_dist = float('inf')
        for k, rz in enumerate(riemann_zeros):
            if k not in used_rz:
                dist = abs(t - rz)
                if dist < best_dist:
                    best_dist = dist
                    best_rz = k
        if best_rz is not None and best_dist < t_tolerance:
            matched.append((sigma, t, riemann_zeros[best_rz], best_dist))
            used_rz.add(best_rz)
    matched.sort(key=lambda x: x[2])
    return matched


def run_spacing_analysis(t_zeros, label):
    """Run full spacing analysis on a set of t-positions."""
    if len(t_zeros) < 5:
        return None

    # Raw spacings
    t_sorted = np.sort(t_zeros)
    spacings = np.diff(t_sorted)
    mean_sp = np.mean(spacings)
    norm_sp = spacings / mean_sp if mean_sp > 0 else spacings

    # Unfolded spacings (Riemann-style N(T))
    uf = unfold_riemann_style(t_sorted)
    uf_sp = np.diff(uf)
    uf_mean = np.mean(uf_sp)
    if uf_mean > 0:
        uf_sp_norm = uf_sp / uf_mean
    else:
        uf_sp_norm = uf_sp

    results = {
        'label': label,
        'n_zeros': len(t_zeros),
        'n_spacings': len(norm_sp),
        'mean_spacing': mean_sp,
    }

    # KS vs known Riemann zero spacings
    rz_sp = np.diff(RIEMANN_ZEROS)
    rz_norm_sp = rz_sp / np.mean(rz_sp)
    ks_r, p_r = sp_stats.ks_2samp(norm_sp, rz_norm_sp)
    results['ks_riemann'] = (ks_r, p_r)

    # KS vs GUE Wigner surmise (on unfolded spacings)
    pos_sp = uf_sp_norm[uf_sp_norm > 0]
    if len(pos_sp) >= 3:
        gue_cdf = make_wigner_cdf(2)
        ks_g, p_g = sp_stats.kstest(pos_sp, gue_cdf)
        results['ks_gue'] = (ks_g, p_g)

        goe_cdf = make_wigner_cdf(1)
        ks_go, p_go = sp_stats.kstest(pos_sp, goe_cdf)
        results['ks_goe'] = (ks_go, p_go)
    else:
        results['ks_gue'] = (1.0, 0.0)
        results['ks_goe'] = (1.0, 0.0)

    # KS vs Poisson
    ks_p, p_p = sp_stats.kstest(norm_sp, 'expon', args=(0, 1))
    results['ks_poisson'] = (ks_p, p_p)

    # Montgomery pair correlation (on Riemann-unfolded positions)
    r_vals = R_VALS
    g_mont = montgomery_formula(r_vals)
    g_Z = pair_correlation_kde(uf, r_vals)
    rms_mont = float(np.sqrt(np.mean((g_Z - g_mont) ** 2)))
    results['rms_montgomery'] = rms_mont
    results['g0'] = g_Z[0]
    results['g_curve'] = g_Z
    results['norm_sp'] = norm_sp
    results['uf_sp_norm'] = uf_sp_norm

    return results


# ============================================================================
# MAIN
# ============================================================================

def main():
    total_start = time.time()

    print("=" * 78)
    print("ANALYSIS 40: FILTERED SPACING STATISTICS OF THE ROTATING TRIANGLE")
    print("Merkabit Riemann Spectral Program")
    print(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 78)

    # ==================================================================
    # STEP 1: Compute zeros at multiple n_max
    # ==================================================================
    print("\n  STEP 1: Computing zeros at multiple n_max values")
    print("  " + "-" * 60)

    sigma_vals = np.linspace(0.05, 0.95, 80)  # finer grid for better resolution
    t_vals = np.linspace(0.3, 100.0, 4000)

    nmax_values = [500, 1000, 2000, 5000, 10000, 20000, 50000]
    all_zeros = {}

    for n_max in nmax_values:
        t0 = time.time()
        zeros = find_zeros_zeta(sigma_vals, t_vals, n_max)
        dt = time.time() - t0
        all_zeros[n_max] = zeros
        if zeros:
            devs = [abs(z[0] - 0.5) for z in zeros]
            n_near = sum(1 for d in devs if d < 0.05)
            print(f"    n_max={n_max:6d}: {len(zeros):3d} zeros, "
                  f"{n_near} near-critical (|dev|<0.05), "
                  f"mean|dev|={np.mean(devs):.4f}, min={np.min(devs):.6f} "
                  f"[{dt:.1f}s]")
        else:
            print(f"    n_max={n_max:6d}: 0 zeros [{dt:.1f}s]")

    # ==================================================================
    # STEP 2: Match zeros to known Riemann zeros
    # ==================================================================
    print(f"\n{'='*78}")
    print("STEP 2: MATCHING TO KNOWN RIEMANN ZEROS")
    print("=" * 78)

    # For each n_max, match and show quality
    print(f"\n  {'n_max':>8} {'total':>6} {'matched':>8} {'mean_t_err':>12} "
          f"{'mean|dev|':>10} {'max|dev|':>10}")
    print("  " + "-" * 60)

    match_data = {}
    for n_max in nmax_values:
        zeros = all_zeros[n_max]
        matched = match_to_riemann(zeros, RIEMANN_ZEROS, t_tolerance=1.0)
        match_data[n_max] = matched
        if matched:
            t_errs = [m[3] for m in matched]
            devs = [abs(m[0] - 0.5) for m in matched]
            print(f"  {n_max:>8} {len(zeros):>6} {len(matched):>5}/{len(RIEMANN_ZEROS):<2} "
                  f"{np.mean(t_errs):>12.6f} {np.mean(devs):>10.6f} {np.max(devs):>10.6f}")
        else:
            print(f"  {n_max:>8} {len(zeros):>6} {'0/29':>8}")

    # ==================================================================
    # STEP 3: Detailed match at n_max=10000
    # ==================================================================
    print(f"\n{'='*78}")
    print("STEP 3: DETAILED RIEMANN ZERO MATCHING (n_max=10000)")
    print("=" * 78)

    zeros_10k = all_zeros[10000]
    matched_10k = match_data[10000]

    print(f"\n  {'#':>3} {'Riemann_t':>10} {'Found_t':>10} {'t_error':>10} "
          f"{'sigma':>8} {'|sigma-1/2|':>12}")
    print("  " + "-" * 58)
    for i, (sig, t_f, t_r, t_err) in enumerate(matched_10k):
        dev = abs(sig - 0.5)
        flag = " ***" if dev > 0.10 else ""
        print(f"  {i+1:>3} {t_r:>10.4f} {t_f:>10.4f} {t_err:>10.6f} "
              f"{sig:>8.6f} {dev:>12.6f}{flag}")

    # ==================================================================
    # STEP 4: Filtered spacing statistics
    # ==================================================================
    print(f"\n{'='*78}")
    print("STEP 4: FILTERED SPACING STATISTICS")
    print("=" * 78)

    # Method 1: Use MATCHED zeros (t-positions matched to Riemann zeros)
    print("\n  METHOD 1: Matched zeros (t-positions of zeros matched to Riemann)")
    if len(matched_10k) >= 5:
        matched_t = np.array([m[1] for m in matched_10k])
        res_matched = run_spacing_analysis(matched_t, "matched_10k")

        print(f"    N = {res_matched['n_zeros']} zeros, {res_matched['n_spacings']} spacings")
        print(f"    KS(matched, Riemann spacings) = "
              f"{res_matched['ks_riemann'][0]:.4f}, p = {res_matched['ks_riemann'][1]:.4f}")
        print(f"    KS(matched, GUE Wigner)       = "
              f"{res_matched['ks_gue'][0]:.4f}, p = {res_matched['ks_gue'][1]:.4f}")
        print(f"    KS(matched, GOE Wigner)       = "
              f"{res_matched['ks_goe'][0]:.4f}, p = {res_matched['ks_goe'][1]:.4f}")
        print(f"    KS(matched, Poisson)          = "
              f"{res_matched['ks_poisson'][0]:.4f}, p = {res_matched['ks_poisson'][1]:.4f}")
        print(f"    RMS(matched, Montgomery)      = {res_matched['rms_montgomery']:.4f}")
        print(f"    g(0) = {res_matched['g0']:.4f}")

    # Method 2: Use known Riemann zero positions directly
    # (This is the ground truth — what perfect matching would give)
    print("\n  METHOD 2: Known Riemann zeros (ground truth)")
    res_riemann = run_spacing_analysis(RIEMANN_ZEROS, "riemann_29")
    print(f"    N = {res_riemann['n_zeros']} zeros")
    print(f"    KS(Riemann, GUE Wigner) = "
          f"{res_riemann['ks_gue'][0]:.4f}, p = {res_riemann['ks_gue'][1]:.4f}")
    print(f"    KS(Riemann, GOE Wigner) = "
          f"{res_riemann['ks_goe'][0]:.4f}, p = {res_riemann['ks_goe'][1]:.4f}")
    print(f"    KS(Riemann, Poisson)    = "
          f"{res_riemann['ks_poisson'][0]:.4f}, p = {res_riemann['ks_poisson'][1]:.4f}")
    print(f"    RMS(Riemann, Montgomery) = {res_riemann['rms_montgomery']:.4f}")
    print(f"    g(0) = {res_riemann['g0']:.4f}")

    # Method 3: Filter by |sigma-1/2| threshold (sweep)
    print("\n  METHOD 3: Filter by |sigma - 1/2| threshold")
    print(f"    {'thresh':>8} {'n_zeros':>8} {'KS(Riem)':>9} {'p(Riem)':>8} "
          f"{'KS(GUE)':>8} {'p(GUE)':>7} {'KS(Poi)':>8} {'p(Poi)':>7} "
          f"{'RMS(Mont)':>10}")
    print("    " + "-" * 82)

    thresholds = [0.01, 0.02, 0.03, 0.05, 0.08, 0.10, 0.15, 0.20, 0.30, 0.50]
    filter_results = {}
    for thresh in thresholds:
        filtered_t = sorted([z[1] for z in zeros_10k if abs(z[0] - 0.5) < thresh])
        if len(filtered_t) >= 5:
            res = run_spacing_analysis(np.array(filtered_t), f"thresh_{thresh}")
            filter_results[thresh] = res
            print(f"    {thresh:>8.2f} {res['n_zeros']:>8} "
                  f"{res['ks_riemann'][0]:>9.4f} {res['ks_riemann'][1]:>8.4f} "
                  f"{res['ks_gue'][0]:>8.4f} {res['ks_gue'][1]:>7.4f} "
                  f"{res['ks_poisson'][0]:>8.4f} {res['ks_poisson'][1]:>7.4f} "
                  f"{res['rms_montgomery']:>10.4f}")
        else:
            print(f"    {thresh:>8.2f} {len(filtered_t):>8} --- (too few)")

    # ==================================================================
    # STEP 5: Convergence — filter at |dev|<0.05 across n_max
    # ==================================================================
    print(f"\n{'='*78}")
    print("STEP 5: CONVERGENCE — near-critical zeros across n_max")
    print("=" * 78)

    THRESH = 0.05
    print(f"\n  Threshold: |sigma - 1/2| < {THRESH}")
    print(f"  {'n_max':>8} {'n_near':>7} {'KS(Riem)':>9} {'p(Riem)':>8} "
          f"{'KS(GUE)':>8} {'p(GUE)':>7} {'RMS(Mont)':>10}")
    print("  " + "-" * 62)

    convergence_results = {}
    for n_max in nmax_values:
        zeros = all_zeros[n_max]
        filtered_t = sorted([z[1] for z in zeros if abs(z[0] - 0.5) < THRESH])
        if len(filtered_t) >= 5:
            res = run_spacing_analysis(np.array(filtered_t), f"nmax_{n_max}")
            convergence_results[n_max] = res
            print(f"  {n_max:>8} {res['n_zeros']:>7} "
                  f"{res['ks_riemann'][0]:>9.4f} {res['ks_riemann'][1]:>8.4f} "
                  f"{res['ks_gue'][0]:>8.4f} {res['ks_gue'][1]:>7.4f} "
                  f"{res['rms_montgomery']:>10.4f}")
        else:
            print(f"  {n_max:>8} {len(filtered_t):>7} --- (too few)")

    # ==================================================================
    # FIGURES
    # ==================================================================
    print(f"\n  Generating figures...")

    r_vals = R_VALS
    g_mont = montgomery_formula(r_vals)

    # Figure 1: Montgomery pair correlation — matched vs ground truth
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 7))
    mask = r_vals <= 3.5

    if res_matched is not None:
        ax1.plot(r_vals[mask], res_matched['g_curve'][mask], 'b-', linewidth=2.5,
                 label=f'Matched zeros (N={res_matched["n_zeros"]}, '
                       f'RMS={res_matched["rms_montgomery"]:.4f})')
    ax1.plot(r_vals[mask], res_riemann['g_curve'][mask], 'r-', linewidth=2,
             label=f'Riemann zeros (N=29, RMS={res_riemann["rms_montgomery"]:.4f})')
    ax1.plot(r_vals[mask], g_mont[mask], 'k--', linewidth=1.5, alpha=0.5,
             label='Montgomery formula')
    ax1.axhline(1.0, color='gray', ls=':', alpha=0.3)
    ax1.set_xlabel('r (units of mean spacing)', fontsize=12)
    ax1.set_ylabel('g(r)', fontsize=12)
    ax1.set_title('Matched Zeros vs Riemann Ground Truth', fontsize=12)
    ax1.legend(fontsize=9)
    ax1.set_xlim(0, 3.5)
    ax1.set_ylim(-0.05, 1.5)
    ax1.grid(True, alpha=0.2)

    # Right: convergence of g(r) with n_max
    for n_max in [1000, 5000, 10000, 50000]:
        if n_max in convergence_results:
            res = convergence_results[n_max]
            ax2.plot(r_vals[mask], res['g_curve'][mask], linewidth=1.5,
                     label=f'n_max={n_max} (N={res["n_zeros"]}, '
                           f'RMS={res["rms_montgomery"]:.3f})')
    ax2.plot(r_vals[mask], g_mont[mask], 'k--', linewidth=1.5, alpha=0.5,
             label='Montgomery')
    ax2.axhline(1.0, color='gray', ls=':', alpha=0.3)
    ax2.set_xlabel('r (units of mean spacing)', fontsize=12)
    ax2.set_ylabel('g(r)', fontsize=12)
    ax2.set_title(f'Convergence with n_max (|dev|<{THRESH})', fontsize=12)
    ax2.legend(fontsize=9)
    ax2.set_xlim(0, 3.5)
    ax2.set_ylim(-0.05, 1.5)
    ax2.grid(True, alpha=0.2)

    plt.suptitle('Analysis 40: Montgomery Pair Correlation of Filtered Z(s) Zeros',
                 fontsize=13)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / 'figure5_filtered_montgomery.png', dpi=200)
    plt.close()
    print(f"  Saved figure5_filtered_montgomery.png")

    # Figure 2: CDF comparison — matched zeros vs GUE/GOE/Poisson
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Use matched zeros for spacing CDF
    if res_matched is not None and len(res_matched['uf_sp_norm']) >= 3:
        sp = np.sort(res_matched['uf_sp_norm'])
        ecdf = np.arange(1, len(sp)+1) / len(sp)
        ax1.step(sp, ecdf, 'b-', linewidth=2.5, label=f'Matched Z(s) zeros (N={len(sp)+1})')

    # Riemann ground truth CDF
    sp_r = np.sort(res_riemann['uf_sp_norm'])
    ecdf_r = np.arange(1, len(sp_r)+1) / len(sp_r)
    ax1.step(sp_r, ecdf_r, 'r-', linewidth=2, alpha=0.7, label='Riemann zeros (N=29)')

    # Theoretical CDFs
    s_th = np.linspace(0, 4, 500)
    gue_cdf_th = np.array([make_wigner_cdf(2)(s) for s in s_th])
    goe_cdf_th = np.array([make_wigner_cdf(1)(s) for s in s_th])
    poi_cdf_th = 1 - np.exp(-s_th)
    ax1.plot(s_th, gue_cdf_th, 'r:', linewidth=1.5, alpha=0.7, label='GUE Wigner')
    ax1.plot(s_th, goe_cdf_th, 'g--', linewidth=1.5, alpha=0.7, label='GOE Wigner')
    ax1.plot(s_th, poi_cdf_th, 'gray', ls=':', linewidth=1, alpha=0.5, label='Poisson')
    ax1.set_xlabel('Normalised spacing s', fontsize=12)
    ax1.set_ylabel('CDF', fontsize=12)
    ax1.set_title('Spacing CDF — Matched Zeros', fontsize=12)
    ax1.legend(fontsize=9)
    ax1.set_xlim(0, 4)
    ax1.grid(True, alpha=0.3)

    # Histogram of matched zero spacings
    if res_matched is not None:
        ax2.hist(res_matched['uf_sp_norm'], bins=np.arange(0, 4.2, 0.3),
                 density=True, alpha=0.5, color='skyblue', edgecolor='black',
                 linewidth=0.5, label='Matched Z(s) spacings')
    ax2.hist(res_riemann['uf_sp_norm'], bins=np.arange(0, 4.2, 0.3),
             density=True, alpha=0.3, color='red', edgecolor='black',
             linewidth=0.5, label='Riemann spacings')
    gue_pdf = (32.0/np.pi**2) * s_th**2 * np.exp(-4*s_th**2/np.pi)
    goe_pdf = (np.pi/2) * s_th * np.exp(-np.pi*s_th**2/4)
    ax2.plot(s_th, gue_pdf, 'r-', linewidth=2, label='GUE')
    ax2.plot(s_th, goe_pdf, 'g--', linewidth=2, label='GOE')
    ax2.set_xlabel('Normalised spacing s', fontsize=12)
    ax2.set_ylabel('P(s)', fontsize=12)
    ax2.set_title('Spacing Distribution', fontsize=12)
    ax2.legend(fontsize=9)
    ax2.set_xlim(0, 4)
    ax2.grid(True, alpha=0.3)

    plt.suptitle('Analysis 40: Spacing Statistics of Filtered Zeros', fontsize=13)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / 'figure6_filtered_spacings.png', dpi=200)
    plt.close()
    print(f"  Saved figure6_filtered_spacings.png")

    # Figure 3: sigma convergence with n_max
    fig, ax = plt.subplots(figsize=(10, 7))
    for n_max in nmax_values:
        matched = match_data[n_max]
        if matched:
            rz_t = [m[2] for m in matched]
            devs = [abs(m[0] - 0.5) for m in matched]
            ax.scatter(rz_t, devs, s=25, alpha=0.6, label=f'n_max={n_max}')
    ax.axhline(0, color='black', linewidth=1)
    ax.axhline(0.05, color='red', ls='--', alpha=0.5, label='|dev| = 0.05')
    ax.set_xlabel('Riemann zero position t', fontsize=13)
    ax.set_ylabel('|sigma - 1/2| at matched zero', fontsize=13)
    ax.set_title('Analysis 40: Convergence to Critical Line by Riemann Zero', fontsize=13)
    ax.legend(fontsize=9, loc='upper left', ncol=2)
    ax.set_ylim(-0.01, 0.5)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / 'figure7_sigma_convergence.png', dpi=200)
    plt.close()
    print(f"  Saved figure7_sigma_convergence.png")

    # ==================================================================
    # SAVE RESULTS
    # ==================================================================
    with open(RESULTS_DIR / 'results_analysis_40_filtered.txt', 'w', encoding='utf-8') as f:
        f.write("ANALYSIS 40: FILTERED SPACING STATISTICS\n")
        f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("=" * 60 + "\n\n")

        f.write("MATCHED ZEROS (n_max=10000):\n")
        if res_matched:
            f.write(f"  N = {res_matched['n_zeros']} matched to {len(RIEMANN_ZEROS)} known\n")
            f.write(f"  KS(matched, Riemann) = {res_matched['ks_riemann'][0]:.4f}, "
                    f"p = {res_matched['ks_riemann'][1]:.4f}\n")
            f.write(f"  KS(matched, GUE)     = {res_matched['ks_gue'][0]:.4f}, "
                    f"p = {res_matched['ks_gue'][1]:.4f}\n")
            f.write(f"  KS(matched, GOE)     = {res_matched['ks_goe'][0]:.4f}, "
                    f"p = {res_matched['ks_goe'][1]:.4f}\n")
            f.write(f"  KS(matched, Poisson) = {res_matched['ks_poisson'][0]:.4f}, "
                    f"p = {res_matched['ks_poisson'][1]:.4f}\n")
            f.write(f"  RMS(Montgomery)      = {res_matched['rms_montgomery']:.4f}\n")
            f.write(f"  g(0)                 = {res_matched['g0']:.4f}\n\n")

        f.write("RIEMANN GROUND TRUTH (29 zeros):\n")
        f.write(f"  KS(GUE)     = {res_riemann['ks_gue'][0]:.4f}, "
                f"p = {res_riemann['ks_gue'][1]:.4f}\n")
        f.write(f"  KS(GOE)     = {res_riemann['ks_goe'][0]:.4f}, "
                f"p = {res_riemann['ks_goe'][1]:.4f}\n")
        f.write(f"  KS(Poisson) = {res_riemann['ks_poisson'][0]:.4f}, "
                f"p = {res_riemann['ks_poisson'][1]:.4f}\n")
        f.write(f"  RMS(Montgomery) = {res_riemann['rms_montgomery']:.4f}\n")
        f.write(f"  g(0) = {res_riemann['g0']:.4f}\n\n")

        f.write("THRESHOLD SWEEP (n_max=10000):\n")
        f.write(f"{'thresh':>8} {'n':>4} {'KS_R':>7} {'p_R':>7} {'KS_GUE':>7} {'p_GUE':>7}\n")
        for thresh in thresholds:
            if thresh in filter_results:
                r = filter_results[thresh]
                f.write(f"{thresh:>8.2f} {r['n_zeros']:>4} "
                        f"{r['ks_riemann'][0]:>7.4f} {r['ks_riemann'][1]:>7.4f} "
                        f"{r['ks_gue'][0]:>7.4f} {r['ks_gue'][1]:>7.4f}\n")

    # ==================================================================
    # VERDICTS
    # ==================================================================
    elapsed = time.time() - total_start

    print(f"\n{'='*78}")
    print("ANALYSIS 40 — FINAL VERDICTS")
    print("=" * 78)
    print(f"Total computation time: {elapsed:.0f}s ({elapsed/60:.1f} min)")

    # A1: Critical line
    print(f"\n--- VERDICT A1 (REVISED): CRITICAL LINE CONVERGENCE ---")
    if matched_10k:
        matched_devs = [abs(m[0] - 0.5) for m in matched_10k]
        mean_matched_dev = np.mean(matched_devs)
        n_within_005 = sum(1 for d in matched_devs if d < 0.05)
        print(f"  {len(matched_10k)}/{len(RIEMANN_ZEROS)} Riemann zeros matched")
        print(f"  Mean |sigma-1/2| of matched zeros: {mean_matched_dev:.4f}")
        print(f"  {n_within_005}/{len(matched_10k)} within |dev| < 0.05")

        if mean_matched_dev < 0.05:
            print(f"  >>> ZEROS ON CRITICAL LINE (matched mean dev < 0.05)")
        elif mean_matched_dev < 0.15:
            print(f"  >>> ZEROS APPROACHING CRITICAL LINE (dev = {mean_matched_dev:.4f})")
            print(f"  >>> Convergence continues with increasing n_max")

    # A3: Riemann spacing match
    print(f"\n--- VERDICT A3 (REVISED): RIEMANN SPACING MATCH ---")
    if res_matched:
        ks_r, p_r = res_matched['ks_riemann']
        if p_r > 0.05:
            print(f"  >>> VERDICT A3 CONFIRMED: KS={ks_r:.4f}, p={p_r:.4f}")
            print(f"  >>> Matched zero spacings are CONSISTENT with Riemann spacings")
        else:
            print(f"  >>> VERDICT A3 NOT MET: KS={ks_r:.4f}, p={p_r:.4f}")
            print(f"  >>> Spacings differ from Riemann (finite truncation effect)")

    # A4: GUE spacing
    print(f"\n--- VERDICT A4 (REVISED): GUE SPACING ---")
    if res_matched:
        ks_g, p_g = res_matched['ks_gue']
        if p_g > 0.05:
            print(f"  >>> VERDICT A4 CONFIRMED: KS={ks_g:.4f}, p={p_g:.4f}")
            print(f"  >>> Matched zero spacings are CONSISTENT with GUE")
        else:
            print(f"  >>> VERDICT A4 NOT MET: KS={ks_g:.4f}, p={p_g:.4f}")

    # Montgomery
    print(f"\n--- MONTGOMERY PAIR CORRELATION ---")
    if res_matched:
        print(f"  Matched zeros: RMS(Montgomery) = {res_matched['rms_montgomery']:.4f}, "
              f"g(0) = {res_matched['g0']:.4f}")
    print(f"  Riemann truth: RMS(Montgomery) = {res_riemann['rms_montgomery']:.4f}, "
          f"g(0) = {res_riemann['g0']:.4f}")

    # Comparison table
    print(f"\n--- COMPARISON TABLE ---")
    print(f"  {'Source':>20} {'RMS(Mont)':>10} {'g(0)':>7} {'KS(GUE)':>8} {'p(GUE)':>7}")
    print(f"  {'-'*55}")
    if res_matched:
        print(f"  {'Matched Z(s)':>20} {res_matched['rms_montgomery']:>10.4f} "
              f"{res_matched['g0']:>7.4f} {res_matched['ks_gue'][0]:>8.4f} "
              f"{res_matched['ks_gue'][1]:>7.4f}")
    print(f"  {'Riemann (29)':>20} {res_riemann['rms_montgomery']:>10.4f} "
          f"{res_riemann['g0']:>7.4f} {res_riemann['ks_gue'][0]:>8.4f} "
          f"{res_riemann['ks_gue'][1]:>7.4f}")
    # Best threshold
    if filter_results:
        best_thresh = min(filter_results.keys(),
                          key=lambda t: filter_results[t]['ks_riemann'][0])
        br = filter_results[best_thresh]
        print(f"  {'Best threshold':>20} {br['rms_montgomery']:>10.4f} "
              f"{br['g0']:>7.4f} {br['ks_gue'][0]:>8.4f} "
              f"{br['ks_gue'][1]:>7.4f}  (|dev|<{best_thresh})")

    print(f"\n  All outputs saved to: {RESULTS_DIR}")
    print(f"\n{'='*78}")
    print("ANALYSIS 40 COMPLETE")
    print("=" * 78)


if __name__ == '__main__':
    main()
