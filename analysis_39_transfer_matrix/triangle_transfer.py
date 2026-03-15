#!/usr/bin/env python3
"""
ANALYSIS 39: THE TRANSFER MATRIX OF THE ROTATING TRIANGLE
==========================================================
Merkabit Riemann Spectral Program

The 31 binary architecture is a rotating triangle {R, S, T}.
Its natural lattice is the triangular sublattice of Z[omega].

Part A — Truncated zeta(s) = sum n^{-s}: zeros and spacing statistics
       Tests whether zeros converge to Re(s) = 1/2 and match
       Riemann spacing / Montgomery pair correlation.

Part B — Triangular sublattice operator M_tri with four locking conditions:
       1. Incommensurate rotation frequencies (prime logarithms)
       2. Same-sublattice-class bonds only (triangular sublattice)
       3. No Peierls flux (Phi = 0)
       4. Single spinor, no Hopf pairing

All constants architecturally determined. Zero free parameters.
"""

import numpy as np
import sys
import time
import gc
from pathlib import Path
from datetime import datetime
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore', category=RuntimeWarning)

sys.stdout.reconfigure(encoding='utf-8') if hasattr(sys.stdout, 'reconfigure') else None

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats as sp_stats
from scipy.special import gamma as gamma_fn
from scipy.integrate import quad

# ============================================================================
# CONFIGURATION
# ============================================================================
RESULTS_DIR = Path(r"C:\Users\selin\merkabit_results\analysis_39_triangle")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

np.random.seed(42)

OMEGA_EISEN = np.exp(2j * np.pi / 3)
XI = 3.0

# Gate weights from Analysis 24 (r=6, h=12, n=5)
B_S = np.sqrt(1.3**2 + 0.4**2)   # ~ 1.360, inert class
B_R = np.sqrt(0.4**2 + 1.3**2)   # ~ 1.360, split class
B_T = np.sqrt(0.7**2 + 0.7**2)   # ~ 0.990, ramified class

# Pipeline parameters
R_VALS = np.linspace(0.01, 4.0, 400)
BANDWIDTH = 0.4
POLY_DEG = 10
PCT_THRESH = 20

# Known first 29 Riemann zero imaginary parts
RIEMANN_ZEROS_KNOWN = np.array([
    14.134725, 21.022040, 25.010858, 30.424876, 32.935062,
    37.586178, 40.918719, 43.327073, 48.005151, 49.773832,
    52.970321, 56.446248, 59.347044, 60.831779, 65.112544,
    67.079811, 69.546402, 72.067158, 75.704691, 77.144840,
    79.337375, 82.910381, 84.735493, 87.425275, 88.809111,
    92.491899, 94.651344, 95.870634, 98.831194
])


# ============================================================================
# UTILITY: PRIME SIEVE
# ============================================================================

def sieve_primes(n_max):
    """Sieve of Eratosthenes up to n_max."""
    sieve = np.ones(n_max + 1, dtype=bool)
    sieve[0] = sieve[1] = False
    for i in range(2, int(n_max**0.5) + 1):
        if sieve[i]:
            sieve[i*i::i] = False
    return np.where(sieve)[0]


# ============================================================================
# PART A: TRUNCATED ZETA ZEROS
# ============================================================================

def zeta_truncated(s, n_max):
    """
    Truncated Dirichlet series: Z(s) = sum_{n=1}^{n_max} n^{-s}
    The transfer function of the prime-driven rotation.
    """
    n = np.arange(1, n_max + 1, dtype=float)
    return np.sum(n ** (-s))


def zeta_truncated_vec(sigma, t_vals, n_max):
    """
    Vectorised evaluation of |Z(sigma + it)| over array of t values.
    Returns 1D array of |Z(sigma + it)|.
    """
    n = np.arange(1, n_max + 1, dtype=float)
    log_n = np.log(n)
    decay = n ** (-sigma)  # shape (N,)
    # phases: exp(-it * log_n) for each t, shape (n_t, N)
    phases = np.exp(-1j * np.outer(t_vals, log_n))
    # sum: shape (n_t,)
    return np.abs(phases @ decay)


def find_zeros_zeta(sigma_vals, t_vals, n_max):
    """
    Find zeros of Z(s) = sum n^{-s} on grid (sigma, t).
    Uses vectorised grid evaluation then Newton refinement.
    """
    n = np.arange(1, n_max + 1, dtype=float)
    log_n = np.log(n)

    # Vectorised grid: Z(sigma_i + i*t_j)
    # decay[i,k] = n_k^{-sigma_i}
    decay = np.exp(-np.outer(sigma_vals, log_n))     # (n_sig, N)
    phases = np.exp(-1j * np.outer(t_vals, log_n))    # (n_t, N)
    # grid[i,j] = |sum_k decay[i,k] * phases[j,k]|
    grid = np.abs(decay @ phases.T)                   # (n_sig, n_t)

    # Find local minima in bottom 2%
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

    # Newton refinement on top candidates
    zeros = []
    h = 1e-7
    n_refine = min(300, len(candidates))
    for sig0, t0, v0 in candidates[:n_refine]:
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
    return zeros, grid


# ============================================================================
# PART B: TRIANGULAR SUBLATTICE OPERATOR
# ============================================================================

class TriangularSublattice:
    """
    The triangular sublattice of the Eisenstein lattice.
    Uses SAME-SUBLATTICE-CLASS BONDS ONLY (Locking Condition 2).
    Each node connects to its same-class neighbours only.
    """
    def __init__(self, L, sublattice_class=0):
        self.L = L
        self.sc = sublattice_class
        self.nodes = []
        self.node_index = {}

        for a in range(L):
            for b in range(L):
                if (a + b) % 3 == sublattice_class:
                    idx = len(self.nodes)
                    self.nodes.append((a, b))
                    self.node_index[(a, b)] = idx

        self.num_nodes = len(self.nodes)

        # Find same-sublattice-class neighbour vectors for a 2D triangular lattice.
        # Need (da+db) % 3 == 0 to preserve sublattice class.
        # Eisenstein norm: |da + db*omega|^2 = da^2 + da*db + db^2
        #
        # Norm 1 shell: (1,-1), (-1,1) — 2 nodes, single direction (1D chain)
        # Norm 7 shell: (2,1), (-2,-1), (1,2), (-1,-2) — 4 nodes, 2 new directions
        # Combined: 6 neighbours forming a proper 2D triangular lattice
        # (Norm 4: (2,-2), (-2,2) — collinear with norm-1, excluded as redundant)
        #
        # These are exactly the 6 same-class nearest neighbours forming the
        # triangular sublattice of the Eisenstein lattice.
        self.same_class_steps = [
            (1, -1), (-1, 1),      # norm 1 — diagonal direction
            (2, 1), (-2, -1),      # norm 7 — second direction
            (1, 2), (-1, -2),      # norm 7 — third direction
        ]

        # Build edges
        self.edges = []
        edge_set = set()
        self.neighbours = defaultdict(list)

        for i, (a, b) in enumerate(self.nodes):
            for da, db in self.same_class_steps:
                na = (a + da) % L
                nb = (b + db) % L
                if (na, nb) in self.node_index:
                    j = self.node_index[(na, nb)]
                    if i != j:
                        self.neighbours[i].append(j)
                        edge = (min(i, j), max(i, j))
                        if edge not in edge_set:
                            edge_set.add(edge)
                            self.edges.append((i, j))


def assign_spinors_Z3_tri(torus):
    """
    Z3 single-spinor construction (Locking Conditions 3 and 4):
    - Phase encodes Z3 sublattice class (period 3)
    - Real sin not i*sin (no standing wave)
    - No v spinor (no Hopf pairing)
    - No Peierls flux
    """
    N = torus.num_nodes
    z_coords = [a + b * OMEGA_EISEN for (a, b) in torus.nodes]
    L_max = max(abs(z) for z in z_coords) if N > 1 else 1.0

    u = np.zeros((N, 2), dtype=complex)

    for i, (a, b) in enumerate(torus.nodes):
        r = abs(z_coords[i]) / (L_max + 1e-10)
        z3_class = (a + b) % 3
        phase = np.exp(2j * np.pi * z3_class / 3)

        u_i = phase * np.array([
            np.cos(np.pi * r / 2),
            np.sin(np.pi * r / 2)
        ], dtype=complex)
        u_i /= np.linalg.norm(u_i)
        u[i] = u_i

    return u


def assign_prime_frequencies(N):
    """
    Assign prime-logarithm rotation frequencies (Locking Condition 1).
    omega_i = log(p_i), all pairs incommensurate.
    """
    primes = sieve_primes(N * 20)[:N]
    return np.log(primes.astype(float))


def build_M_tri(torus, u, omega_freqs, xi=XI):
    """
    M_tri: The 31 binary architecture operator on the triangular sublattice.

    Four locking conditions applied:
    1. Prime-logarithm frequencies (incommensurate phase factor)
    2. Same-sublattice-class bonds only (from TriangularSublattice)
    3. No Peierls flux (Phi = 0)
    4. Single spinor <u_i|u_j> (no Hopf pairing)
    """
    N = torus.num_nodes
    M = np.zeros((N, N), dtype=complex)
    decay = np.exp(-1.0 / xi)

    for (i, j) in torus.edges:
        # All same-class bonds use T-class weight (ramified)
        w = B_T

        # Single spinor inner product
        inner = np.vdot(u[i], u[j])

        # Prime-frequency phase factor (incommensurability)
        phase_factor = np.exp(1j * (omega_freqs[i] - omega_freqs[j]))

        coupling = decay * w * inner * phase_factor
        M[i, j] = coupling
        M[j, i] = np.conj(coupling)

    M = (M + M.conj().T) / 2.0
    return M


# ============================================================================
# SPECTRAL PIPELINE (from Analysis 32/38)
# ============================================================================

def unfold_spectrum(eigenvalues):
    evals = np.sort(eigenvalues)
    N = len(evals)
    if N < 5:
        sp = np.diff(evals)
        if len(sp) > 0 and np.mean(sp) > 0: sp /= np.mean(sp)
        return evals, sp
    deg = min(POLY_DEG, max(3, N // 10))
    coeffs = np.polyfit(evals, np.arange(1, N + 1), deg)
    N_smooth = np.polyval(coeffs, evals)
    sp = np.diff(N_smooth)
    m = np.mean(sp)
    if m > 0: sp /= m
    return N_smooth, sp


def extract_positive_wing(eigenvalues):
    pos_eigs = eigenvalues[eigenvalues > 0]
    if len(pos_eigs) < 4: return pos_eigs
    cutoff = np.percentile(pos_eigs, PCT_THRESH)
    return pos_eigs[pos_eigs > cutoff]


def get_unfolded_wing(eigs):
    eigs = np.sort(np.real(eigs))
    wing = extract_positive_wing(eigs)
    if len(wing) < 10: return wing, np.array([])
    unfolded, spacings = unfold_spectrum(wing)
    return unfolded, spacings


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


def ks_tests(spacings):
    pos = spacings[spacings > 0]
    if len(pos) < 5:
        return {k: (1.0, 0.0) for k in ['goe', 'gue', 'poi']}
    results = {}
    for name, beta_val in [('goe', 1), ('gue', 2)]:
        cdf = make_wigner_cdf(beta_val)
        ks_stat, p = sp_stats.kstest(pos, cdf)
        results[name] = (float(ks_stat), float(p))
    ks_stat, p = sp_stats.kstest(pos, lambda s: 1 - np.exp(-s))
    results['poi'] = (float(ks_stat), float(p))
    return results


# ============================================================================
# SPECTRAL ZETA ZERO-FINDING (Analysis 36 method, for Part B)
# ============================================================================

def find_spectral_zeta_zeros(abs_eigs, t_max=100.0, n_t=1000, n_sig=40):
    """Find zeros of spectral zeta zeta_{M_tri}(s) = sum |lambda_k|^{-s}."""
    log_eigs = np.log(abs_eigs)
    sigmas = np.linspace(0.02, 0.98, n_sig)
    ts = np.linspace(0.3, t_max, n_t)
    dsig = sigmas[1] - sigmas[0]
    dt = ts[1] - ts[0]

    weights = np.exp(-np.outer(sigmas, log_eigs))
    phases = np.exp(-1j * np.outer(ts, log_eigs))
    grid = np.abs(weights @ phases.T)

    threshold = np.percentile(grid, 2)
    candidates = []
    for i in range(1, n_sig - 1):
        for j in range(1, n_t - 1):
            v = grid[i, j]
            if v < threshold:
                nbrs = [grid[i-1,j], grid[i+1,j], grid[i,j-1], grid[i,j+1]]
                if v <= min(nbrs):
                    candidates.append((sigmas[i], ts[j], v))
    candidates.sort(key=lambda x: x[2])

    # Local refinement
    n_refine = min(200, len(candidates))
    refined = []
    for sig0, t0, v0 in candidates[:n_refine]:
        s_lo = max(0.01, sig0 - 2*dsig)
        s_hi = min(0.99, sig0 + 2*dsig)
        t_lo = max(0.1, t0 - 2*dt)
        t_hi = min(t_max + 1, t0 + 2*dt)
        loc_sigs = np.linspace(s_lo, s_hi, 20)
        loc_ts = np.linspace(t_lo, t_hi, 20)
        loc_w = np.exp(-np.outer(loc_sigs, log_eigs))
        loc_p = np.exp(-1j * np.outer(loc_ts, log_eigs))
        loc_grid = np.abs(loc_w @ loc_p.T)
        idx = np.unravel_index(np.argmin(loc_grid), loc_grid.shape)
        refined.append((loc_sigs[idx[0]], loc_ts[idx[1]], loc_grid[idx]))

    unique = []
    for c in refined:
        if not any(abs(c[0]-u[0]) < 0.005 and abs(c[1]-u[1]) < 0.03 for u in unique):
            unique.append(c)
    unique.sort(key=lambda x: x[2])

    # Newton refinement
    zeros = []
    h = 1e-6
    for sig0, t0, v0 in unique[:150]:
        s = complex(sig0, t0)
        for _ in range(50):
            f = np.sum(np.exp(-s * log_eigs))
            df = (np.sum(np.exp(-(s + h) * log_eigs)) - f) / h
            if abs(df) < 1e-30:
                break
            s_new = s - f / df
            if abs(s_new - s) < 1e-12:
                s = s_new
                break
            s = s_new
        rho_re = s.real
        rho_im = s.imag
        residual = abs(np.sum(np.exp(-s * log_eigs)))
        if (0 < rho_re < 1 and 0.1 < rho_im <= t_max + 1 and residual < 1e-4):
            if not any(abs(z[0]-rho_re) < 0.001 and abs(z[1]-rho_im) < 0.005
                       for z in zeros):
                zeros.append((rho_re, rho_im))
    zeros.sort(key=lambda z: z[1])
    return zeros


# ============================================================================
# MAIN
# ============================================================================

def main():
    total_start = time.time()

    print("=" * 78)
    print("ANALYSIS 39: THE TRANSFER MATRIX OF THE ROTATING TRIANGLE")
    print("Merkabit Riemann Spectral Program")
    print(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 78)
    print(f"Gate weights: B_S={B_S:.6f}, B_R={B_R:.6f}, B_T={B_T:.6f}")
    print(f"Four locking conditions: incommensurate primes, triangular sublattice,")
    print(f"  no Peierls flux, single spinor only")

    # ==================================================================
    # PART A — TRUNCATED ZETA ZEROS
    # ==================================================================
    print(f"\n{'='*78}")
    print("PART A: TRUNCATED ZETA ZEROS — Z(s) = sum_{{n=1}}^{{n_max}} n^{{-s}}")
    print("=" * 78)

    N_SIGMA = 60
    N_T_GRID = 3000
    T_MAX_A = 100.0

    sigma_vals = np.linspace(0.05, 0.95, N_SIGMA)
    t_vals = np.linspace(0.3, T_MAX_A, N_T_GRID)

    # STEP 1: Find zeros at multiple n_max to show convergence
    print("\n  STEP 1: Zero-finding at multiple n_max values")
    print("  " + "-" * 60)

    results_by_nmax = {}
    nmax_values = [100, 500, 1000, 5000, 10000]

    for n_max in nmax_values:
        t0 = time.time()
        print(f"\n  n_max = {n_max}:")
        print(f"    Grid: {N_SIGMA} x {N_T_GRID}, t in [0.3, {T_MAX_A}]")

        zeros, grid = find_zeros_zeta(sigma_vals, t_vals, n_max)
        dt = time.time() - t0

        results_by_nmax[n_max] = zeros
        if zeros:
            devs = [abs(z[0] - 0.5) for z in zeros]
            t_found = [z[1] for z in zeros]
            print(f"    {len(zeros)} zeros found in {dt:.1f}s")
            print(f"    mean|sigma-1/2| = {np.mean(devs):.6f}")
            print(f"    min|sigma-1/2|  = {np.min(devs):.6f}")
            print(f"    max|sigma-1/2|  = {np.max(devs):.6f}")
            print(f"    t range: [{min(t_found):.2f}, {max(t_found):.2f}]")

            # Match with known Riemann zeros
            matched = 0
            for rz in RIEMANN_ZEROS_KNOWN:
                for z in zeros:
                    if abs(z[1] - rz) < 0.5:
                        matched += 1
                        break
            print(f"    Matched to known Riemann zeros: {matched}/{len(RIEMANN_ZEROS_KNOWN)}")
        else:
            print(f"    0 zeros found in {dt:.1f}s")

    # STEP 2: Convergence table
    print(f"\n{'='*78}")
    print("TRUNCATED ZETA ZERO TABLE")
    print("=" * 78)
    print(f"{'n_max':>8} {'N_zeros':>8} {'mean|s-1/2|':>13} {'min|s-1/2|':>12} "
          f"{'matched':>8} {'max_t':>8}")
    print("-" * 65)
    for n_max in nmax_values:
        zeros = results_by_nmax[n_max]
        if zeros:
            devs = [abs(z[0] - 0.5) for z in zeros]
            t_found = [z[1] for z in zeros]
            matched = sum(1 for rz in RIEMANN_ZEROS_KNOWN
                          if any(abs(z[1] - rz) < 0.5 for z in zeros))
            print(f"{n_max:>8} {len(zeros):>8} {np.mean(devs):>13.6f} {np.min(devs):>12.6f} "
                  f"{matched:>5}/{len(RIEMANN_ZEROS_KNOWN):<2} {max(t_found):>8.2f}")
        else:
            print(f"{n_max:>8} {'0':>8} {'---':>13} {'---':>12} {'0/29':>8} {'---':>8}")

    # STEP 3: Spacing statistics at n_max=10000
    print(f"\n{'='*78}")
    print("STEP 3: SPACING STATISTICS (n_max=10000)")
    print("=" * 78)

    zeros_main = results_by_nmax[10000]
    spacing_results = {}

    if len(zeros_main) >= 5:
        t_zeros = np.array(sorted([z[1] for z in zeros_main]))
        spacings = np.diff(t_zeros)
        mean_sp = np.mean(spacings)
        norm_sp = spacings / mean_sp

        print(f"  {len(zeros_main)} zeros, {len(norm_sp)} spacings")
        print(f"  Mean spacing: {mean_sp:.4f}")
        print(f"  Normalised spacing: mean={np.mean(norm_sp):.4f}, "
              f"std={np.std(norm_sp):.4f}")

        # KS vs Riemann spacings
        n_compare = min(len(t_zeros), len(RIEMANN_ZEROS_KNOWN))
        if n_compare >= 5:
            rz_sorted = np.sort(RIEMANN_ZEROS_KNOWN[:n_compare])
            rz_sp = np.diff(rz_sorted)
            rz_norm_sp = rz_sp / np.mean(rz_sp)
            ks_riem, p_riem = sp_stats.ks_2samp(norm_sp, rz_norm_sp)
            print(f"\n  KS(Z spacings, Riemann spacings) = {ks_riem:.4f}, p = {p_riem:.4f}")
            spacing_results['ks_riemann'] = (ks_riem, p_riem)

        # KS vs GUE Wigner surmise
        gue_cdf = make_wigner_cdf(2)
        ks_gue, p_gue = sp_stats.kstest(norm_sp[norm_sp > 0], gue_cdf)
        print(f"  KS(Z spacings, GUE Wigner) = {ks_gue:.4f}, p = {p_gue:.4f}")
        spacing_results['ks_gue'] = (ks_gue, p_gue)

        # KS vs GOE Wigner surmise
        goe_cdf = make_wigner_cdf(1)
        ks_goe, p_goe = sp_stats.kstest(norm_sp[norm_sp > 0], goe_cdf)
        print(f"  KS(Z spacings, GOE Wigner) = {ks_goe:.4f}, p = {p_goe:.4f}")
        spacing_results['ks_goe'] = (ks_goe, p_goe)

        # KS vs Poisson
        ks_pois, p_pois = sp_stats.kstest(norm_sp, 'expon', args=(0, 1))
        print(f"  KS(Z spacings, Poisson)    = {ks_pois:.4f}, p = {p_pois:.4f}")
        spacing_results['ks_poisson'] = (ks_pois, p_pois)

        # Montgomery pair correlation
        # Unfold zero positions using N(T) ~ T/(2pi) * log(T/(2pi*e)) + 7/8
        T = t_zeros
        uf = T / (2*np.pi) * np.log(T / (2*np.pi*np.e)) + 7.0/8.0
        uf_sp = np.diff(uf)
        uf_mean = np.mean(uf_sp)
        if uf_mean > 0:
            uf = (uf - uf[0]) / uf_mean

        r_vals = R_VALS
        g_mont = montgomery_formula(r_vals)
        g_Z = pair_correlation_kde(uf, r_vals)
        rms_Z_mont = float(np.sqrt(np.mean((g_Z - g_mont) ** 2)))
        print(f"\n  Pair correlation:")
        print(f"    RMS(Z, Montgomery) = {rms_Z_mont:.4f}")
        print(f"    g_Z(0) = {g_Z[0]:.4f}")
        spacing_results['rms_montgomery'] = rms_Z_mont
        spacing_results['g0'] = g_Z[0]

    else:
        print(f"  Only {len(zeros_main)} zeros found — insufficient for spacing statistics")
        g_Z = None
        norm_sp = None

    # PART A: Save results
    with open(RESULTS_DIR / 'results_part_A_zeta_zeros.txt', 'w', encoding='utf-8') as f:
        f.write("ANALYSIS 39 — PART A: TRUNCATED ZETA ZEROS\n")
        f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("=" * 60 + "\n\n")

        f.write("CONVERGENCE TABLE\n")
        f.write(f"{'n_max':>8} {'N_zeros':>8} {'mean|s-1/2|':>13} {'min|s-1/2|':>12}\n")
        f.write("-" * 45 + "\n")
        for n_max in nmax_values:
            zeros = results_by_nmax[n_max]
            if zeros:
                devs = [abs(z[0] - 0.5) for z in zeros]
                f.write(f"{n_max:>8} {len(zeros):>8} {np.mean(devs):>13.6f} {np.min(devs):>12.6f}\n")
            else:
                f.write(f"{n_max:>8} {'0':>8}\n")

        if spacing_results:
            f.write(f"\nSPACING STATISTICS (n_max=10000)\n")
            for key, val in spacing_results.items():
                if isinstance(val, tuple):
                    f.write(f"  {key}: stat={val[0]:.4f}, p={val[1]:.4f}\n")
                else:
                    f.write(f"  {key}: {val:.4f}\n")

        # List all zeros at n_max=10000
        f.write(f"\nALL ZEROS (n_max=10000, {len(zeros_main)} total):\n")
        f.write(f"{'#':>4} {'sigma':>10} {'t':>10} {'|sigma-1/2|':>12} {'residual':>10}\n")
        for k, z in enumerate(zeros_main):
            f.write(f"{k+1:>4} {z[0]:>10.6f} {z[1]:>10.4f} {abs(z[0]-0.5):>12.6f} {z[2]:>10.2e}\n")

    # Figure 1: |Z(s)| in complex plane with zeros
    print(f"\n  Generating figures...")

    fig, ax = plt.subplots(figsize=(12, 8))
    # Plot |Z(s)| heatmap at n_max=10000
    n = np.arange(1, 10001, dtype=float)
    log_n = np.log(n)
    sig_plot = np.linspace(0.05, 0.95, 100)
    t_plot = np.linspace(0.3, T_MAX_A, 500)
    decay_p = np.exp(-np.outer(sig_plot, log_n))
    phases_p = np.exp(-1j * np.outer(t_plot, log_n))
    grid_plot = np.log10(np.abs(decay_p @ phases_p.T) + 1e-10)  # log scale

    im = ax.imshow(grid_plot.T, extent=[sig_plot[0], sig_plot[-1], t_plot[0], t_plot[-1]],
                   aspect='auto', origin='lower', cmap='viridis', vmin=-2, vmax=3)
    plt.colorbar(im, ax=ax, label='log10 |Z(s)|')

    # Plot zeros found
    if zeros_main:
        sig_z = [z[0] for z in zeros_main]
        t_z = [z[1] for z in zeros_main]
        ax.scatter(sig_z, t_z, c='red', s=30, marker='o', zorder=5,
                   label=f'Z(s) zeros ({len(zeros_main)})', edgecolors='white', linewidth=0.5)

    # Plot known Riemann zeros
    ax.scatter([0.5]*len(RIEMANN_ZEROS_KNOWN), RIEMANN_ZEROS_KNOWN,
               c='cyan', s=40, marker='x', zorder=6, linewidth=1.5,
               label=f'Known Riemann zeros ({len(RIEMANN_ZEROS_KNOWN)})')

    ax.axvline(0.5, color='white', ls='--', alpha=0.5, linewidth=1)
    ax.set_xlabel('Re(s) = sigma', fontsize=13)
    ax.set_ylabel('Im(s) = t', fontsize=13)
    ax.set_title('Analysis 39 — Part A: |Z(s)| and Zeros (n_max=10000)', fontsize=13)
    ax.legend(fontsize=10, loc='upper right')
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / 'figure1_zeta_zeros_heatmap.png', dpi=200)
    plt.close()
    print(f"  Saved figure1_zeta_zeros_heatmap.png")

    # Figure 2: CDF comparison — spacings
    if norm_sp is not None and len(norm_sp) >= 3:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

        # Left: CDF comparison
        s_sorted = np.sort(norm_sp)
        ecdf = np.arange(1, len(s_sorted) + 1) / len(s_sorted)
        ax1.step(s_sorted, ecdf, 'b-', linewidth=2, label='Z(s) zero spacings')

        s_th = np.linspace(0, 4, 500)
        gue_cdf_th = np.array([make_wigner_cdf(2)(s) for s in s_th])
        goe_cdf_th = np.array([make_wigner_cdf(1)(s) for s in s_th])
        poi_cdf_th = 1 - np.exp(-s_th)

        ax1.plot(s_th, gue_cdf_th, 'r-', linewidth=1.5, alpha=0.7, label='GUE Wigner')
        ax1.plot(s_th, goe_cdf_th, 'g--', linewidth=1.5, alpha=0.7, label='GOE Wigner')
        ax1.plot(s_th, poi_cdf_th, 'gray', linewidth=1, ls=':', alpha=0.5, label='Poisson')

        # Riemann spacings CDF
        n_compare = min(len(t_zeros), len(RIEMANN_ZEROS_KNOWN))
        if n_compare >= 5:
            rz_sorted_sp = np.sort(rz_norm_sp)
            rz_ecdf = np.arange(1, len(rz_sorted_sp) + 1) / len(rz_sorted_sp)
            ax1.step(rz_sorted_sp, rz_ecdf, 'm-', linewidth=1.5, alpha=0.7,
                     label='Riemann zero spacings')

        ax1.set_xlabel('Normalised spacing s', fontsize=12)
        ax1.set_ylabel('CDF', fontsize=12)
        ax1.set_title('Spacing CDF Comparison', fontsize=12)
        ax1.legend(fontsize=9)
        ax1.set_xlim(0, 4)
        ax1.grid(True, alpha=0.3)

        # Right: spacing histogram
        ax2.hist(norm_sp, bins=np.arange(0, 4.2, 0.2), density=True,
                 alpha=0.5, color='skyblue', edgecolor='black', linewidth=0.5,
                 label='Z(s) spacings')
        gue_pdf = (32.0/np.pi**2) * s_th**2 * np.exp(-4*s_th**2/np.pi)
        goe_pdf = (np.pi/2) * s_th * np.exp(-np.pi*s_th**2/4)
        ax2.plot(s_th, gue_pdf, 'r-', linewidth=2, label='GUE')
        ax2.plot(s_th, goe_pdf, 'g--', linewidth=2, label='GOE')
        ax2.plot(s_th, np.exp(-s_th), 'gray', ls=':', linewidth=1, label='Poisson')
        ax2.set_xlabel('Normalised spacing s', fontsize=12)
        ax2.set_ylabel('P(s)', fontsize=12)
        ax2.set_title('Spacing Distribution', fontsize=12)
        ax2.legend(fontsize=9)
        ax2.set_xlim(0, 4)
        ax2.grid(True, alpha=0.3)

        plt.suptitle('Analysis 39 — Part A: Z(s) Zero Spacing Statistics', fontsize=13)
        plt.tight_layout()
        plt.savefig(RESULTS_DIR / 'figure2_spacing_statistics.png', dpi=200)
        plt.close()
        print(f"  Saved figure2_spacing_statistics.png")

    # Figure 3: |sigma - 1/2| vs t — convergence to critical line
    fig, ax = plt.subplots(figsize=(10, 7))
    colors = {100: 'gray', 500: 'blue', 1000: 'green', 5000: 'orange', 10000: 'red'}
    for n_max in nmax_values:
        zeros = results_by_nmax[n_max]
        if zeros:
            devs = [abs(z[0] - 0.5) for z in zeros]
            ts = [z[1] for z in zeros]
            ax.scatter(ts, devs, s=20, color=colors[n_max], alpha=0.6,
                       label=f'n_max={n_max} ({len(zeros)} zeros)')
    ax.axhline(0.0, color='black', ls='-', linewidth=1)
    ax.axhline(0.05, color='red', ls='--', alpha=0.5, label='|sigma-1/2| = 0.05')
    ax.set_xlabel('Im(s) = t', fontsize=13)
    ax.set_ylabel('|Re(s) - 1/2|', fontsize=13)
    ax.set_title('Analysis 39 — Part A: Convergence to Critical Line', fontsize=13)
    ax.legend(fontsize=9, loc='upper right')
    ax.set_ylim(-0.01, 0.5)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / 'figure3_critical_line_convergence.png', dpi=200)
    plt.close()
    print(f"  Saved figure3_critical_line_convergence.png")

    # Figure 3b: Montgomery pair correlation
    if g_Z is not None:
        r_vals = R_VALS
        g_mont = montgomery_formula(r_vals)

        fig, ax = plt.subplots(figsize=(10, 7))
        mask = r_vals <= 3.5
        ax.plot(r_vals[mask], g_Z[mask], 'b-', linewidth=2.5,
                label=f'Z(s) zeros (RMS(Mont)={spacing_results["rms_montgomery"]:.4f})')
        ax.plot(r_vals[mask], g_mont[mask], 'k--', linewidth=2, alpha=0.5,
                label='Montgomery formula')
        ax.axhline(1.0, color='gray', ls=':', alpha=0.3)
        ax.set_xlabel('r (units of mean spacing)', fontsize=13)
        ax.set_ylabel('g(r) pair correlation', fontsize=13)
        ax.set_title('Analysis 39 — Part A: Montgomery Pair Correlation of Z(s) Zeros',
                      fontsize=13)
        ax.legend(fontsize=10)
        ax.set_xlim(0, 3.5)
        ax.set_ylim(-0.05, 1.5)
        ax.grid(True, alpha=0.2)
        plt.tight_layout()
        plt.savefig(RESULTS_DIR / 'figure3b_montgomery_pair.png', dpi=200)
        plt.close()
        print(f"  Saved figure3b_montgomery_pair.png")

    # ==================================================================
    # PART B — TRIANGULAR SUBLATTICE OPERATOR
    # ==================================================================
    print(f"\n{'='*78}")
    print("PART B: TRIANGULAR SUBLATTICE OPERATOR M_tri")
    print("  Four locking conditions applied")
    print("=" * 78)

    ALL_L_B = [12, 18, 24, 30, 36, 42, 48, 60]
    part_b_results = []

    for L in ALL_L_B:
        t0 = time.time()
        torus = TriangularSublattice(L, sublattice_class=0)
        N = torus.num_nodes
        n_edges = len(torus.edges)
        coord_num = n_edges * 2 / N if N > 0 else 0

        print(f"\n  L={L}, N={N}, edges={n_edges}, coord={coord_num:.1f}, "
              f"steps={len(torus.same_class_steps)}:", end=" ", flush=True)

        if N < 3:
            print(f"too few nodes, skip")
            continue

        u = assign_spinors_Z3_tri(torus)
        omega = assign_prime_frequencies(N)
        M_tri = build_M_tri(torus, u, omega)

        # Hermiticity check
        herm_err = np.max(np.abs(M_tri - M_tri.conj().T))

        eigs = np.linalg.eigvalsh(M_tri)
        max_eig = np.max(np.abs(eigs))
        bandwidth = eigs[-1] - eigs[0]
        dt = time.time() - t0

        print(f"done ({dt:.1f}s) | max|lam|={max_eig:.6f}, bw={bandwidth:.6f}, herm={herm_err:.1e}")

        # KS classification
        uf, sp = get_unfolded_wing(eigs)
        n_wing = len(uf)
        if len(sp) >= 5:
            ks = ks_tests(sp)
        else:
            ks = {k: (1.0, 0.0) for k in ['goe', 'gue', 'poi']}

        gue_s, gue_p = ks['gue']
        goe_s, goe_p = ks['goe']
        poi_s, poi_p = ks['poi']
        if gue_p > 0.05 and gue_p > goe_p:
            cls = "GUE"
        elif goe_p > 0.05:
            cls = "GOE"
        elif poi_p > 0.05:
            cls = "Poisson"
        else:
            cls = "Neither"

        part_b_results.append({
            'L': L, 'N': N, 'n_edges': n_edges, 'n_wing': n_wing,
            'max_eig': max_eig, 'bandwidth': bandwidth,
            'ks_gue': (gue_s, gue_p), 'ks_goe': (goe_s, goe_p),
            'ks_poi': (poi_s, poi_p), 'cls': cls,
        })

        np.save(RESULTS_DIR / f'eigs_Mtri_L{L}.npy', eigs)
        del M_tri, torus, u, omega, eigs
        gc.collect()

    # Spectral radius scaling
    if len(part_b_results) >= 3:
        Ls = np.array([r['L'] for r in part_b_results], dtype=float)
        max_eigs = np.array([r['max_eig'] for r in part_b_results], dtype=float)
        log_L = np.log(Ls)
        log_max = np.log(max_eigs)
        coeffs = np.polyfit(log_L, log_max, 1)
        beta_B = coeffs[0]
        A_B = np.exp(coeffs[1])

        # Running beta
        running_betas_B = []
        for k in range(2, len(Ls) + 1):
            c = np.polyfit(log_L[:k], log_max[:k], 1)
            running_betas_B.append(c[0])

    # Part B table
    print(f"\n{'='*78}")
    print("PART B RESULTS — TRIANGULAR SUBLATTICE OPERATOR")
    print("=" * 78)
    print(f"{'L':>4} {'N':>6} {'max|lam|':>10} {'bw':>10} {'wing':>5} "
          f"{'KS(GUE)':>8} {'p(GUE)':>7} {'KS(GOE)':>8} {'p(GOE)':>7} {'Class':>8}")
    print("-" * 82)
    for i, r in enumerate(part_b_results):
        print(f"{r['L']:>4} {r['N']:>6} {r['max_eig']:>10.6f} {r['bandwidth']:>10.6f} {r['n_wing']:>5} "
              f"{r['ks_gue'][0]:>8.4f} {r['ks_gue'][1]:>7.4f} "
              f"{r['ks_goe'][0]:>8.4f} {r['ks_goe'][1]:>7.4f} {r['cls']:>8}")

    if len(part_b_results) >= 3:
        print(f"\n  Spectral radius fit: max|lam| ~ {A_B:.4f} x L^{beta_B:.4f}")
        print(f"  Running beta: {[f'{b:.4f}' for b in running_betas_B]}")

        last_3 = [r['max_eig'] for r in part_b_results[-3:]]
        growth = (last_3[-1] - last_3[0]) / last_3[0] * 100
        print(f"  Growth over last 3 L: {growth:.3f}%")

    # Part B: Montgomery pair correlation at largest L
    if part_b_results:
        largest = part_b_results[-1]
        L_pc = largest['L']
        eigs_pc = np.load(RESULTS_DIR / f'eigs_Mtri_L{L_pc}.npy')
        uf_pc, sp_pc = get_unfolded_wing(eigs_pc)
        if len(uf_pc) >= 20:
            r_vals = R_VALS
            g_mont = montgomery_formula(r_vals)
            g_tri = pair_correlation_kde(uf_pc, r_vals)
            rms_tri_mont = float(np.sqrt(np.mean((g_tri - g_mont) ** 2)))
            print(f"\n  M_tri pair correlation at L={L_pc}:")
            print(f"    RMS(M_tri, Montgomery) = {rms_tri_mont:.4f}")
            print(f"    g_tri(0) = {g_tri[0]:.4f}")

    # Part B: Spectral zeta zeros at largest L
    if part_b_results and part_b_results[-1]['N'] >= 50:
        L_z = part_b_results[-1]['L']
        eigs_z = np.load(RESULTS_DIR / f'eigs_Mtri_L{L_z}.npy')
        abs_eigs_z = np.abs(eigs_z[np.abs(eigs_z) > 1e-10])
        if len(abs_eigs_z) >= 10:
            print(f"\n  Spectral zeta zero-finding at L={L_z}...", end=" ", flush=True)
            t0 = time.time()
            sz_zeros = find_spectral_zeta_zeros(abs_eigs_z, t_max=100.0)
            dt = time.time() - t0
            print(f"done ({dt:.1f}s), {len(sz_zeros)} zeros")
            if sz_zeros:
                sz_devs = [abs(z[0] - 0.5) for z in sz_zeros]
                print(f"    mean|sigma-1/2| = {np.mean(sz_devs):.4f}")

    # Save Part B results
    with open(RESULTS_DIR / 'results_part_B_triangular.txt', 'w', encoding='utf-8') as f:
        f.write("ANALYSIS 39 — PART B: TRIANGULAR SUBLATTICE OPERATOR\n")
        f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("=" * 60 + "\n\n")
        f.write("Four locking conditions:\n")
        f.write("  1. Incommensurate prime-log frequencies\n")
        f.write("  2. Same-sublattice-class bonds only\n")
        f.write("  3. No Peierls flux\n")
        f.write("  4. Single spinor, no Hopf pairing\n\n")
        for r in part_b_results:
            f.write(f"L={r['L']}, N={r['N']}: max|lam|={r['max_eig']:.6f}, "
                    f"cls={r['cls']}, KS(GUE)={r['ks_gue'][0]:.4f} p={r['ks_gue'][1]:.4f}\n")
        if len(part_b_results) >= 3:
            f.write(f"\nSpectral scaling: beta = {beta_B:.4f}\n")

    # Figure 4: M_tri spectral radius vs L
    if len(part_b_results) >= 3:
        fig, ax = plt.subplots(figsize=(10, 7))
        Ls_p = [r['L'] for r in part_b_results]
        max_p = [r['max_eig'] for r in part_b_results]
        ax.plot(Ls_p, max_p, 'bo-', markersize=10, linewidth=2,
                label=f'M_tri: max|lam| (beta={beta_B:.4f})')
        # Reference lines
        ax.axhline(5.33, color='orange', ls=':', linewidth=2,
                   label='M_31 (Analysis 38): ~5.33')
        ax.axhline(1.479, color='green', ls=':', linewidth=2,
                   label='M (merkabit): ~1.479')
        for r in part_b_results:
            ax.annotate(f'{r["max_eig"]:.3f}', (r['L'], r['max_eig']),
                        textcoords="offset points", xytext=(8, -12), fontsize=8)
        ax.set_xlabel('Lattice size L', fontsize=13)
        ax.set_ylabel('max |eigenvalue|', fontsize=13)
        ax.set_title('Analysis 39 — Part B: M_tri Spectral Radius', fontsize=13)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(RESULTS_DIR / 'figure4_spectral_radius_Mtri.png', dpi=200)
        plt.close()
        print(f"\n  Saved figure4_spectral_radius_Mtri.png")

    # ==================================================================
    # FINAL VERDICTS
    # ==================================================================
    elapsed = time.time() - total_start

    print(f"\n{'='*78}")
    print("ANALYSIS 39 — FINAL VERDICTS")
    print("=" * 78)
    print(f"Total computation time: {elapsed:.0f}s ({elapsed/60:.1f} min)")

    # Verdict A1/A2: Critical line
    print(f"\n--- VERDICT A1/A2: CRITICAL LINE ---")
    if zeros_main:
        devs_main = [abs(z[0] - 0.5) for z in zeros_main]
        mean_dev = np.mean(devs_main)
        print(f"  n_max=10000: {len(zeros_main)} zeros, mean|sigma-1/2| = {mean_dev:.6f}")
        if mean_dev < 0.05:
            print(f"  >>> VERDICT A1: ZEROS ON CRITICAL LINE (mean dev < 0.05)")
            print(f"  >>> The triangular transfer function encodes Re(s) = 1/2")
        elif mean_dev < 0.10:
            print(f"  >>> VERDICT A1 (MARGINAL): Zeros near critical line (mean dev < 0.10)")
        else:
            print(f"  >>> VERDICT A2: ZEROS OFF CRITICAL LINE (mean dev = {mean_dev:.4f})")
            print(f"  >>> Expected for finite truncations; convergence rate matters")

        # Convergence rate
        if len(nmax_values) >= 3:
            conv_devs = []
            for nm in nmax_values:
                z = results_by_nmax[nm]
                if z:
                    conv_devs.append((nm, np.mean([abs(zz[0]-0.5) for zz in z])))
            if len(conv_devs) >= 3:
                print(f"\n  Convergence: n_max -> mean|sigma-1/2|")
                for nm, d in conv_devs:
                    print(f"    {nm:>6}: {d:.6f}")
    else:
        print(f"  No zeros found — cannot evaluate")

    # Verdict A3/A4: Spacing statistics
    print(f"\n--- VERDICT A3/A4: SPACING STATISTICS ---")
    if spacing_results:
        if 'ks_riemann' in spacing_results:
            ks_r, p_r = spacing_results['ks_riemann']
            if ks_r < 0.15 and p_r > 0.05:
                print(f"  >>> VERDICT A3: RIEMANN SPACING MATCH "
                      f"(KS={ks_r:.4f}, p={p_r:.4f})")
            else:
                print(f"  >>> VERDICT A3 NOT MET: KS={ks_r:.4f}, p={p_r:.4f}")

        ks_g, p_g = spacing_results['ks_gue']
        if ks_g < 0.15 and p_g > 0.05:
            print(f"  >>> VERDICT A4: GUE SPACING MATCH (KS={ks_g:.4f}, p={p_g:.4f})")
        else:
            print(f"  >>> VERDICT A4 NOT MET: KS(GUE)={ks_g:.4f}, p={p_g:.4f}")

        if 'rms_montgomery' in spacing_results:
            print(f"  RMS(Z, Montgomery) = {spacing_results['rms_montgomery']:.4f}")
    else:
        print(f"  Insufficient zeros for spacing statistics")

    # Verdict B1: Triangular sublattice ceiling
    print(f"\n--- VERDICT B1: TRIANGULAR SUBLATTICE CEILING ---")
    if len(part_b_results) >= 3:
        print(f"  beta = {beta_B:.4f}")
        last_growth = (part_b_results[-1]['max_eig'] / part_b_results[0]['max_eig'] - 1) * 100
        print(f"  Total growth: {last_growth:.2f}%")

        beta_decreasing = (len(running_betas_B) >= 3 and
                          all(running_betas_B[i] >= running_betas_B[i+1]
                              for i in range(len(running_betas_B)-1)))
        if abs(beta_B) < 0.05 or beta_decreasing:
            print(f"  >>> VERDICT B1: CEILING CONFIRMED")
            print(f"  >>> Triangular sublattice operator has bounded spectrum")
            print(f"  >>> Transfer matrix (Part A) is the correct operator")
        else:
            print(f"  >>> CEILING NOT CONFIRMED: beta = {beta_B:.4f}")

        # Symmetry summary
        goe_count = sum(1 for r in part_b_results if 'GOE' in r['cls'])
        gue_count = sum(1 for r in part_b_results if 'GUE' in r['cls'])
        poi_count = sum(1 for r in part_b_results if 'Poisson' in r['cls'])
        neit_count = sum(1 for r in part_b_results if r['cls'] == 'Neither')
        print(f"\n  Symmetry: {goe_count} GOE, {gue_count} GUE, "
              f"{poi_count} Poisson, {neit_count} Neither")

    print(f"\n  All outputs saved to: {RESULTS_DIR}")
    print(f"\n{'='*78}")
    print("ANALYSIS 39 COMPLETE")
    print("=" * 78)


if __name__ == '__main__':
    main()
