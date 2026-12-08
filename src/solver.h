// Finite-volume 1D advection-diffusion solver with a three-phase reversal
// schedule.  Cell-centered grid, conservative flux form, Crank-Nicolson or
// backward-Euler time integration with a tridiagonal Thomas solve.
//
// Sign convention
// ---------------
// x in [0, L], flux J in +x direction:  J = u*c_upwind - D*d c/dx.
// Cell balance:  d c_i/dt = (J_{i-1/2} - J_{i+1/2}) / dx.
// Total mass M = dx * sum_i c_i, and  dM/dt = J_L - J_R  (net inward flux).
//
// Inlet switching
// ----------------
// For u > 0 the left face (x=0) is the inlet: its advective flux uses the
// phase inlet concentration c_in and diffusion gets a Dirichlet reservoir
// value c_in; the right face is an outflow (upwind cell value, zero-gradient
// diffusion).  For u < 0 the roles are mirrored: the RIGHT face receives the
// new c_in, the left face is the outflow.  For u == 0 advection vanishes and
// the phase zero_bc setting decides the diffusion boundary conditions.
#pragma once

#include "config.h"

#include <cstdint>
#include <string>
#include <vector>

namespace advec {

// Semi-discrete operator for one constant-velocity phase:
//   dc/dt = M*c + b
// with tridiagonal M rows (lo[i]*c[i-1] + md[i]*c[i] + mu[i]*c[i+1]) and
// constant forcing b[i] from Dirichlet reservoir concentrations.
struct PhaseOp {
    double dx = 0.0;
    double alpha = 0.0;   // D/dx  (interior diffusive conductance)
    double beta = 0.0;    // 2D/dx (boundary face conductance, half-cell distance)
    std::string adv_mode = "upwind";  // "upwind" or "central" (spatial advection)

    std::vector<double> lo;   // coefficient of c[i-1] (lo[0] unused)
    std::vector<double> md;   // coefficient of c[i]
    std::vector<double> mu;   // coefficient of c[i+1] (mu[N-1] unused)
    std::vector<double> b;    // constant forcing

    // Boundary flux coefficients: J_L = jL_c0 * c[0] + jL_k
    //                           J_R = jR_cN * c[N-1] + jR_k
    double jL_c0 = 0.0, jL_k = 0.0;
    double jR_cN = 0.0, jR_k = 0.0;

    bool left_dirichlet = false;
    bool right_dirichlet = false;
    double c_left_bc = 0.0;
    double c_right_bc = 0.0;

    // J_L(c) and J_R(c) in +x direction.
    double fluxLeft(const std::vector<double>& c) const {
        return jL_c0 * c.front() + jL_k;
    }
    double fluxRight(const std::vector<double>& c) const {
        return jR_cN * c.back() + jR_k;
    }
    // Net inward boundary flux = J_L - J_R  (= dM/dt for the semi-discrete PDE).
    double netInwardFlux(const std::vector<double>& c) const {
        return fluxLeft(c) - fluxRight(c);
    }

    // Row-wise evaluation of M*c (without b).
    std::vector<double> applyM(const std::vector<double>& c) const;
};

// Build the semi-discrete operator for one phase on an N-cell grid.
// advPref: "auto" (Peclet-based choice), "upwind" or "central".
PhaseOp buildPhaseOp(const Phase& phase, double L, int N, double D,
                     const std::string& advPref = "auto", double peLimit = 2.0);

// Linear interpolation of the cell-centered field at an arbitrary x.
// Positions outside the cell-center span use consistent linear extrapolation
// through the two nearest cells (exact for linear profiles, incl. Dirichlet
// boundary values of linear fields).
double sampleProbe(const std::vector<double>& c, double L, int N, double x);

struct RunResult {
    bool ok = false;
    double t_final = 0.0;
    long long steps = 0;
    long long events = 0;
    double mass_initial = 0.0;
    double mass_final = 0.0;
    double mass_change = 0.0;      // M(T) - M(0)
    double flux_cumulative = 0.0;   // integral of (J_L - J_R) dt
    double balance_abs_err = 0.0;  // |mass_change - flux_cumulative|
    double balance_rel_err = 0.0;   // abs err / max(|flux|, |dM|, scale)
    double peak_rss_kb = 0.0;       // getrusage RUSAGE_SELF ru_maxrss (Linux KiB)
    double wall_seconds = 0.0;
    std::string probes_path;
    std::string mass_path;
    std::string summary_path;
    std::string error;
};

// Execute the full multi-phase schedule in one process run, stream probe and
// mass-balance CSV files and write summary.json.
RunResult runSolver(const Config& cfg);

// Peak resident set size of this process in KiB (0 if unavailable).
double peakRssKb();

}  // namespace advec
