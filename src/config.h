// Configuration for the one-dimensional advection-diffusion reversal solver.
//
// A single run is a schedule of ordered phases.  Each phase carries a constant
// velocity u (u > 0 : left -> right, u < 0 : right -> left, u == 0 : still)
// and the dye concentration imposed at the inflow end.  The inflow/outflow
// ends are derived from the sign of u, so a velocity flip automatically swaps
// which end receives the inlet concentration.
#pragma once

#include <string>
#include <vector>

namespace advec {

struct Phase {
    std::string name;                 // optional label (e.g. "forward")
    double t0 = 0.0;                  // phase start time [s]
    double t1 = 0.0;                  // phase end time [s]
    double u = 0.0;                   // constant velocity [m/s], + is left->right
    double c_in = 0.0;                // inlet dye concentration at the inflow end
    // Diffusion boundary condition while u == 0 (advection is absent then):
    //   "noflux"   : zero diffusive flux at both ends (sealed channel)
    //   "left"     : hold c_in as Dirichlet at the left end
    //   "right"    : hold c_in as Dirichlet at the right end
    //   "both"     : hold c_in at both ends
    // For u != 0 the inflow end is always a Dirichlet reservoir with c_in and
    // the outflow end is a zero-gradient (Neumann) boundary for diffusion.
    std::string zero_bc = "noflux";
};

struct Config {
    std::string config_path;          // path the config was loaded from (may be empty)

    // Grid / physics
    double L = 1.0;                   // domain length [m]
    int N = 400;                      // number of finite-volume cells (grid points)
    double D = 2.0e-4;                // molecular diffusivity [m^2/s]
    double c_initial = 0.0;           // uniform initial concentration

    // Time stepping
    double dt = 0.02;                 // fixed sub-step target; <= 0 => auto
    double cfl = 0.25;                // auto dt: Courant target for advection
    double dt_max = 0.05;            // upper bound for auto / fixed subdivision
    std::string scheme = "cn";        // "cn" (Crank-Nicolson) or "be" (backward Euler)
    // Advection spatial discretization:
    //   "auto"    : second-order central when the cell Peclet number
    //               |u|*dx/D <= pe_limit, else first-order upwind (stable)
    //   "central" : always second-order central (tridiagonal; may oscillate
    //               on very coarse / high-Peclet grids)
    //   "upwind"  : always first-order upwind (monotone, extra numerical diffusion)
    std::string advection = "auto";
    double pe_limit = 2.0;

    // Schedule
    std::vector<Phase> phases;

    // Probe locations (x in [0, L]); curves are written at sample times
    std::vector<double> probes;

    // Output sampling
    std::vector<double> sample_times; // explicit sample times (may include flips)
    double sample_dt = 5.0;           // used when sample_times is empty; 0 => only endpoints
    bool sample_endpoints = true;     // always sample t=0 and t=T

    // Output files (relative paths resolved against the process CWD)
    std::string out_dir = "run_output";
    std::string probes_file = "probes.csv";
    std::string mass_file = "mass.csv";
    std::string summary_file = "summary.json";
    bool write_profile = false;       // also dump full profiles at profile_dt
    double profile_dt = 5.0;
    std::string profile_file = "profile.csv";

    int csv_precision = 10;           // digits after the decimal point in CSVs
    int verbose = 1;                  // 0 = quiet, 1 = normal, 2 = debug

    // Convenience: total simulated time = last phase end (or t_end if set)
    double t_end() const;

    // Load a key=value (.conf/.txt) or JSON (.json / '{' first) config file.
    // Throws std::runtime_error with a descriptive message on malformed input.
    static Config load(const std::string& path);

    // Built-in canonical three-phase scenario: forward -> still -> reverse.
    static Config canonical();

    // Parse a key=value text blob (used by tests and by load()).
    static Config parseKeyValue(const std::string& text);

    // Parse a JSON text blob.
    static Config parseJson(const std::string& text);
};

// Split a comma-separated list of doubles; throws on bad tokens.
std::vector<double> parseDoubleList(const std::string& s);

}  // namespace advec
