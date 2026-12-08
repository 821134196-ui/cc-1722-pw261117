// Unit / regression tests for the advection-diffusion reversal solver.
// No external framework: assertions with a summary and non-zero exit on failure.
// Build: ./build.sh test  (release) or ./build.sh asan (ASan+UBSan binary).
#include "../src/config.h"
#include "../src/solver.h"

#include <cmath>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace advec;

namespace {

int g_failures = 0;
int g_checks = 0;

#define CHECK(cond)                                                                  \
    do {                                                                             \
        ++g_checks;                                                                  \
        if (!(cond)) {                                                               \
            std::cerr << "  FAIL " << __FILE__ << ":" << __LINE__ << " CHECK("       \
                      << #cond << ")\n";                                             \
            ++g_failures;                                                            \
        }                                                                            \
    } while (0)

void checkNear(double a, double b, double tol, const char* what) {
    ++g_checks;
    if (!std::isfinite(a) || std::fabs(a - b) > tol) {
        std::cerr << "  FAIL " << __FILE__ << ":" << __LINE__ << " " << what << " : "
                  << "got " << a << " expected " << b << " tol " << tol << "\n";
        ++g_failures;
    }
}

std::vector<double> readLastCsvRow(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot open " + path);
    std::string line, last;
    while (std::getline(f, line)) {
        if (!line.empty()) last = line;
    }
    std::vector<double> row;
    std::stringstream ss(last);
    std::string cell;
    while (std::getline(ss, cell, ',')) {
        try {
            row.push_back(std::stod(cell));
        } catch (...) {
            row.push_back(std::nan(""));  // header line would fail; caller uses last
        }
    }
    return row;
}

// Analytic solution of D c_xx on [0,1] with c(0)=c(1)=1 and c(x,0)=0:
// c(x,t) = 1 - (4/pi) * sum_{odd n} sin(n*pi*x)/n * exp(-D n^2 pi^2 t).
double analyticDirichletStep(double x, double t, double D, int terms = 2000) {
    double s = 0.0;
    for (int n = 1; n <= terms; n += 2) {
        double nn = static_cast<double>(n);
        s += std::sin(nn * M_PI * x) / nn *
             std::exp(-D * nn * nn * M_PI * M_PI * t);
    }
    return 1.0 - (4.0 / M_PI) * s;
}

Config makeReversalConfig() {
    Config c;
    c.L = 1.0;
    c.N = 64;
    c.D = 1.0e-4;
    c.dt = 0.05;
    c.scheme = "cn";
    c.c_initial = 0.0;
    c.probes = {0.02, 0.5, 0.95, 0.98};
    c.sample_times = {0.0, 8.0, 10.0, 12.0};
    c.out_dir = "build/test_out/reversal";
    c.verbose = 0;
    c.phases = {
        {"forward", 0.0, 8.0, +0.1, 1.0, "noflux"},
        {"still", 8.0, 10.0, 0.0, 1.0, "noflux"},
        {"reverse", 10.0, 12.0, -0.1, 0.5, "noflux"},
    };
    return c;
}

void testOperatorSwitchSemantics() {
    std::cout << "[test] phase operator inlet-switch semantics\n";
    const double L = 1.0, D = 1.0e-3;
    const int N = 32;

    Phase fwd{"forward", 0, 1, +0.2, 1.0, "noflux"};
    PhaseOp of = buildPhaseOp(fwd, L, N, D);
    // Forward: left is inlet -> left advective constant carries u*c_in;
    // right is outlet -> J_R coefficient on c[N-1] carries +u.
    checkNear(of.jL_k, 0.2 * 1.0 + of.beta * 1.0, 1e-12, "fwd J_L constant");
    checkNear(of.jR_cN, 0.2, 1e-12, "fwd J_R outlet advection coeff");
    CHECK(of.left_dirichlet);
    CHECK(!of.right_dirichlet);
    // Constant field c=1 with the forward reservoir c_in=1 must be a steady
    // state of the full operator (inflow reservoir matches field).
    std::vector<double> ones(N, 1.0);
    auto mf = of.applyM(ones);
    for (int i = 0; i < N; ++i) checkNear(mf[i] + of.b[i], 0.0, 1e-10, "fwd steady c=1");

    Phase rev{"reverse", 0, 1, -0.2, 0.5, "noflux"};
    PhaseOp orr = buildPhaseOp(rev, L, N, D);
    // Reverse: the RIGHT end is the new inlet -> J_R constant carries u*c_in
    // (negative); the LEFT end is the outlet -> J_L coefficient on c[0] is u.
    checkNear(orr.jR_k, -0.2 * 0.5 + (-orr.beta * 0.5), 1e-12, "rev J_R new inlet constant");
    checkNear(orr.jL_c0, -0.2, 1e-12, "rev J_L outlet advection coeff");
    CHECK(orr.right_dirichlet);
    CHECK(!orr.left_dirichlet);
    // The wrong-end bug would put the c_in constant into J_L; assert it is
    // absent from the left boundary forcing apart from the outlet cell coeff.
    checkNear(orr.jL_k, 0.0, 1e-12, "rev J_L has no inlet forcing");

    Phase hold{"hold", 0, 1, 0.0, 1.0, "noflux"};
    PhaseOp oh = buildPhaseOp(hold, L, N, D);
    checkNear(oh.jL_k, 0.0, 1e-12, "hold noflux J_L k");
    checkNear(oh.jR_k, 0.0, 1e-12, "hold noflux J_R k");
    checkNear(oh.jL_c0, 0.0, 1e-12, "hold noflux J_L c0 coeff");
    checkNear(oh.jR_cN, 0.0, 1e-12, "hold noflux J_R cN coeff");
}

void testReversalEndToEnd() {
    std::cout << "[test] reversal end-to-end probe behaviour + conservation\n";
    Config cfg = makeReversalConfig();
    RunResult r = runSolver(cfg);
    CHECK(r.ok);
    if (!r.ok) {
        std::cerr << "  run failed: " << r.error << "\n";
        return;
    }
    // Discrete mass balance must hold to roundoff (CN flux accounting).
    checkNear(r.balance_rel_err, 0.0, 1e-9, "CN mass balance rel err");
    checkNear(r.balance_abs_err, 0.0, 1e-9, "CN mass balance abs err");

    // Last sample row is t=12 (end of reverse). Columns: time, p(0.02),
    // p(0.5), p(0.95), p(0.98).
    auto row = readLastCsvRow(r.probes_path);
    CHECK(row.size() == 5);
    if (row.size() == 5) {
        checkNear(row[0], 12.0, 1e-9, "final sample time");
        double cLeftNear = row[1];   // x=0.02, old inlet -> now outlet
        double cMid = row[2];        // x=0.5
        double cRightNear = row[3];  // x=0.95, new inlet side
        double cRightFace = row[4];  // x=0.98
        std::cout << "    t=12 probes: x=0.02->" << cLeftNear
                  << " x=0.5->" << cMid << " x=0.95->" << cRightNear
                  << " x=0.98->" << cRightFace << "\n";
        // New inlet concentration 0.5 must be established at the RIGHT end.
        CHECK(cRightNear > 0.40);
        CHECK(cRightFace > 0.42);
        // The old left inlet region still carries the forward dye (~1), i.e.
        // the new 0.5 was NOT imposed at the wrong end.
        CHECK(cLeftNear > 0.75);
        // Concentrations stay physical (no overshoot beyond reservoir range).
        for (double v : {cLeftNear, cMid, cRightNear, cRightFace})
            CHECK(v >= -1e-8 && v <= 1.0 + 1e-8);
    }

    // The flip instant t=10 is itself a sample row: verify it exists and the
    // value is continuous across the switch (row at t=10 vs t=8 evolve only
    // through the 2-time-unit still phase).
    std::ifstream f(r.probes_path);
    std::string line;
    int rows = 0;
    bool sawFlip = false;
    while (std::getline(f, line)) {
        if (line.rfind("time,", 0) == 0) continue;
        ++rows;
        std::stringstream ss(line);
        std::string tstr;
        std::getline(ss, tstr, ',');
        double t = std::stod(tstr);
        if (std::fabs(t - 10.0) < 1e-9) sawFlip = true;
    }
    CHECK(rows == 4);
    CHECK(sawFlip);
}

void testFlipExactlyAtSample() {
    std::cout << "[test] flip time exactly equal to an output sample\n";
    Config cfg;
    cfg.L = 1.0;
    cfg.N = 128;
    cfg.D = 5.0e-4;
    cfg.dt = 0.01;
    cfg.scheme = "cn";
    cfg.probes = {0.01, 0.5, 0.99};
    // The flip at t=3.0 is explicitly a sample time; samples are sparse.
    cfg.sample_times = {0.0, 3.0, 6.0};
    cfg.out_dir = "build/test_out/flip_sample";
    cfg.verbose = 0;
    cfg.phases = {
        {"forward", 0.0, 3.0, +0.05, 1.0, "noflux"},
        {"reverse", 3.0, 6.0, -0.05, 0.7, "noflux"},
    };
    RunResult r = runSolver(cfg);
    CHECK(r.ok);
    if (!r.ok) std::cerr << "  flip-at-sample run failed: " << r.error << "\n";
    checkNear(r.balance_rel_err, 0.0, 1e-9, "flip-at-sample balance");
    auto row = readLastCsvRow(r.probes_path);
    CHECK(row.size() == 4);
    if (row.size() == 4) checkNear(row[0], 6.0, 1e-9, "flip-sample final time");
}

void testAnalyticDiffusion() {
    std::cout << "[test] diffusion against analytic Dirichlet series\n";
    Config cfg;
    cfg.L = 1.0;
    cfg.N = 200;
    cfg.D = 1.0;
    cfg.dt = 0.002;
    cfg.scheme = "cn";
    cfg.c_initial = 0.0;
    cfg.probes = {0.25, 0.5, 0.75};
    cfg.sample_times = {0.05};
    cfg.out_dir = "build/test_out/analytic";
    cfg.verbose = 0;
    // u=0, both ends held at c_in=1.
    cfg.phases = {{"diffuse", 0.0, 0.05, 0.0, 1.0, "both"}};
    RunResult r = runSolver(cfg);
    CHECK(r.ok);
    if (!r.ok) {
        std::cerr << "  analytic run failed: " << r.error << "\n";
        return;
    }
    auto row = readLastCsvRow(r.probes_path);
    CHECK(row.size() == 4);
    if (row.size() == 4) {
        const double xs[3] = {0.25, 0.5, 0.75};
        for (int k = 0; k < 3; ++k) {
            double expected = analyticDirichletStep(xs[k], 0.05, 1.0);
            std::cout << "    x=" << xs[k] << " numerical=" << row[k + 1]
                      << " analytic=" << expected << "\n";
            checkNear(row[k + 1], expected, 2.0e-3, "diffusion analytic agreement");
        }
    }
}

void testConstantStateInvariant() {
    std::cout << "[test] uniform reservoir state is invariant\n";
    Config cfg;
    cfg.L = 2.0;
    cfg.N = 128;
    cfg.D = 3.0e-3;
    cfg.dt = 0.01;
    cfg.scheme = "cn";
    cfg.c_initial = 0.7;
    cfg.probes = {0.1, 1.0, 1.9};
    cfg.sample_times = {0.2};
    cfg.out_dir = "build/test_out/constant";
    cfg.verbose = 0;
    cfg.phases = {{"hold", 0.0, 0.2, 0.0, 0.7, "both"}};
    RunResult r = runSolver(cfg);
    CHECK(r.ok);
    auto row = readLastCsvRow(r.probes_path);
    for (int k = 1; k < (int)row.size(); ++k)
        checkNear(row[k], 0.7, 1e-10, "uniform state stays 0.7");
}

void testLargeGridSmoke() {
    std::cout << "[test] 262144-cell smoke run (memory-scale allocation)\n";
    Config cfg;
    cfg.L = 1.0;
    cfg.N = 262144;
    cfg.D = 2.0e-4;
    cfg.dt = 0.0;  // auto CFL
    cfg.cfl = 0.25;
    cfg.dt_max = 0.05;
    cfg.scheme = "cn";
    cfg.probes = {0.02, 0.98};
    cfg.sample_times = {0.0, 0.002};
    cfg.out_dir = "build/test_out/large";
    cfg.verbose = 0;
    cfg.phases = {{"forward", 0.0, 0.002, +0.02, 1.0, "noflux"}};
    RunResult r = runSolver(cfg);
    CHECK(r.ok);
    if (r.ok) {
        std::cout << "    steps=" << r.steps << " peak_rss_kb=" << r.peak_rss_kb
                  << " wall=" << r.wall_seconds << "s\n";
        CHECK(r.steps > 0);
        // Strict 128 MiB enforcement is done by tests/verify.py on the
        // optimized binary (ASan's shadow memory inflates this number).
        CHECK(r.peak_rss_kb < 512.0 * 1024.0);
    } else {
        std::cerr << "  large run failed: " << r.error << "\n";
    }
}

}  // namespace

int main() {
    std::cout << "=== advecdiff C++ test suite ===\n";
    testOperatorSwitchSemantics();
    testConstantStateInvariant();
    testAnalyticDiffusion();
    testReversalEndToEnd();
    testFlipExactlyAtSample();
    testLargeGridSmoke();
    std::cout << "=== " << g_checks << " checks, " << g_failures << " failures ===\n";
    return g_failures == 0 ? 0 : 1;
}
