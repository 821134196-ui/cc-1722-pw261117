#include "solver.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <sys/resource.h>
#include <vector>

namespace advec {

namespace {

bool nearTime(double t, double target) {
    double scale = std::max(1.0, std::fabs(target));
    return std::fabs(t - target) <= 1e-11 * scale;
}

bool containsTime(const std::vector<double>& v, double t) {
    for (double x : v)
        if (nearTime(t, x)) return true;
    return false;
}

std::vector<double> sortedUnique(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    std::vector<double> out;
    for (double x : v) {
        if (out.empty() || !nearTime(out.back(), x)) out.push_back(x);
        else if (std::fabs(x - out.back()) < std::fabs(out.back()) * 1e-15)
            out.back() = (out.back() + x) * 0.5;
    }
    return out;
}

std::string jsonEscape(const std::string& s) {
    std::string o;
    o.reserve(s.size() + 8);
    for (char ch : s) {
        switch (ch) {
            case '"': o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n"; break;
            case '\r': o += "\\r"; break;
            case '\t': o += "\\t"; break;
            default:
                if (static_cast<unsigned char>(ch) < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x",
                                  static_cast<unsigned char>(ch));
                    o += buf;
                } else {
                    o.push_back(ch);
                }
        }
    }
    return o;
}

std::string joinPath(const std::string& dir, const std::string& file) {
    if (file.empty()) return dir;
    if (file[0] == '/') return file;
    if (dir.empty()) return file;
    if (dir.back() == '/') return dir + file;
    return dir + "/" + file;
}

// One tridiagonal solve A x = rhs with Thomas algorithm; result in x.
void thomasSolve(const std::vector<double>& Al, const std::vector<double>& Ad,
                 const std::vector<double>& Au, const std::vector<double>& rhs,
                 std::vector<double>& cp, std::vector<double>& dp,
                 std::vector<double>& x) {
    const int n = static_cast<int>(Ad.size());
    cp[0] = Au[0] / Ad[0];
    dp[0] = rhs[0] / Ad[0];
    for (int i = 1; i < n; ++i) {
        double denom = Ad[i] - Al[i] * cp[i - 1];
        if (std::fabs(denom) < 1e-300)
            throw std::runtime_error("tridiagonal matrix is singular");
        cp[i] = Au[i] / denom;
        dp[i] = (rhs[i] - Al[i] * dp[i - 1]) / denom;
    }
    x[n - 1] = dp[n - 1];
    for (int i = n - 2; i >= 0; --i) x[i] = dp[i] - cp[i] * x[i + 1];
}

}  // namespace

std::vector<double> PhaseOp::applyM(const std::vector<double>& c) const {
    const int n = static_cast<int>(c.size());
    std::vector<double> out(n, 0.0);
    for (int i = 0; i < n; ++i) {
        double v = md[i] * c[i];
        if (i > 0) v += lo[i] * c[i - 1];
        if (i + 1 < n) v += mu[i] * c[i + 1];
        out[i] = v;
    }
    return out;
}

PhaseOp buildPhaseOp(const Phase& ph, double L, int N, double D,
                     const std::string& advPref, double peLimit) {
    if (N < 2) throw std::runtime_error("grid size N must be >= 2");
    if (!(L > 0.0)) throw std::runtime_error("domain length L must be positive");
    if (D < 0.0 || !std::isfinite(D)) throw std::runtime_error("bad diffusivity D");

    PhaseOp op;
    op.dx = L / static_cast<double>(N);
    op.alpha = D / op.dx;
    op.beta = 2.0 * op.alpha;

    // Choose the advection stencil.  Central is second order and introduces
    // no numerical diffusion, but its tridiagonal coefficients stay sign-
    // compatible with Thomas stability only while the cell Peclet number
    // |u|*dx/D is small; otherwise fall back to monotone upwind.
    std::string pref = advPref;
    for (char& ch : pref) ch = static_cast<char>(std::tolower(ch));
    bool central = false;
    if (pref == "central") {
        central = true;
    } else if (pref == "upwind") {
        central = false;
    } else {
        double pe = (D > 0.0) ? std::fabs(ph.u) * op.dx / D : std::numeric_limits<double>::infinity();
        central = (ph.u != 0.0 && pe <= peLimit);
    }
    op.adv_mode = central ? "central" : "upwind";

    op.lo.assign(N, 0.0);
    op.md.assign(N, 0.0);
    op.mu.assign(N, 0.0);
    op.b.assign(N, 0.0);

    const double dx = op.dx;
    const double alpha = op.alpha;
    const double beta = op.beta;
    const double u = ph.u;
    const double cin = ph.c_in;

    // --- Boundary diffusion modes / reservoir values ---------------------
    bool leftDir = false, rightDir = false;
    double cL = 0.0, cR = 0.0;
    if (u > 0.0) {
        // Flow enters at the left: left is the prescribed inlet reservoir.
        leftDir = true;
        cL = cin;
        // Right is the outflow: zero-gradient diffusion boundary.
    } else if (u < 0.0) {
        // Flow enters at the right after reversal: the OPPOSITE end gets the
        // new inlet concentration; the old inlet (left) is now the outlet.
        rightDir = true;
        cR = cin;
    } else {
        std::string zb = ph.zero_bc;
        for (char& ch : zb) ch = static_cast<char>(std::tolower(ch));
        if (zb == "left") {
            leftDir = true;
            cL = cin;
        } else if (zb == "right") {
            rightDir = true;
            cR = cin;
        } else if (zb == "both" || zb == "fixed" || zb == "dirichlet") {
            leftDir = true;
            cL = cin;
            rightDir = true;
            cR = cin;
        } else {
            // "noflux" (default): sealed ends, zero diffusive flux.
            leftDir = rightDir = false;
        }
    }
    op.left_dirichlet = leftDir;
    op.right_dirichlet = rightDir;
    op.c_left_bc = cL;
    op.c_right_bc = cR;

    // --- Boundary face fluxes: J_L = jL_c0*c[0] + jL_k -------------------
    double jLc0 = 0.0, jLk = 0.0;
    if (leftDir) {
        jLc0 += -beta;          // diffusive term 2D/dx (cL - c0)
        jLk += beta * cL;
    }
    if (u > 0.0) {
        jLk += u * cin;         // inlet advection uses prescribed c_in
    } else if (u < 0.0) {
        jLc0 += u;             // outlet advection: upwind cell c[0] (u<0)
    }
    op.jL_c0 = jLc0;
    op.jL_k = jLk;

    // --- Boundary face fluxes: J_R = jR_cN*c[N-1] + jR_k ---------------
    double jRcN = 0.0, jRk = 0.0;
    if (rightDir) {
        jRcN += beta;           // diffusive term 2D/dx (c[N-1] - cR)
        jRk += -beta * cR;
    }
    if (u > 0.0) {
        jRcN += u;              // outlet advection: upwind cell c[N-1]
    } else if (u < 0.0) {
        jRk += u * cin;         // new inlet advection at the right (u<0)
    }
    op.jR_cN = jRcN;
    op.jR_k = jRk;

    // --- Cell rows of dc/dt = (J_{i-1/2} - J_{i+1/2}) / dx --------------
    for (int i = 0; i < N; ++i) {
        if (central) {
            // Second-order central advection at every interior face:
            //   J_{i+1/2} = (alpha + u/2) c_i + (-alpha + u/2) c_{i+1}
            // The same tridiagonal row layout results for both signs of u.
            if (i == 0) {
                op.md[0] = (jLc0 - (alpha + 0.5 * u)) / dx;
                op.mu[0] = (alpha - 0.5 * u) / dx;
                op.b[0] = jLk / dx;
                op.lo[0] = 0.0;
            } else if (i == N - 1) {
                op.lo[N - 1] = (alpha + 0.5 * u) / dx;
                op.md[N - 1] = ((-alpha + 0.5 * u) - jRcN) / dx;
                op.b[N - 1] = -jRk / dx;
                op.mu[N - 1] = 0.0;
            } else {
                op.lo[i] = (alpha + 0.5 * u) / dx;
                op.md[i] = -2.0 * alpha / dx;
                op.mu[i] = (alpha - 0.5 * u) / dx;
                op.b[i] = 0.0;
            }
            continue;
        }

        if (i == 0) {
            // Cell 0: left face is the boundary J_L; right face is 1/2.
            if (u >= 0.0) {
                // J_{1/2} = (alpha + u) c0 - alpha c1
                op.md[0] = (jLc0 - (alpha + u)) / dx;
                op.mu[0] = alpha / dx;
                op.b[0] = jLk / dx;
            } else {
                // J_{1/2} = alpha c0 + (u - alpha) c1
                op.md[0] = (jLc0 - alpha) / dx;
                op.mu[0] = -(u - alpha) / dx;
                op.b[0] = jLk / dx;
            }
            op.lo[0] = 0.0;
        } else if (i == N - 1) {
            // Last cell: left face is N-3/2; right face is boundary J_R.
            if (u >= 0.0) {
                // J_{N-3/2} = (alpha + u) c[N-2] - alpha c[N-1]
                op.lo[N - 1] = (alpha + u) / dx;
                op.md[N - 1] = (-alpha - jRcN) / dx;
                op.b[N - 1] = -jRk / dx;
            } else {
                // J_{N-3/2} = alpha c[N-2] + (u - alpha) c[N-1]
                op.lo[N - 1] = alpha / dx;
                op.md[N - 1] = ((u - alpha) - jRcN) / dx;
                op.b[N - 1] = -jRk / dx;
            }
            op.mu[N - 1] = 0.0;
        } else {
            // Interior cell.
            if (u >= 0.0) {
                op.lo[i] = (alpha + u) / dx;
                op.md[i] = (-2.0 * alpha - u) / dx;
                op.mu[i] = alpha / dx;
            } else {
                op.lo[i] = alpha / dx;
                op.md[i] = (u - 2.0 * alpha) / dx;
                op.mu[i] = (alpha - u) / dx;
            }
            op.b[i] = 0.0;
        }
    }
    return op;
}

double sampleProbe(const std::vector<double>& c, double L, int N, double x) {
    if (c.empty()) throw std::runtime_error("sampleProbe: empty field");
    if (!(x >= 0.0 && x <= L))
        throw std::runtime_error("probe x=" + std::to_string(x) + " outside [0,L]");
    const double dx = L / static_cast<double>(N);
    const double xFirst = 0.5 * dx;            // center of cell 0
    const double xLast = L - 0.5 * dx;        // center of last cell

    if (N == 1) return c[0];
    if (x <= xFirst) {
        // Linear extrapolation through c[0], c[1] (spacing dx).
        return c[0] + (x - xFirst) / dx * (c[1] - c[0]);
    }
    if (x >= xLast) {
        return c[N - 1] + (x - xLast) / dx * (c[N - 1] - c[N - 2]);
    }
    int i = static_cast<int>(std::floor((x - 0.5 * dx) / dx));
    i = std::max(0, std::min(i, N - 2));
    const double xLeft = (static_cast<double>(i) + 0.5) * dx;
    double w = (x - xLeft) / dx;
    w = std::max(0.0, std::min(1.0, w));
    return c[i] * (1.0 - w) + c[i + 1] * w;
}

double peakRssKb() {
#ifdef __linux__
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) == 0) return static_cast<double>(ru.ru_maxrss);
#endif
    return 0.0;
}

RunResult runSolver(const Config& cfgIn) {
    RunResult res;
    const auto tStart = std::chrono::steady_clock::now();
    try {
        Config cfg = cfgIn;

        // ---- Validate and order the phase schedule ---------------------
        if (cfg.N < 2) throw std::runtime_error("N must be >= 2");
        if (cfg.L <= 0.0) throw std::runtime_error("L must be > 0");
        if (cfg.phases.empty()) throw std::runtime_error("no phases defined");

        std::vector<Phase> phases = cfg.phases;
        std::sort(phases.begin(), phases.end(),
                  [](const Phase& a, const Phase& b) { return a.t0 < b.t0; });
        for (size_t k = 0; k < phases.size(); ++k) {
            if (phases[k].t1 <= phases[k].t0)
                throw std::runtime_error("phase '" + phases[k].name + "' has bad interval");
            if (k > 0) {
                double gap = phases[k].t0 - phases[k - 1].t1;
                double tol = 1e-9 * std::max({1.0, std::fabs(phases[k].t0),
                                              std::fabs(phases[k - 1].t1)});
                if (gap > tol)
                    throw std::runtime_error("schedule gap between phases at t=" +
                                             std::to_string(phases[k - 1].t1));
                if (gap < -tol)
                    throw std::runtime_error("schedule overlaps near t=" +
                                              std::to_string(phases[k].t0));
            }
        }
        const double T = phases.back().t1;
        if (phases.front().t0 > 1e-9 * std::max(1.0, T))
            throw std::runtime_error("first phase must start at t=0");

        // ---- Resolve probe / sample / profile time sets -----------------
        for (double x : cfg.probes)
            if (!(x >= 0.0 && x <= cfg.L))
                throw std::runtime_error("probe x=" + std::to_string(x) + " outside [0,L]");
        if (cfg.probes.empty())
            throw std::runtime_error("at least one probe position is required");

        std::vector<double> samples = cfg.sample_times;
        if (samples.empty() && cfg.sample_dt > 0.0) {
            for (double t = 0.0; t < T - 1e-12; t += cfg.sample_dt) samples.push_back(t);
            samples.push_back(T);
        }
        if (cfg.sample_endpoints) {
            samples.push_back(0.0);
            samples.push_back(T);
        }
        for (double t : samples)
            if (t < -1e-9 || t > T + 1e-9 * std::max(1.0, T))
                throw std::runtime_error("sample time " + std::to_string(t) + " outside [0,T]");
        samples = sortedUnique(samples);

        std::vector<double> profileTimes;
        if (cfg.write_profile && cfg.profile_dt > 0.0) {
            for (double t = 0.0; t < T - 1e-12; t += cfg.profile_dt)
                profileTimes.push_back(t);
            profileTimes.push_back(T);
            profileTimes = sortedUnique(profileTimes);
        }

        // Event grid = phase boundaries + every output time.  Stepping never
        // crosses an event, so a flip exactly on a sample time is one atomic
        // event: output is taken at the instant, then the new phase applies.
        std::vector<double> events;
        events.push_back(0.0);
        events.push_back(T);
        for (const Phase& p : phases) {
            events.push_back(p.t0);
            events.push_back(p.t1);
        }
        for (double t : samples) events.push_back(t);
        for (double t : profileTimes) events.push_back(t);
        events = sortedUnique(events);
        res.events = static_cast<long long>(events.size());

        // ---- Output files ----------------------------------------------
        std::error_code ec;
        std::filesystem::create_directories(cfg.out_dir, ec);
        if (ec) throw std::runtime_error("cannot create output dir '" + cfg.out_dir + "': " + ec.message());

        const std::string probesPath = joinPath(cfg.out_dir, cfg.probes_file);
        const std::string massPath = joinPath(cfg.out_dir, cfg.mass_file);
        const std::string summaryPath = joinPath(cfg.out_dir, cfg.summary_file);
        const std::string profilePath = joinPath(cfg.out_dir, cfg.profile_file);

        std::ofstream pout(probesPath, std::ios::out | std::ios::trunc);
        std::ofstream mout(massPath, std::ios::out | std::ios::trunc);
        if (!pout) throw std::runtime_error("cannot write " + probesPath);
        if (!mout) throw std::runtime_error("cannot write " + massPath);
        pout << std::fixed << std::setprecision(cfg.csv_precision);
        mout << std::fixed << std::setprecision(cfg.csv_precision);
        pout << "time";
        for (size_t k = 0; k < cfg.probes.size(); ++k) pout << ",probe_" << k;
        pout << "\n";
        mout << "time,total_mass,mass_change,cum_boundary_flux,"
                "balance_abs_residual,balance_rel_residual\n";

        std::ofstream fout;
        if (cfg.write_profile) {
            fout.open(profilePath, std::ios::out | std::ios::trunc);
            if (!fout) throw std::runtime_error("cannot write " + profilePath);
            fout << std::fixed << std::setprecision(cfg.csv_precision);
            fout << "time,x,concentration\n";
        }

        // ---- State and work arrays (allocated once, no per-step growth) -
        const int N = cfg.N;
        const double dx = cfg.L / static_cast<double>(N);
        std::vector<double> c(N, cfg.c_initial);
        std::vector<double> cnext(N);
        std::vector<double> Al(N), Ad(N), Au(N), rhs(N);
        std::vector<double> cp(N), dp(N);

        auto massOf = [&](const std::vector<double>& field) {
            return dx * std::accumulate(field.begin(), field.end(), 0.0);
        };
        const double mass0 = massOf(c);
        double cScale = std::max(1.0, std::fabs(cfg.c_initial));
        for (const Phase& p : phases) cScale = std::max(cScale, std::fabs(p.c_in));
        const double massScale = std::max(std::fabs(mass0), cfg.L * cScale);

        double fluxCum = 0.0;
        double fluxLeftCum = 0.0;
        double fluxRightCum = 0.0;
        long long steps = 0;

        auto writeProbeRow = [&](double t) {
            pout << t;
            for (double x : cfg.probes) pout << ',' << sampleProbe(c, cfg.L, N, x);
            pout << '\n';
        };
        auto writeMassRow = [&](double t) {
            double m = massOf(c);
            double dM = m - mass0;
            double resid = dM - fluxCum;
            double rel = std::fabs(resid) / std::max({std::fabs(fluxCum), std::fabs(dM),
                                                      1e-300 * massScale});
            mout << t << ',' << m << ',' << dM << ',' << fluxCum << ','
                 << std::fabs(resid) << ',' << rel << '\n';
            return rel;
        };
        auto writeProfileRow = [&](double t) {
            for (int i = 0; i < N; ++i) {
                double x = (static_cast<double>(i) + 0.5) * dx;
                fout << t << ',' << x << ',' << c[i] << '\n';
            }
        };

        // Initial output at t = 0.
        double balanceRelNow = 0.0;
        if (containsTime(samples, 0.0)) {
            writeProbeRow(0.0);
            balanceRelNow = writeMassRow(0.0);
        }
        if (cfg.write_profile && containsTime(profileTimes, 0.0)) writeProfileRow(0.0);

        if (cfg.verbose >= 1) {
            std::cout << "[advecdiff] L=" << cfg.L << " N=" << N << " D=" << cfg.D
                      << " scheme=" << cfg.scheme << " advection=" << cfg.advection
                      << " pe_limit=" << cfg.pe_limit << " T=" << T << "\n";
            for (const Phase& p : phases)
                std::cout << "  phase " << (p.name.empty() ? "<unnamed>" : p.name)
                          << ": t=[" << p.t0 << "," << p.t1 << "] u=" << p.u
                          << " c_in=" << p.c_in << " zero_bc=" << p.zero_bc << "\n";
            std::cout << "  probes x=";
            for (double x : cfg.probes) std::cout << x << ' ';
            std::cout << "\n  events=" << events.size() << " samples=" << samples.size()
                      << "\n";
        }

        // ---- Event-driven stepping --------------------------------------
        for (size_t e = 0; e + 1 < events.size(); ++e) {
            const double a = events[e];
            const double b = events[e + 1];
            const double len = b - a;
            if (!(len > 0.0)) continue;  // duplicate events already removed

            // Find the phase active on this open interval.
            const double mid = 0.5 * (a + b);
            const Phase* phase = nullptr;
            for (const Phase& p : phases) {
                if (mid >= p.t0 - 1e-12 && mid <= p.t1 + 1e-12) {
                    phase = &p;
                    break;
                }
            }
            if (!phase)
                throw std::runtime_error("no phase covers interval [" + std::to_string(a) +
                                         "," + std::to_string(b) + "]");

            PhaseOp op = buildPhaseOp(*phase, cfg.L, N, cfg.D, cfg.advection, cfg.pe_limit);

            // Choose equal sub-steps landing exactly on event b.
            double dtTarget = cfg.dt > 0.0 ? cfg.dt : cfg.dt_max;
            if (cfg.dt <= 0.0 && std::fabs(phase->u) > 0.0)
                dtTarget = std::min(cfg.dt_max, cfg.cfl * dx / std::fabs(phase->u));
            if (dtTarget > cfg.dt_max) dtTarget = cfg.dt_max;  // safety cap
            long long nSub = static_cast<long long>(std::ceil(len / dtTarget - 1e-12));
            if (nSub < 1) nSub = 1;
            const double h = len / static_cast<double>(nSub);

            const bool cn = (cfg.scheme == "cn");
            const double theta = cn ? 0.5 : 1.0;

            for (long long s = 0; s < nSub; ++s) {
                const double jbOld = op.netInwardFlux(c);
                const double jLOld = op.fluxLeft(c);
                const double jROld = op.fluxRight(c);

                // Matrix A = I - theta*h*M.
                for (int i = 0; i < N; ++i) {
                    Al[i] = -theta * h * op.lo[i];
                    Ad[i] = 1.0 - theta * h * op.md[i];
                    Au[i] = -theta * h * op.mu[i];
                }
                if (cn) {
                    // d = c + 0.5 h M c + h b
                    for (int i = 0; i < N; ++i) {
                        double mc = op.md[i] * c[i];
                        if (i > 0) mc += op.lo[i] * c[i - 1];
                        if (i + 1 < N) mc += op.mu[i] * c[i + 1];
                        rhs[i] = c[i] + 0.5 * h * mc + h * op.b[i];
                    }
                } else {
                    // Backward Euler: d = c + h b
                    for (int i = 0; i < N; ++i) rhs[i] = c[i] + h * op.b[i];
                }

                thomasSolve(Al, Ad, Au, rhs, cp, dp, cnext);
                c.swap(cnext);
                ++steps;

                // Consistent boundary-flux accumulation matching the update.
                const double jbNew = op.netInwardFlux(c);
                const double jLNew = op.fluxLeft(c);
                const double jRNew = op.fluxRight(c);
                if (cn) {
                    fluxCum += h * 0.5 * (jbOld + jbNew);
                    fluxLeftCum += h * 0.5 * (jLOld + jLNew);
                    fluxRightCum += h * 0.5 * (jROld + jRNew);
                } else {
                    fluxCum += h * jbNew;
                    fluxLeftCum += h * jLNew;
                    fluxRightCum += h * jRNew;
                }
            }

            // Event time b reached exactly: emit outputs, then the next
            // interval picks up the (possibly switched) phase.
            if (containsTime(samples, b)) {
                writeProbeRow(b);
                balanceRelNow = writeMassRow(b);
            }
            if (cfg.write_profile && containsTime(profileTimes, b)) writeProfileRow(b);
        }

        pout.flush();
        mout.flush();
        if (fout.is_open()) fout.flush();
        if (!pout.good() || !mout.good()) throw std::runtime_error("error writing CSV output");

        const double massFinal = massOf(c);
        const double dM = massFinal - mass0;
        const double resid = dM - fluxCum;
        const double rel = std::fabs(resid) / std::max({std::fabs(fluxCum), std::fabs(dM),
                                                        1e-300 * massScale});

        res.ok = true;
        res.t_final = T;
        res.steps = steps;
        res.mass_initial = mass0;
        res.mass_final = massFinal;
        res.mass_change = dM;
        res.flux_cumulative = fluxCum;
        res.balance_abs_err = std::fabs(resid);
        res.balance_rel_err = rel;
        res.peak_rss_kb = peakRssKb();
        res.wall_seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - tStart).count();
        res.probes_path = probesPath;
        res.mass_path = massPath;
        res.summary_path = summaryPath;

        // ---- summary.json ----------------------------------------------
        std::ofstream sout(summaryPath, std::ios::out | std::ios::trunc);
        if (!sout) throw std::runtime_error("cannot write " + summaryPath);
        sout << std::setprecision(17);
        sout << "{\n";
        sout << "  \"ok\": true,\n";
        sout << "  \"config_path\": \"" << jsonEscape(cfg.config_path) << "\",\n";
        sout << "  \"L\": " << cfg.L << ",\n";
        sout << "  \"N\": " << N << ",\n";
        sout << "  \"dx\": " << dx << ",\n";
        sout << "  \"D\": " << cfg.D << ",\n";
        sout << "  \"scheme\": \"" << cfg.scheme << "\",\n";
        sout << "  \"advection\": \"" << cfg.advection << "\",\n";
        sout << "  \"pe_limit\": " << cfg.pe_limit << ",\n";
        sout << "  \"t_final\": " << T << ",\n";
        sout << "  \"steps\": " << steps << ",\n";
        sout << "  \"events\": " << res.events << ",\n";
        sout << "  \"wall_seconds\": " << res.wall_seconds << ",\n";
        sout << "  \"peak_rss_kb\": " << res.peak_rss_kb << ",\n";
        sout << "  \"mass_initial\": " << mass0 << ",\n";
        sout << "  \"mass_final\": " << massFinal << ",\n";
        sout << "  \"mass_change\": " << dM << ",\n";
        sout << "  \"cum_boundary_flux\": " << fluxCum << ",\n";
        sout << "  \"cum_flux_left\": " << fluxLeftCum << ",\n";
        sout << "  \"cum_flux_right\": " << fluxRightCum << ",\n";
        sout << "  \"balance_abs_err\": " << std::fabs(resid) << ",\n";
        sout << "  \"balance_rel_err\": " << rel << ",\n";
        sout << "  \"mass_scale\": " << massScale << ",\n";
        sout << "  \"probes\": [";
        for (size_t k = 0; k < cfg.probes.size(); ++k)
            sout << (k ? ", " : "") << cfg.probes[k];
        sout << "],\n";
        sout << "  \"sample_times\": [";
        for (size_t k = 0; k < samples.size(); ++k)
            sout << (k ? ", " : "") << samples[k];
        sout << "],\n";
        sout << "  \"phases\": [";
        for (size_t k = 0; k < phases.size(); ++k) {
            const Phase& p = phases[k];
            sout << (k ? ", " : "") << "\n    {\"name\": \"" << jsonEscape(p.name)
                 << "\", \"t0\": " << p.t0 << ", \"t1\": " << p.t1
                 << ", \"u\": " << p.u << ", \"c_in\": " << p.c_in
                 << ", \"zero_bc\": \"" << jsonEscape(p.zero_bc) << "\"}";
        }
        sout << (phases.empty() ? "" : "\n  ") << "],\n";
        sout << "  \"probe_final_values\": [";
        for (size_t k = 0; k < cfg.probes.size(); ++k)
            sout << (k ? ", " : "") << sampleProbe(c, cfg.L, N, cfg.probes[k]);
        sout << "],\n";
        sout << "  \"outputs\": {\"probes\": \"" << jsonEscape(probesPath)
             << "\", \"mass\": \"" << jsonEscape(massPath) << "\"";
        if (cfg.write_profile)
            sout << ", \"profile\": \"" << jsonEscape(profilePath) << "\"";
        sout << "}\n";
        sout << "}\n";
        sout.close();

        if (cfg.verbose >= 1) {
            std::cout << "[advecdiff] done in " << res.wall_seconds << " s, steps=" << steps
                      << ", peak RSS=" << res.peak_rss_kb << " KiB\n";
            std::cout << "[advecdiff] mass M0=" << mass0 << " Mf=" << massFinal
                      << " dM=" << dM << " Q=" << fluxCum << "\n";
            std::cout << "[advecdiff] balance abs err=" << res.balance_abs_err
                      << " rel=" << rel << " (last row rel=" << balanceRelNow << ")\n";
            std::cout << "[advecdiff] probes -> " << probesPath << "\n";
            std::cout << "[advecdiff] mass   -> " << massPath << "\n";
            std::cout << "[advecdiff] summary-> " << summaryPath << "\n";
        }
        return res;
    } catch (const std::exception& e) {
        res.ok = false;
        res.error = e.what();
        return res;
    }
}

}  // namespace advec
