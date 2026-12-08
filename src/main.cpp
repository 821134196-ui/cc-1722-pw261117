// advecdiff — 1D advection-diffusion solver with forward / still / reverse
// three-phase flow reversal in a single run.
//
// Usage:
//   advecdiff [config.conf|config.json] [options]
//   advecdiff                # run the built-in canonical reversal scenario
//
// Options:
//   -c, --config <path>      config file (key=value .conf or .json)
//   -o, --out-dir <dir>      override output directory
//       --N <int>            override number of cells
//       --dt <double>        override fixed time step (0 = auto)
//       --scheme <cn|be>     override time scheme
//       --probe <x>          append a probe position (repeatable)
//       --sample-time <t>    append an explicit sample time (repeatable)
//       --quiet              suppress normal logging
//   -h, --help               show this help
#include "config.h"
#include "solver.h"

#include <iostream>
#include <string>
#include <vector>

namespace {

void printHelp(const char* prog) {
    std::cout
        << "advecdiff: 1D advection-diffusion with three-phase flow reversal\n\n"
        << "Usage:\n"
        << "  " << prog << " [config] [options]\n\n"
        << "Arguments:\n"
        << "  config                 Path to a .conf (key=value) or .json config.\n"
        << "                         With no config the built-in canonical scenario\n"
        << "                         (forward 0-25, still 25-35, reverse 35-60)\n"
        << "                         is run and outputs go to ./run_output.\n\n"
        << "Options:\n"
        << "  -c, --config <path>    Config file path.\n"
        << "  -o, --out-dir <dir>    Output directory (default: from config).\n"
        << "      --N <int>          Override grid cell count.\n"
        << "      --dt <double>      Override time step target (0 = auto/CFL).\n"
        << "      --scheme <cn|be>  Time integration (default cn).\n"
        << "      --advection <m>   Advection stencil: auto|central|upwind\n"
        << "                        (default auto: central when Pe<=2).\n"
        << "      --probe <x>        Add probe at x (repeatable).\n"
        << "      --sample-time <t> Add sample time (repeatable).\n"
        << "      --profile          Write full profile snapshots.\n"
        << "      --quiet            Reduce logging.\n"
        << "  -h, --help             Show this help.\n\n"
        << "Outputs (in the output directory):\n"
        << "  probes.csv   time,probe_0,... curves at configured x positions\n"
        << "  mass.csv     mass vs cumulative boundary flux and balance error\n"
        << "  summary.json machine-readable run summary and diagnostics\n";
}

double argDouble(const std::string& s, const std::string& name) {
    try {
        size_t used = 0;
        double v = std::stod(s, &used);
        if (s.substr(used).find_first_not_of(" \t\r\n") != std::string::npos)
            throw std::runtime_error("trailing characters");
        return v;
    } catch (const std::exception& e) {
        throw std::runtime_error("bad numeric value for " + name + ": " + s);
    }
}

int argInt(const std::string& s, const std::string& name) {
    double v = argDouble(s, name);
    if (v != static_cast<double>(static_cast<long long>(v)))
        throw std::runtime_error(name + " must be an integer");
    return static_cast<int>(v);
}

}  // namespace

int main(int argc, char** argv) {
    using namespace advec;

    std::string configPath;
    std::string outDirOverride;
    bool hasN = false;
    int NOverride = 0;
    bool hasDt = false;
    double dtOverride = 0.0;
    std::string schemeOverride;
    std::string advOverride;
    std::vector<double> extraProbes;
    std::vector<double> extraSampleTimes;
    bool profileOverride = false;
    bool quiet = false;

    std::vector<std::string> positional;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto needValue = [&](const std::string& opt) -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("option " + opt + " needs a value");
            return argv[++i];
        };
        if (a == "-h" || a == "--help") {
            printHelp(argv[0]);
            return 0;
        } else if (a == "-c" || a == "--config") {
            configPath = needValue(a);
        } else if (a == "-o" || a == "--out-dir") {
            outDirOverride = needValue(a);
        } else if (a == "--N" || a == "--n") {
            NOverride = argInt(needValue(a), "--N");
            hasN = true;
        } else if (a == "--dt") {
            dtOverride = argDouble(needValue(a), "--dt");
            hasDt = true;
        } else if (a == "--scheme") {
            schemeOverride = needValue(a);
        } else if (a == "--advection" || a == "--adv") {
            advOverride = needValue(a);
        } else if (a == "--probe") {
            extraProbes.push_back(argDouble(needValue(a), "--probe"));
        } else if (a == "--sample-time") {
            extraSampleTimes.push_back(argDouble(needValue(a), "--sample-time"));
        } else if (a == "--profile") {
            profileOverride = true;
        } else if (a == "--quiet") {
            quiet = true;
        } else if (!a.empty() && a[0] == '-') {
            std::cerr << "advecdiff: unknown option " << a << " (try --help)\n";
            return 2;
        } else {
            positional.push_back(a);
        }
    }
    if (!positional.empty() && configPath.empty()) configPath = positional[0];
    if (positional.size() > 1) {
        std::cerr << "advecdiff: too many positional arguments\n";
        return 2;
    }

    try {
        Config cfg;
        if (!configPath.empty()) {
            cfg = Config::load(configPath);
        } else {
            cfg = Config::canonical();
            if (!quiet)
                std::cout << "advecdiff: no config given; running built-in canonical "
                             "three-phase scenario.\n";
        }
        if (!outDirOverride.empty()) cfg.out_dir = outDirOverride;
        if (hasN) cfg.N = NOverride;
        if (hasDt) cfg.dt = dtOverride;
        if (!schemeOverride.empty()) cfg.scheme = schemeOverride;
        if (!advOverride.empty()) cfg.advection = advOverride;
        if (profileOverride) cfg.write_profile = true;
        if (quiet) cfg.verbose = 0;
        for (double x : extraProbes) cfg.probes.push_back(x);
        for (double t : extraSampleTimes) cfg.sample_times.push_back(t);

        RunResult res = runSolver(cfg);
        if (!res.ok) {
            std::cerr << "advecdiff: solver failed: " << res.error << "\n";
            return 1;
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "advecdiff: " << e.what() << "\n";
        return 2;
    }
}
