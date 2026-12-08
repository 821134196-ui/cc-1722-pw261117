#include "config.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>

namespace advec {

namespace {

std::string trim(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

// Truncate a key=value line at an inline comment (#, ; or //).  Config values
// here are numbers, comma lists, identifiers and paths that never contain
// those comment markers.
std::string stripInlineComment(const std::string& line) {
    size_t cut = std::string::npos;
    for (size_t i = 0; i < line.size(); ++i) {
        char ch = line[i];
        if (ch == '#' || ch == ';') {
            cut = i;
            break;
        }
        if (ch == '/' && i + 1 < line.size() && line[i + 1] == '/') {
            cut = i;
            break;
        }
    }
    return cut == std::string::npos ? line : line.substr(0, cut);
}

std::string normalizeKey(std::string k) {
    std::transform(k.begin(), k.end(), k.begin(),
                   [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    for (char& ch : k) {
        if (ch == '-' || ch == ' ' || ch == '.') ch = '_';
    }
    return k;
}

bool parseBool(const std::string& v) {
    std::string s = trim(v);
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    return s == "true" || s == "1" || s == "yes" || s == "on";
}

double parseDouble(const std::string& v, const std::string& what) {
    std::string s = trim(v);
    if (s.empty()) throw std::runtime_error("empty numeric value for " + what);
    try {
        size_t used = 0;
        double d = std::stod(s, &used);
        if (trim(s.substr(used)).size() != 0)
            throw std::runtime_error("trailing characters in " + what + " = '" + v + "'");
        if (!std::isfinite(d)) throw std::runtime_error("non-finite value for " + what);
        return d;
    } catch (const std::exception& e) {
        throw std::runtime_error("cannot parse " + what + " = '" + v + "' (" + e.what() + ")");
    }
}

int parseInt(const std::string& v, const std::string& what) {
    double d = parseDouble(v, what);
    if (std::floor(d) != d) throw std::runtime_error(what + " must be an integer");
    long long i = static_cast<long long>(d);
    if (i < 1 || i > 100000000) throw std::runtime_error(what + " out of range: " + v);
    return static_cast<int>(i);
}

Phase parsePhaseLine(const std::string& raw, int idx) {
    std::vector<std::string> tok;
    std::stringstream ss(raw);
    std::string item;
    while (std::getline(ss, item, ',')) tok.push_back(trim(item));
    if (tok.size() < 4)
        throw std::runtime_error("phase #" + std::to_string(idx) +
                                 " needs at least t0,t1,u,c_in (comma separated), got: " + raw);
    Phase p;
    p.t0 = parseDouble(tok[0], "phase.t0");
    p.t1 = parseDouble(tok[1], "phase.t1");
    p.u = parseDouble(tok[2], "phase.u");
    p.c_in = parseDouble(tok[3], "phase.c_in");
    if (tok.size() >= 5 && !tok[4].empty()) p.name = tok[4];
    if (tok.size() >= 6 && !tok[5].empty()) p.zero_bc = tok[5];
    if (p.t1 <= p.t0)
        throw std::runtime_error("phase #" + std::to_string(idx) + " has t1 <= t0");
    return p;
}

void applyScalar(Config& cfg, const std::string& keyRaw, const std::string& valueRaw) {
    const std::string key = normalizeKey(keyRaw);
    const std::string val = trim(valueRaw);

    if (key == "l" || key == "length" || key == "domain_length" || key == "lx") {
        cfg.L = parseDouble(val, keyRaw);
        if (cfg.L <= 0) throw std::runtime_error("L must be positive");
    } else if (key == "n" || key == "n_cells" || key == "n_points" || key == "n_grid" ||
               key == "grid_points" || key == "cells") {
        cfg.N = parseInt(val, keyRaw);
    } else if (key == "d" || key == "diffusivity" || key == "diffusion" ||
               key == "diffusion_coefficient" || key == "D") {
        cfg.D = parseDouble(val, keyRaw);
        if (cfg.D < 0) throw std::runtime_error("D must be non-negative");
    } else if (key == "c_initial" || key == "initial_concentration" || key == "c0" ||
               key == "initial_c") {
        cfg.c_initial = parseDouble(val, keyRaw);
    } else if (key == "dt" || key == "time_step" || key == "timestep" || key == "step") {
        cfg.dt = parseDouble(val, keyRaw);
        if (cfg.dt < 0) throw std::runtime_error("dt must be non-negative");
    } else if (key == "cfl" || key == "courant") {
        cfg.cfl = parseDouble(val, keyRaw);
        if (cfg.cfl <= 0 || cfg.cfl > 10) throw std::runtime_error("cfl out of range");
    } else if (key == "dt_max" || key == "max_dt") {
        cfg.dt_max = parseDouble(val, keyRaw);
        if (cfg.dt_max <= 0) throw std::runtime_error("dt_max must be positive");
    } else if (key == "scheme" || key == "integrator" || key == "time_scheme") {
        cfg.scheme = val;
        for (char& ch : cfg.scheme) ch = static_cast<char>(std::tolower(ch));
        if (cfg.scheme != "cn" && cfg.scheme != "crank" && cfg.scheme != "crank_nicolson" &&
            cfg.scheme != "be" && cfg.scheme != "euler" && cfg.scheme != "backward_euler")
            throw std::runtime_error("unknown scheme '" + val + "' (use cn or be)");
        if (cfg.scheme.rfind("crank", 0) == 0) cfg.scheme = "cn";
        if (cfg.scheme == "euler" || cfg.scheme == "backward_euler") cfg.scheme = "be";
    } else if (key == "advection" || key == "adv" || key == "advection_scheme" ||
               key == "advection_order") {
        cfg.advection = val;
        for (char& ch : cfg.advection) ch = static_cast<char>(std::tolower(ch));
        if (cfg.advection == "linear" || cfg.advection == "second" ||
            cfg.advection == "2" || cfg.advection == "central2")
            cfg.advection = "central";
        if (cfg.advection != "auto" && cfg.advection != "central" &&
            cfg.advection != "upwind")
            throw std::runtime_error("unknown advection mode '" + val +
                                     "' (use auto|central|upwind)");
    } else if (key == "pe_limit" || key == "peclet_limit" || key == "cell_peclet_limit") {
        cfg.pe_limit = parseDouble(val, keyRaw);
        if (cfg.pe_limit < 0.0) throw std::runtime_error("pe_limit must be >= 0");
    } else if (key == "sample_dt" || key == "output_dt" || key == "sampling_dt" ||
               key == "sample_interval" || key == "output_interval") {
        cfg.sample_dt = parseDouble(val, keyRaw);
    } else if (key == "sample_times" || key == "samples" || key == "output_times") {
        cfg.sample_times = parseDoubleList(val);
    } else if (key == "probes" || key == "probe_positions" || key == "probe_x") {
        auto v = parseDoubleList(val);
        cfg.probes.insert(cfg.probes.end(), v.begin(), v.end());
    } else if (key == "probe") {
        cfg.probes.push_back(parseDouble(val, keyRaw));
    } else if (key == "out_dir" || key == "output_dir" || key == "outdir" || key == "output") {
        cfg.out_dir = val;
    } else if (key == "probes_file" || key == "probe_file" || key == "probes_csv") {
        cfg.probes_file = val;
    } else if (key == "mass_file" || key == "mass_csv") {
        cfg.mass_file = val;
    } else if (key == "summary_file" || key == "summary_json") {
        cfg.summary_file = val;
    } else if (key == "profile_file" || key == "profile_csv") {
        cfg.profile_file = val;
    } else if (key == "write_profile" || key == "profile") {
        cfg.write_profile = parseBool(val);
    } else if (key == "profile_dt") {
        cfg.profile_dt = parseDouble(val, keyRaw);
    } else if (key == "precision" || key == "csv_precision") {
        cfg.csv_precision = parseInt(val, keyRaw);
        if (cfg.csv_precision < 0 || cfg.csv_precision > 17)
            throw std::runtime_error("precision out of range");
    } else if (key == "verbose" || key == "verbosity") {
        cfg.verbose = parseInt(val, keyRaw);
    } else if (key == "sample_endpoints") {
        cfg.sample_endpoints = parseBool(val);
    } else if (key == "phase") {
        cfg.phases.push_back(parsePhaseLine(val, static_cast<int>(cfg.phases.size()) + 1));
    } else if (key == "t_end" || key == "tend" || key == "final_time" || key == "t_final") {
        // Accepted; the schedule itself defines the end, but keep it for validation.
        (void)parseDouble(val, keyRaw);
    } else {
        // Unknown keys are ignored so forward-compatible configs do not crash.
    }
}

// ---------------------------------------------------------------------------
// Minimal JSON parser (objects / arrays / numbers / strings / true/false/null)
// ---------------------------------------------------------------------------
struct Json {
    enum Type { NUL, BOOL, NUM, STR, ARR, OBJ } type = NUL;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<Json> arr;
    std::map<std::string, Json> obj;

    const Json* find(const std::string& k) const {
        if (type != OBJ) return nullptr;
        auto it = obj.find(k);
        return it == obj.end() ? nullptr : &it->second;
    }
    std::string asString(const std::string& def = "") const {
        if (type == STR) return str;
        if (type == NUM) {
            std::ostringstream os;
            os << num;
            return os.str();
        }
        if (type == BOOL) return b ? "true" : "false";
        return def;
    }
    double asNum(double def = 0.0) const { return type == NUM ? num : def; }
    bool asBool(bool def = false) const { return type == BOOL ? b : def; }
};

class JsonParser {
public:
    explicit JsonParser(const std::string& s) : s_(s) {}
    Json parse() {
        skipWs();
        Json v = parseValue();
        skipWs();
        if (pos_ != s_.size()) throw std::runtime_error("JSON: trailing characters at offset " +
                                                        std::to_string(pos_));
        return v;
    }

private:
    const std::string& s_;
    size_t pos_ = 0;

    void skipWs() {
        while (pos_ < s_.size() &&
               std::isspace(static_cast<unsigned char>(s_[pos_]))) ++pos_;
    }
    char peek() { return pos_ < s_.size() ? s_[pos_] : '\0'; }
    void expect(char ch) {
        skipWs();
        if (pos_ >= s_.size() || s_[pos_] != ch)
            throw std::runtime_error(std::string("JSON: expected '") + ch + "' at offset " +
                                     std::to_string(pos_));
        ++pos_;
    }
    Json parseValue() {
        skipWs();
        if (pos_ >= s_.size()) throw std::runtime_error("JSON: unexpected end of input");
        char ch = s_[pos_];
        if (ch == '{') return parseObject();
        if (ch == '[') return parseArray();
        if (ch == '"') {
            Json j;
            j.type = Json::STR;
            j.str = parseString();
            return j;
        }
        if (ch == 't' || ch == 'f') return parseBool();
        if (ch == 'n') return parseNull();
        return parseNumber();
    }
    std::string parseString() {
        expect('"');
        std::string out;
        while (pos_ < s_.size()) {
            char ch = s_[pos_++];
            if (ch == '"') return out;
            if (ch == '\\') {
                if (pos_ >= s_.size()) throw std::runtime_error("JSON: bad escape");
                char e = s_[pos_++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (pos_ + 4 > s_.size()) throw std::runtime_error("JSON: bad \\u");
                        unsigned code = 0;
                        for (int k = 0; k < 4; ++k) {
                            char h = s_[pos_++];
                            code <<= 4;
                            if (h >= '0' && h <= '9') code |= static_cast<unsigned>(h - '0');
                            else if (h >= 'a' && h <= 'f')
                                code |= static_cast<unsigned>(h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F')
                                code |= static_cast<unsigned>(h - 'A' + 10);
                            else throw std::runtime_error("JSON: bad unicode hex");
                        }
                        if (code < 0x80) out.push_back(static_cast<char>(code));
                        else {  // encode as UTF-8
                            out.push_back(static_cast<char>(0xC0 | (code >> 6)));
                            out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
                        }
                        break;
                    }
                    default: throw std::runtime_error("JSON: bad escape \\");
                }
            } else {
                out.push_back(ch);
            }
        }
        throw std::runtime_error("JSON: unterminated string");
    }
    Json parseObject() {
        Json j;
        j.type = Json::OBJ;
        ++pos_;  // '{'
        skipWs();
        if (peek() == '}') { ++pos_; return j; }
        while (true) {
            skipWs();
            std::string key = parseString();
            expect(':');
            Json val = parseValue();
            j.obj[key] = std::move(val);
            skipWs();
            char ch = s_[pos_++];
            if (ch == '}') break;
            if (ch != ',') throw std::runtime_error("JSON: expected ',' or '}'");
        }
        return j;
    }
    Json parseArray() {
        Json j;
        j.type = Json::ARR;
        ++pos_;  // '['
        skipWs();
        if (peek() == ']') { ++pos_; return j; }
        while (true) {
            j.arr.push_back(parseValue());
            skipWs();
            char ch = s_[pos_++];
            if (ch == ']') break;
            if (ch != ',') throw std::runtime_error("JSON: expected ',' or ']'");
        }
        return j;
    }
    Json parseBool() {
        if (s_.compare(pos_, 4, "true") == 0) {
            pos_ += 4;
            Json j;
            j.type = Json::BOOL;
            j.b = true;
            return j;
        }
        if (s_.compare(pos_, 5, "false") == 0) {
            pos_ += 5;
            Json j;
            j.type = Json::BOOL;
            j.b = false;
            return j;
        }
        throw std::runtime_error("JSON: bad literal");
    }
    Json parseNull() {
        if (s_.compare(pos_, 4, "null") != 0) throw std::runtime_error("JSON: bad literal");
        pos_ += 4;
        return Json{};
    }
    Json parseNumber() {
        size_t start = pos_;
        if (peek() == '-' || peek() == '+') ++pos_;
        while (pos_ < s_.size()) {
            char ch = s_[pos_];
            if (std::isxdigit(static_cast<unsigned char>(ch)) || ch == '.' || ch == 'e' ||
                ch == 'E' || ch == '+' || ch == '-')
                ++pos_;
            else
                break;
        }
        Json j;
        j.type = Json::NUM;
        j.num = std::stod(s_.substr(start, pos_ - start));
        return j;
    }
};

std::vector<double> jsonNumberList(const Json* j) {
    std::vector<double> out;
    if (!j || j->type != Json::ARR) return out;
    for (const Json& v : j->arr) out.push_back(v.asNum());
    return out;
}

void applyJsonScalar(Config& cfg, const std::string& key, const Json& j) {
    std::string k = normalizeKey(key);
    if (k == "l" || k == "length" || k == "domain_length" || k == "lx") cfg.L = j.asNum(cfg.L);
    else if (k == "n" || k == "n_cells" || k == "n_points" || k == "n_grid" ||
             k == "grid_points" || k == "cells")
        cfg.N = static_cast<int>(j.asNum(cfg.N));
    else if (k == "d" || k == "diffusivity" || k == "diffusion" ||
             k == "diffusion_coefficient")
        cfg.D = j.asNum(cfg.D);
    else if (k == "c_initial" || k == "initial_concentration" || k == "c0" ||
             k == "initial_c")
        cfg.c_initial = j.asNum(cfg.c_initial);
    else if (k == "dt" || k == "time_step" || k == "timestep") cfg.dt = j.asNum(cfg.dt);
    else if (k == "cfl" || k == "courant") cfg.cfl = j.asNum(cfg.cfl);
    else if (k == "dt_max" || k == "max_dt") cfg.dt_max = j.asNum(cfg.dt_max);
    else if (k == "scheme" || k == "integrator") cfg.scheme = j.asString(cfg.scheme);
    else if (k == "advection" || k == "adv" || k == "advection_scheme")
        cfg.advection = j.asString(cfg.advection);
    else if (k == "pe_limit" || k == "peclet_limit") cfg.pe_limit = j.asNum(cfg.pe_limit);
    else if (k == "sample_dt" || k == "output_dt" || k == "sample_interval" ||
             k == "output_interval")
        cfg.sample_dt = j.asNum(cfg.sample_dt);
    else if (k == "sample_times" || k == "samples" || k == "output_times")
        cfg.sample_times = jsonNumberList(&j);
    else if (k == "probes" || k == "probe_positions" || k == "probe_x")
        cfg.probes = jsonNumberList(&j);
    else if (k == "out_dir" || k == "output_dir" || k == "outdir" || k == "output")
        cfg.out_dir = j.asString(cfg.out_dir);
    else if (k == "probes_file" || k == "probe_file") cfg.probes_file = j.asString(cfg.probes_file);
    else if (k == "mass_file" || k == "mass_csv") cfg.mass_file = j.asString(cfg.mass_file);
    else if (k == "summary_file" || k == "summary_json")
        cfg.summary_file = j.asString(cfg.summary_file);
    else if (k == "profile_file" || k == "profile_csv")
        cfg.profile_file = j.asString(cfg.profile_file);
    else if (k == "write_profile" || k == "profile") cfg.write_profile = j.asBool(cfg.write_profile);
    else if (k == "profile_dt") cfg.profile_dt = j.asNum(cfg.profile_dt);
    else if (k == "precision" || k == "csv_precision")
        cfg.csv_precision = static_cast<int>(j.asNum(cfg.csv_precision));
    else if (k == "verbose" || k == "verbosity") cfg.verbose = static_cast<int>(j.asNum(cfg.verbose));
    else if (k == "sample_endpoints") cfg.sample_endpoints = j.asBool(cfg.sample_endpoints);
}

}  // namespace

std::vector<double> parseDoubleList(const std::string& s) {
    std::vector<double> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        std::string t = trim(item);
        if (t.empty()) continue;
        out.push_back(parseDouble(t, "list element"));
    }
    return out;
}

double Config::t_end() const {
    double T = 0.0;
    for (const Phase& p : phases) T = std::max(T, p.t1);
    return T;
}

Config Config::parseKeyValue(const std::string& text) {
    Config cfg = Config::canonical();  // start from defaults, file overrides
    // But a config file should define its own schedule; clear canonical phases
    // only if the file actually contains phase lines (handled below via flag).
    cfg.phases.clear();
    cfg.probes.clear();
    cfg.sample_times.clear();

    std::istringstream in(text);
    std::string line;
    int lineno = 0;
    while (std::getline(in, line)) {
        ++lineno;
        std::string t = trim(stripInlineComment(line));
        if (t.empty()) continue;
        if (t[0] == '#' || t[0] == ';') continue;
        if (t.size() >= 2 && t[0] == '/' && t[1] == '/') continue;
        if (t[0] == '[') {
            // Section headers are accepted but carry no settings in this format.
            continue;
        }
        size_t eq = t.find('=');
        if (eq == std::string::npos)
            throw std::runtime_error("config line " + std::to_string(lineno) +
                                     " has no '=': " + line);
        std::string key = trim(t.substr(0, eq));
        std::string val = trim(t.substr(eq + 1));
        try {
            applyScalar(cfg, key, val);
        } catch (const std::exception& e) {
            throw std::runtime_error("line " + std::to_string(lineno) + ": " + e.what());
        }
    }
    if (cfg.phases.empty())
        throw std::runtime_error("config defines no phases (expected repeated 'phase = ...')");
    return cfg;
}

Config Config::parseJson(const std::string& text) {
    Json root = JsonParser(text).parse();
    if (root.type != Json::OBJ) throw std::runtime_error("JSON config must be an object");
    Config cfg = Config::canonical();
    cfg.phases.clear();
    cfg.probes.clear();
    cfg.sample_times.clear();

    for (const auto& [key, val] : root.obj) applyJsonScalar(cfg, key, val);

    if (const Json* ph = root.find("phases")) {
        if (ph->type != Json::ARR) throw std::runtime_error("JSON 'phases' must be an array");
        int idx = 0;
        for (const Json& pj : ph->arr) {
            ++idx;
            if (pj.type != Json::OBJ)
                throw std::runtime_error("phase #" + std::to_string(idx) + " must be an object");
            Phase p;
            auto num = [&](const char* a, const char* b, double def) -> double {
                const Json* j = pj.find(a);
                if (!j) j = pj.find(b);
                return j ? j->asNum(def) : def;
            };
            p.t0 = num("t0", "start", 0.0);
            p.t1 = num("t1", "end", 0.0);
            p.u = num("u", "velocity", 0.0);
            p.c_in = num("c_in", "inlet_concentration", 0.0);
            if (const Json* nm = pj.find("name")) p.name = nm->asString("");
            if (const Json* zb = pj.find("zero_bc")) p.zero_bc = zb->asString("noflux");
            if (p.t1 <= p.t0)
                throw std::runtime_error("phase #" + std::to_string(idx) + " has t1 <= t0");
            cfg.phases.push_back(p);
        }
    }
    if (cfg.phases.empty()) throw std::runtime_error("JSON config defines no phases");
    return cfg;
}

Config Config::load(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot open config file: " + path);
    std::ostringstream ss;
    ss << f.rdbuf();
    std::string text = ss.str();
    Config cfg;
    bool isJson = false;
    for (char ch : text) {
        if (std::isspace(static_cast<unsigned char>(ch))) continue;
        isJson = (ch == '{');
        break;
    }
    cfg = isJson ? Config::parseJson(text) : Config::parseKeyValue(text);
    cfg.config_path = path;
    return cfg;
}

Config Config::canonical() {
    Config c;
    c.L = 1.0;
    c.N = 800;
    c.D = 2.0e-4;
    c.c_initial = 0.0;
    c.dt = 0.02;
    c.cfl = 0.25;
    c.dt_max = 0.05;
    c.scheme = "cn";
    c.phases = {
        {"forward", 0.0, 25.0, +0.02, 1.0, "noflux"},
        {"still", 25.0, 35.0, 0.0, 1.0, "noflux"},
        {"reverse", 35.0, 60.0, -0.02, 0.5, "noflux"},
    };
    c.probes = {0.02, 0.5, 0.98};
    c.sample_dt = 5.0;
    c.sample_endpoints = true;
    c.out_dir = "run_output";
    return c;
}

}  // namespace advec
