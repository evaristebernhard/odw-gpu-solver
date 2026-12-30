#include "../checkpoint_format.hpp"
#include <algorithm>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>

namespace {
using restart::Clock;
using restart::Header;
using std::string;
using std::runtime_error;

struct Options {
    string path, other;
    bool json = false, header_only = false;
    double atol = 0, rtol = 0, time_atol = 0;
    bool compare() const { return !other.empty(); }
};

void usage() {
    std::cout <<
        "Usage: odw_inspect FILE [--json] [--header-only]\n"
        "       odw_inspect FILE --compare OTHER [--json] [--atol X] [--rtol X] [--time-atol S]\n"
        "Scan both records and check the stored checksum. --header-only skips all field data.\n"
        "Compare compatible current states at the same step. By default all tolerances are zero.\n"
        "Exit 0 on success, 1 on invalid or incompatible inputs, 2 on differences outside tolerance.\n";
}

Options parse(int argc, char** argv) {
    Options o;
    bool tolerance = false;
    for (int i = 1; i < argc; ++i) {
        const string arg = argv[i];
        auto next = [&]() -> string {
            if (++i >= argc || !argv[i][0]) throw runtime_error("missing value for " + arg);
            return argv[i];
        };
        if (arg == "--json") o.json = true;
        else if (arg == "--header-only") o.header_only = true;
        else if (arg == "--compare" && !o.compare()) o.other = next();
        else if (arg == "--atol" || arg == "--rtol" || arg == "--time-atol") {
            const auto value = next();
            size_t pos = 0;
            double x;
            try { x = std::stod(value, &pos); }
            catch (const std::exception&) { throw runtime_error("invalid " + arg); }
            if (pos != value.size() || !std::isfinite(x) || x < 0) throw runtime_error("invalid " + arg);
            (arg == "--atol" ? o.atol : arg == "--rtol" ? o.rtol : o.time_atol) = x;
            tolerance = true;
        } else if (o.path.empty() && !arg.empty() && arg.front() != '-') o.path = arg;
        else throw runtime_error("unexpected argument " + arg);
    }
    if (o.path.empty()) throw runtime_error("missing checkpoint filename");
    if (!o.compare() && tolerance) throw runtime_error("tolerances require --compare");
    if (o.header_only && o.compare()) throw runtime_error("--header-only cannot compare fields");
    return o;
}

string hex64(uint64_t x) {
    std::ostringstream s;
    s << std::hex << std::setfill('0') << std::setw(16) << x;
    return s.str();
}

string field_name(const Header& h, uint64_t i) {
    if (i < h.species) return "rhoY[" + std::to_string(i) + "]";
    i -= h.species;
    static const char* momentum[] = {"rho_u", "rho_v", "rho_w"};
    if (h.dimension == 3 && i == h.dimension+4) return "rho_k";
    if (h.dimension == 3 && i == h.dimension+5) return "rho_omega";
    static const char* rest[] = {"rho_E", "rho_Ev", "temperature_hint_K", "peak_pressure_Pa", "k", "omega"};
    return i < h.dimension ? momentum[i] : rest[i-h.dimension];
}

struct Reader {
    string path;
    std::ifstream in;
    Header h;
    restart::Checksum hash;
    Clock current, previous;
    uint64_t checksum = 0;

    [[noreturn]] void error(const string& what) const { throw runtime_error(path + ": " + what); }
    void bytes(void* p, size_t n) {
        if (!in.read(static_cast<char*>(p), n)) error("truncated checkpoint or I/O failure");
        hash.add(p, n);
    }

    explicit Reader(const string& file, const Header* expected = nullptr)
        : path(file), in(path, std::ios::binary | std::ios::ate) {
        if (!in) error("cannot open checkpoint");
        const auto size = in.tellg();
        if (size < 0 || !in.seekg(0)) error("cannot determine checkpoint size");
        if (expected) h = *expected;
        h.visit([&](auto& field, const char* name) {
            const auto value = field;
            bytes(&field, sizeof(field));
            if (expected && value != field) error(string("incompatible checkpoint ") + name);
        });
        const auto required = h.file_bytes();
        if (uint64_t(size) < required) error("truncated checkpoint payload");
        if (uint64_t(size) > required) error("unexpected trailing checkpoint data");
    }

    void clock(Clock& c) {
        bytes(&c.time, sizeof(c.time));
        bytes(&c.step, sizeof(c.step));
        bytes(&c.wall, sizeof(c.wall));
        c.check();
    }
    void skip_record() {
        if (!in.seekg(std::streamoff(h.count()*sizeof(double)), std::ios::cur))
            error("failed to skip checkpoint payload");
    }
    void finish(bool verify) {
        current.check_previous(previous);
        if (!in.read(reinterpret_cast<char*>(&checksum), sizeof(checksum))) error("missing checksum");
        if (verify && hash.value != checksum) error("checksum mismatch");
        if (in.peek() != EOF) error("unexpected trailing checkpoint data");
    }
};

struct Stats {
    double lo = std::numeric_limits<double>::max(), hi = -std::numeric_limits<double>::max();
    long double max_abs = 0, max_rel = 0;
    uint64_t max_cell = 0, outside = 0;

    void observe(double x) {
        lo = std::min(lo, x);
        hi = std::max(hi, x);
    }
    void compare(double x, double y, uint64_t cell, const Options& o) {
        const long double delta = std::abs(static_cast<long double>(x) - y);
        if (!std::isfinite(delta)) throw runtime_error("difference exceeds numeric range");
        const long double scale = std::max(std::abs(x), std::abs(y));
        if (delta > max_abs) {
            max_abs = delta;
            max_cell = cell;
        }
        if (scale) max_rel = std::max(max_rel, delta/scale);
        if (delta > o.atol + o.rtol*scale) ++outside;
    }
};

struct Report {
    std::vector<Stats> stats[2];
    bool step_ok = true, time_ok = true, wall_ok = true;
    uint64_t outside = 0;
    bool matched() const { return step_ok && time_ok && wall_ok && !outside; }
};

Report scan(Reader& a, Reader* b, const Options& o) {
    Report r;
    const auto& h = a.h;
    if (o.header_only) {
        a.clock(a.current);
        a.skip_record();
        a.clock(a.previous);
        a.skip_record();
        a.finish(false);
        return r;
    }
    // Field summaries scale with species count, never with the number of cells.
    // Bound the report size even for malformed headers in sparse files.
    if (h.species > 65536) a.error("too many species to report, use --header-only");
    constexpr size_t block = 32768;
    std::vector<double> left(block), right(b ? block : 0);
    for (bool previous : {false, true}) {
        a.clock(previous ? a.previous : a.current);
        if (b) b->clock(previous ? b->previous : b->current);
        for (int grid : {0, 1}) {
            const uint64_t n = grid ? h.foreground() : h.background();
            if (!n) continue;
            auto& stats = r.stats[grid];
            if (!previous) stats.resize(h.width());
            const uint64_t length = n*h.width();
            for (uint64_t base = 0; base < length; base += block) {
                const size_t size = std::min<uint64_t>(block, length-base);
                a.bytes(left.data(), sizeof(double)*size);
                if (b) b->bytes(right.data(), sizeof(double)*size);
                for (size_t i = 0; i < size; ++i) {
                    const bool bad = !std::isfinite(left[i]) || (b && !std::isfinite(right[i]));
                    if (previous && !bad) continue;
                    const auto ix = restart::decode(h, n, base+i);
                    if (bad)
                        (std::isfinite(left[i]) ? *b : a).error(
                            string("non-finite ") + (previous ? "previous " : "current ") +
                            (grid ? "fg " : "bg ") + field_name(h, ix.field) + " cell=" + std::to_string(ix.cell));
                    auto& s = stats[ix.field];
                    s.observe(left[i]);
                    if (b) s.compare(left[i], right[i], ix.cell, o);
                }
            }
        }
    }
    a.finish(true);
    if (b) {
        b->finish(true);
        r.step_ok = a.current.step == b->current.step;
        r.time_ok = std::abs(a.current.time - b->current.time) <= o.time_atol;
        Stats wall;
        if (h.dimension == 2) wall.compare(a.current.wall, b->current.wall, 0, o);
        r.wall_ok = !wall.outside;
        for (const auto& grid : r.stats) for (const auto& field : grid) r.outside += field.outside;
    }
    return r;
}

void print(const Reader& a, const Reader* b, const Report& r, const Options& o) {
    const auto& h = a.h;
    auto& out = std::cout;
    out << std::setprecision(17) << std::boolalpha;
    auto clock = [&](const char* name, const Clock& c) {
        if (o.json) {
            out << ",\"" << name << "\":{\"step\":" << c.step << ",\"time_s\":" << c.time;
            if (h.dimension == 2) out << ",\"wall_m\":" << c.wall;
            out << "}";
        } else {
            out << name << " step=" << c.step << " time_s=" << c.time;
            if (h.dimension == 2) out << " wall_m=" << c.wall;
            out << '\n';
        }
    };
    if (o.json)
        out << "{\"version\":" << h.version << ",\"dimension\":" << h.dimension << ",\"species\":" << h.species
            << ",\"mode\":\"" << (h.neq ? "neq" : "eq") << "\",\"turb\":" << h.turb
            << ",\"nx\":" << h.nx << ",\"ny\":" << h.ny << ",\"fx\":" << h.fx << ",\"fy\":" << h.fy
            << ",\"background_cells\":" << h.background() << ",\"foreground_cells\":" << h.foreground()
            << ",\"bytes\":" << h.file_bytes() << ",\"verified\":" << !o.header_only
            << ",\"checksum\":\"" << hex64(a.checksum) << "\"";
    else
        out << "ODWRST v" << h.version << ' ' << h.dimension << "D " << (h.neq ? "neq" : "eq")
            << " species=" << h.species << " turb=" << h.turb << " bg=" << h.nx << 'x' << h.ny
            << " fg=" << h.fx << 'x' << h.fy << " bytes=" << h.file_bytes()
            << " checksum=" << hex64(a.checksum) << (o.header_only ? " (unchecked)\n" : " (verified)\n");
    clock("current", a.current);
    clock("previous", a.previous);
    auto fingerprint = [&](const char* name, uint64_t value) {
        if (o.json) out << ",\"" << name << "\":\"" << hex64(value) << "\"";
        else out << name << '=' << hex64(value) << ' ';
    };
    fingerprint("mesh", h.mesh);
    fingerprint("mechanism", h.mechanism);
    fingerprint("inflow", h.inflow);
    fingerprint("model", h.model);
    fingerprint("boundary", h.boundary);
    if (!o.json) out << '\n';
    if (b) {
        clock("other_current", b->current);
        fingerprint("other_checksum", b->checksum);
        if (o.json)
            out << ",\"matched\":" << r.matched() << ",\"step_ok\":" << r.step_ok
                << ",\"time_ok\":" << r.time_ok << ",\"wall_ok\":" << r.wall_ok
                << ",\"outside\":" << r.outside << ",\"atol\":" << o.atol
                << ",\"rtol\":" << o.rtol << ",\"time_atol_s\":" << o.time_atol;
        else
            out << "matched=" << r.matched() << " step_ok=" << r.step_ok << " time_ok=" << r.time_ok
                << " wall_ok=" << r.wall_ok << " outside=" << r.outside << '\n';
    }
    if (o.json) out << ",\"fields\":[";
    bool first = true;
    for (int grid : {0, 1}) {
        const char* label = grid ? "fg" : "bg";
        for (size_t i = 0; i < r.stats[grid].size(); ++i) {
            const auto& s = r.stats[grid][i];
            if (o.json) {
                out << (first ? "" : ",") << "{\"grid\":\"" << label << "\",\"name\":\""
                    << field_name(h,i) << "\",\"min\":" << s.lo << ",\"max\":" << s.hi;
                if (b) out << ",\"max_abs\":" << s.max_abs << ",\"max_rel\":" << s.max_rel
                           << ",\"max_abs_cell\":" << s.max_cell << ",\"outside\":" << s.outside;
                out << '}';
            } else {
                out << label << ' ' << field_name(h, i) << " min=" << s.lo << " max=" << s.hi;
                if (b) out << " max_abs=" << s.max_abs << " max_rel=" << s.max_rel
                           << " max_abs_cell=" << s.max_cell << " outside=" << s.outside;
                out << '\n';
            }
            first = false;
        }
    }
    if (o.json) out << "]}\n";
    if (!out) throw runtime_error("output failure");
}
} // namespace

int main(int argc, char** argv) try {
    if (argc == 2 && string(argv[1]) == "--help") { usage(); return 0; }
    const auto options = parse(argc, argv);
    Reader left(options.path);
    std::unique_ptr<Reader> right;
    if (options.compare()) right = std::make_unique<Reader>(options.other, &left.h);
    const Report report = scan(left, right.get(), options);
    print(left, right.get(), report, options);
    return report.matched() ? 0 : 2;
} catch (const std::exception& e) {
    std::cerr << "odw_inspect: " << e.what() << '\n';
    return 1;
}
