#pragma once
#include "odw2d_common.hpp"
#include <unordered_set>

namespace reactor_gpu {
using namespace odw2d;

// All reactors share one mechanism, one time axis and one source model.
// IDs stay on the host and preserve input order for every output sample.
struct Settings {
    SimConfig gas;
    std::string output = "reactor_gpu.csv", conditions;
    std::vector<std::string> ids;
    std::vector<InflowValues> inputs;
    std::vector<double> fractions; // packed row-major, converted from X to Y once on CUDA
    bool named_columns = false, mole_input = false;
    double dt = 1.e-9, rise = 400.;
    int sample = 10, batch = 64, end_step = 0;
    bool summary = false, separate_tv = false, rates = false, rate_pairs = false;

    Settings(int argc, char** argv) {
        gas.T1 = 1500;
        gas.Ma1 = 0;
        gas.theta_deg = 0;
        gas.is_neq = false;
        gas.t_end = 2.5e-5;
        bool explicit_state = false;
        for (int i = 1; i < argc; ++i) {
            const std::string key = argv[i];
            if (++i == argc || !*argv[i] || std::string(argv[i]).rfind("--", 0) == 0)
                throw std::invalid_argument("missing value for " + key);
            const std::string value = argv[i];
            auto count = [&] { return reliability::Options::interval(key, value); };
            if (key == "--conditions_csv") conditions = value;
            else if (key == "--species_columns") {
                if (value != "ordered" && value != "named")
                    throw std::invalid_argument("--species_columns expects ordered or named");
                named_columns = value == "named";
            }
            else if (key == "--out") output = value;
            else if (key == "--sample_every") sample = count();
            else if (key == "--batch_steps") batch = count();
            else if (key == "--max_steps") gas.max_steps = value == "0" ? 0 : count();
            else if (key == "--dt") dt = SimConfig::finite_number(key, value);
            else if (key == "--ignition_dT") rise = SimConfig::finite_number(key, value);
            else if (key == "--summary_only" || key == "--rates" || key == "--rate_pairs") {
                if (value != "0" && value != "1") throw std::invalid_argument(key + " expects 0 or 1");
                if (key == "--rates") rates = value == "1";
                else if (key == "--rate_pairs") rate_pairs = value == "1";
                else summary = value == "1";
            } else {
                const bool state = key == "--T1" || key == "--Tv1" || key == "--p1" || key == "--phi";
                const bool shared = state || key == "--mode" || key == "--tend" || key == "--chem" ||
                                    key == "--vt_only" || key == "--inflow_Y" || key == "--inflow_mix" ||
                                    key == "--perf_json" ||
                                    key == "--dry_run" || key == "--init_only" || key == "--device" ||
                                    key == "--chem_max_substeps" || key == "--chem_strict" ||
                                    key == "--chem_preview_dt";
                if (!shared || !gas.parse_shared(key, value)) throw std::invalid_argument("unsupported " + key);
                explicit_state |= state;
            }
        }
        if (!(dt > 1.e-18 && gas.t_end > 1.e-18 && rise > 0))
            throw std::invalid_argument("invalid --dt, --tend or --ignition_dT");
        const double steps = gas.t_end / dt;
        if (steps > INT_MAX-1.) throw std::invalid_argument("too many steps, increase --dt");
        end_step = std::max(1, int(std::ceil(steps - 4*std::numeric_limits<double>::epsilon()*steps)));
        if (!conditions.empty()) {
            if (explicit_state)
                throw std::invalid_argument("--conditions_csv replaces --p1, --T1, --Tv1 and --phi");
            gas.run.inputs.push_back(conditions);
            read_conditions();
        } else {
            if (named_columns) throw std::invalid_argument("--species_columns named requires --conditions_csv");
            gas.validate_inflow();
            ids.emplace_back("single");
            inputs.push_back(base_inflow(gas));
        }
        if (separate_tv && !gas.is_neq)
            throw std::invalid_argument("Tv_K column requires --mode neq");
        if (rates && (!gas.reactions() || NR == 0))
            throw std::invalid_argument("--rates requires enabled reactions and a reacting mechanism");
        if (rate_pairs && !rates)
            throw std::invalid_argument("--rate_pairs requires --rates 1");
        gas.run.validate();
        gas.run.separate_output(output);
    }

    static std::vector<std::string> fields(const std::string& line) {
        std::vector<std::string> parts;
        for (size_t i = 0;;) {
            const size_t j = line.find(',', i);
            const std::string field = line.substr(i, j-i);
            const auto first = field.find_first_not_of(" \t\r");
            if (first == std::string::npos) throw std::invalid_argument("empty field");
            parts.push_back(field.substr(first, field.find_last_not_of(" \t\r")-first+1));
            if (j == std::string::npos) return parts;
            i = j+1;
        }
    }

    void read_conditions() {
        std::ifstream in(conditions);
        std::string line;
        if (!std::getline(in, line)) throw std::invalid_argument("cannot read conditions CSV " + conditions);
        if (line.compare(0, 3, "\xef\xbb\xbf") == 0) line.erase(0, 3);
        const auto header = fields(line);
        std::vector<std::string> expected{"id", "p_Pa", "T_K"};
        const size_t column = header.size() > 3 && header[3] == "Tv_K" ? 4 : 3;
        const bool composition = header.size() > column && MixtureSpec::key(header[column]);
        const bool use_phi = ODW_USE_REDUCED_H2_SOLVER && !composition && !gas.inflow.mix.basis;
        if (gas.inflow.mix.basis && (composition || (header.size() > 3 && header[3] == "phi")))
            throw std::invalid_argument("--inflow_mix replaces CSV phi and species columns");
        if (named_columns && !composition)
            throw std::invalid_argument("--species_columns named needs X_ or Y_ columns");
        if (use_phi) expected.emplace_back("phi");
        const size_t tv_column = expected.size();
        if (header.size() > tv_column && header[tv_column] == "Tv_K") {
            separate_tv = true;
            expected.emplace_back("Tv_K");
        }
        const size_t first_species = expected.size();
        MixtureColumns species;
        if (composition) {
#ifdef ODW_CUSTOM_MECH
            if (!gas.inflow.mass_fractions.empty())
                throw std::invalid_argument("per-row species columns replace --inflow_Y");
#endif
            if (!std::equal(expected.begin(), expected.end(), header.begin()))
                throw std::invalid_argument("expected id,p_Pa,T_K[,Tv_K] before species columns");
            species.parse(header, first_species, !named_columns, "conditions CSV");
            mole_input = species.basis == 'X';
        } else if (header != expected)
            throw std::invalid_argument(use_phi ?
                "expected id,p_Pa,T_K,phi[,Tv_K]" : "expected id,p_Pa,T_K[,Tv_K]");
        std::unordered_set<std::string> seen;
        size_t number = 1;
        while (std::getline(in, line)) {
            ++number;
            if (line.find_first_not_of(" \t\r") == std::string::npos) continue;
            try {
                const auto row = fields(line);
                if (row.size() != header.size()) throw std::invalid_argument("wrong column count");
                const auto& id = row.front();
                if (id.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-")
                        != std::string::npos || id.front() == '-' || !seen.insert(id).second)
                    throw std::invalid_argument("invalid or duplicate id " + id);
                auto read = [&](size_t k) { return SimConfig::finite_number(header[k], row[k]); };
                InflowValues q{read(1), read(2), 0., use_phi ? read(3) : 1.};
                if (separate_tv) q.Tv = read(tv_column);
                if (composition) species.append(fractions, header, first_species, read);
                if (!(q.p > 0 && q.T >= 100 && q.T <= 30000 && q.phi >= 0) ||
                    (separate_tv && !(q.Tv >= 100 && q.Tv <= 30000)))
                    throw std::invalid_argument("invalid pressure, temperature or equivalence ratio");
                if (ids.size() >= size_t(INT_MAX)) throw std::invalid_argument("too many conditions");
                ids.push_back(id);
                inputs.push_back(q);
            } catch (const std::exception& e) {
                throw std::invalid_argument("conditions CSV line " + std::to_string(number) + ": " + e.what());
            }
        }
        if (in.bad() || ids.empty()) throw std::invalid_argument("unreadable or empty conditions CSV");
    }
};
} // namespace reactor_gpu
