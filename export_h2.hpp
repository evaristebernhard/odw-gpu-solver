#pragma once
#include "mech_data.cuh"
#include <iomanip>
#include <ostream>

#ifndef ODW_CUSTOM_MECH
namespace odw2d {
// Export the same equilibrium rates and NASA7 data used to compute Kc.
// The optional vibration fields are read by mech_gen.py and the reference test.
// They do not change Cantera's energy model or encode the two-temperature rates.
inline void export_h2_yaml(std::ostream& out) {
    static_assert(NS == 9 && NR == 19);
    const auto mp = build_default_wu_case1_mech();
    const char* comp[NS] = {"H: 2", "H: 1", "O: 2", "O: 1", "H: 1, O: 1", "H: 2, O: 1",
                            "H: 1, O: 2", "H: 2, O: 2", "N: 2"};
    out << std::setprecision(17)
        << "# ODW built-in equilibrium mechanism. No V-T or two-temperature rate corrections.\n"
           "units: {length: m, quantity: kmol, time: s, activation-energy: K}\n"
           "elements:\n"
           "- {symbol: H, atomic-weight: 1.00794}\n"
           "- {symbol: O, atomic-weight: 15.9994}\n"
           "- {symbol: N, atomic-weight: 14.0067}\n"
           "phases:\n"
           "- name: gas\n"
           "  thermo: ideal-gas\n"
           "  elements: [H, O, N]\n"
           "  species: [";
    for (int i = 0; i < NS; ++i) out << (i ? ", " : "") << SPECIES_NAMES[i];
    out << "]\n  kinetics: gas\n  reactions: all\nspecies:\n";
    auto list = [&](const double* values, int n) {
        out << '[';
        for (int i = 0; i < n; ++i) out << (i ? ", " : "") << values[i];
        out << "]\n";
    };
    for (int i = 0; i < NS; ++i) {
        const auto& s = mp.sp[i];
        out << "- name: " << SPECIES_NAMES[i] << "\n  composition: {" << comp[i] << "}\n"
            << "  vibrational-temperatures: ";
        list(s.theta_v, s.n_modes);
        out << "  vibrational-degeneracies: ";
        list(s.g_v, s.n_modes);
        out << "  thermo:\n    model: NASA7\n    reference-pressure: " << P_ATM
            << "\n    temperature-ranges: [200, " << s.T_mid << ", 6000]\n    data:\n    - ";
        list(s.nasa_lo, 7);
        out << "    - ";
        list(s.nasa_hi, 7);
    }
    auto side = [&](int n, const int* ids, const int* nu, bool third) {
        for (int j = 0; j < n; ++j) {
            if (j) out << " + ";
            if (nu[j] != 1) out << nu[j] << ' ';
            out << SPECIES_NAMES[ids[j]];
        }
        if (third) out << " + M";
    };
    out << "reactions:\n";
    for (const auto& r : mp.rx) {
        out << "- equation: ";
        side(r.lhs_count, r.lhs_sp, r.lhs_nu, r.third);
        out << (r.reversible ? " <=> " : " => ");
        side(r.rhs_count, r.rhs_sp, r.rhs_nu, r.third);
        out << "\n  rate-constant: {A: " << r.A << ", b: " << r.beta << ", Ea: " << r.Ta << "}\n";
        if (!r.third) continue;
        out << "  type: three-body\n  efficiencies: {";
        bool first = true;
        for (int i = 0; i < NS; ++i)
            if (r.eff[i] != 1.) {
                out << (first ? "" : ", ") << SPECIES_NAMES[i] << ": " << r.eff[i];
                first = false;
            }
        out << "}\n";
    }
}
} // namespace odw2d
#endif
