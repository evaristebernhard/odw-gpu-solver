#pragma once
#include "mech_data.cuh"
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace odw2d {

// The host maps names to mechanism indices once per header or region.
// Kernels only see dense, normalized ratios in mechanism order.
struct MixtureSpec {
    char basis = 0;
    std::array<double, NS> ratios{};

    static bool key(const std::string& name) {
        return name.rfind("Y_", 0) == 0 || name.rfind("X_", 0) == 0;
    }

    static int index(const std::string& name, char& basis, const std::string& source) {
        if (!key(name)) throw std::invalid_argument(source + " expected X_ or Y_ species name, got " + name);
        if (basis && basis != name.front())
            throw std::invalid_argument(source + " cannot mix X_ and Y_ entries");
        basis = name.front();
        const auto species = name.substr(2);
        for (int s = 0; s < NS; ++s)
            if (species == SPECIES_NAMES[s]) return s;
        throw std::invalid_argument(source + " unknown species " + species);
    }

    // Caller has already checked uniqueness of the keys.
    void component(const std::string& name, double value, const std::string& source) {
        const int s = index(name, basis, source);
        if (value < 0.) throw std::invalid_argument(source + " negative fraction " + name);
        ratios[s] = value;
    }

    void parse(const std::string& text, const std::string& source) {
        if (basis) throw std::invalid_argument("duplicate " + source);
        std::array<bool, NS> seen{};
        for (size_t start = 0;;) {
            const size_t end = text.find(',', start);
            const auto pair = text.substr(start, end-start);
            const size_t equal = pair.find('=');
            if (equal == std::string::npos) throw std::invalid_argument(source + " expects X_name=value or Y_name=value");
            const auto key = pair.substr(0, equal);
            const int s = index(key, basis, source);
            if (seen[s]) throw std::invalid_argument(source + " duplicate species " + key);
            seen[s] = true;
            const auto number = pair.substr(equal+1);
            size_t used = 0;
            double value = 0.;
            try { value = std::stod(number, &used); }
            catch (const std::exception&) { throw std::invalid_argument(source + " invalid fraction " + key); }
            if (used != number.size() || !std::isfinite(value) || value < 0.)
                throw std::invalid_argument(source + " invalid fraction " + key);
            ratios[s] = value;
            if (end == std::string::npos) break;
            start = end+1;
        }
        normalize(source);
    }

    void normalize(const std::string& source) {
        double sum = 0.;
        for (double value : ratios) sum += value;
        if (!(sum > 0.) || !std::isfinite(sum))
            throw std::invalid_argument(source + " fractions require a positive finite sum");
        for (double& value : ratios) value /= sum;
    }
};

struct MixtureColumns {
    char basis = 0;
    std::vector<int> indices;

    void parse(const std::vector<std::string>& header, size_t first, bool ordered, const std::string& source) {
        std::array<bool, NS> seen{};
        if (first >= header.size()) throw std::invalid_argument(source + " missing species columns");
        for (size_t k = first; k < header.size(); ++k) {
            const int s = MixtureSpec::index(header[k], basis, source);
            if (seen[s]) throw std::invalid_argument(source + " duplicate species " + header[k]);
            seen[s] = true;
            if (ordered && (int(indices.size()) != s || header.size()-first != NS))
                throw std::invalid_argument(source + " expected all X_ or all Y_ columns in mechanism order");
            indices.push_back(s);
        }
    }

    template<class Reader>
    void append(std::vector<double>& packed, const std::vector<std::string>& header,
                size_t first, Reader read) const {
        const size_t offset = packed.size();
        packed.resize(offset+NS, 0.);
        const char* kind = basis == 'X' ? "mole" : "mass";
        for (size_t j = 0; j < indices.size(); ++j) {
            const double value = read(first+j);
            if (value < 0.) throw std::invalid_argument(std::string("negative ")+kind+" fraction "+header[first+j]);
            packed[offset+indices[j]] = value;
        }
        // Accumulate in mechanism order, independent of the input layout.
        double sum = 0.;
        for (int s = 0; s < NS; ++s) sum += packed[offset+s];
        if (!(sum > 0.) || !std::isfinite(sum))
            throw std::invalid_argument(std::string("invalid sum of ")+kind+" fractions");
        for (int s = 0; s < NS; ++s) packed[offset+s] /= sum;
    }
};

// Convert mole fractions in place. The input is normalized first so the
// weighted sum stays bounded by the largest mechanism molecular weight.
__host__ __device__ inline void mole_to_mass(const MechParams& mp, double* fractions) {
    double total = 0.;
    for (int s = 0; s < NS; ++s) {
        fractions[s] *= mp.sp[s].W;
        total += fractions[s];
    }
    for (int s = 0; s < NS; ++s) fractions[s] /= total;
}

} // namespace odw2d
