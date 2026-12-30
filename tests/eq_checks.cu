// Temperature recovery and sound speed at a single cell. No time stepping.
#include "../chem_step_v4.cuh"
#include "../flux_hllc_fast.cuh"
#include "../diffusion_fick.cuh"
#ifdef __CUDACC__
#include <cuda_runtime.h>
#endif
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace odw2d;

struct Test {
    double u[NVAR]{};
    double temperature, hint, pressure, sound;
    int mixture;
};

struct Result {
    double temperature, pressure, sound, diffusion, vibrational, transport_sound;
    float flux_p, flux_a, chemistry, transport;
};

// Generate conserved energy independently of the Newton iteration. Include a
// species with non-unit oscillator degeneracy and one with no internal modes.
Test make_test(const MechParams& mp, int mix, double T, double hint) {
    Test test{};
    double y[NS]{};
    if (mix == 0) {
        y[0] = .03;
        y[2] = .23;
        y[8] = .74;
    } else y[mix] = 1.;
    constexpr double rho = 1.125, vx = 173., vy = -38.;
    double R = 0, e = 0, cv = 0;
    for (int i = 0; i < NS; ++i) {
        test.u[i] = rho * y[i];
        const auto& sp = mp.sp[i];
        R += y[i] * sp.R;
        e += y[i] * (sp.hf0 + sp.cv_tr * T);
        cv += y[i] * sp.cv_tr;
        for (int m = 0; m < sp.n_modes; ++m) {
            const double x = sp.theta_v[m] / T;
            const double factor = y[i] * sp.R * sp.g_v[m];
            const double inv = 1 / std::expm1(x);
            e += factor * sp.theta_v[m] * inv;
            test.u[IDX_RHOEV] += rho * factor * sp.theta_v[m] * inv;
            cv += factor * x * x * inv * (1. + inv);
        }
    }
    test.u[IDX_RHOU] = rho * vx;
    test.u[IDX_RHOV] = rho * vy;
    test.u[IDX_RHOE] = rho * (e + .5 * (vx * vx + vy * vy));
    test.temperature = T;
    test.hint = hint;
    test.pressure = rho * R * T;
    test.sound = std::sqrt((1 + R / cv) * R * T);
    test.mixture = mix;
    return test;
}

ODW_HD Result calculate(const MechParams& mp, const Test& test) {
    Result r{};
    double rho, y[NS], u, v, tv = test.hint;
    r.temperature = test.hint;
    conserved_to_primitive(mp, test.u, false, rho, y, u, v, r.pressure, r.temperature, tv, r.sound);
    double temp, gas, capacity;
    transport_properties(mp, test.u, 1, 0, false, rho, u, v, test.hint, temp, gas, capacity);
    r.transport_sound = sqrt((1 + gas / capacity) * gas * temp);
    fast_cell_Y_T(mp, test.u, test.hint, false, y, r.diffusion, tv);
    fast_cell_Y_T(mp, test.u, test.hint, true, y, temp, r.vibrational);
    float q[NVAR], yf[NS], rf, uf, vf, p, hint;
    for (int j = 0; j < NVAR; ++j) q[j] = float(test.u[j]);
    hllc_state_f32(mp, q, false, rf, yf, uf, vf, r.flux_p, r.flux_a);
    fast_thermo_chem_f32(mp, test.u, false, rf, p, r.chemistry, hint, float(test.hint));
    float cv = 0, hf = 0;
    for (int i = 0; i < NS; ++i) {
        cv += q[i] * float(mp.sp[i].cv_tr) / rf;
        hf += q[i] * float(mp.sp[i].hf0) / rf;
    }
    float e = q[IDX_RHOE] / rf - .5f * (uf * uf + vf * vf);
    r.transport = solve_T_eq_f32(&mp, q, 1.f/rf, cv, hf, e, float(test.hint));
    return r;
}

#ifdef __CUDACC__
__global__ void check_kernel(const MechParams* mp, const Test* tests, Result* results, int n) {
    int i = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) results[i] = calculate(*mp, tests[i]);
}
static void check(cudaError_t error) {
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
#endif

int main() {
    const auto mp = build_default_wu_case1_mech();
    std::vector<Test> tests;
    for (int mix : {0, 1, 5, 7, 8})
        for (double t : {100., 120., 195., 300., 375., 380., 400., 900., 1400., 2700., 9000., 26000., 30000.})
            for (double hint : {0., 100., 300., 720., 15000., 30000.})
                tests.push_back(make_test(mp, mix, t, hint));
    std::vector<Result> results(tests.size());
#ifdef __CUDACC__
    MechParams* mech;
    Test* input;
    Result* output;
    check(cudaMalloc(&mech, sizeof(mp)));
    check(cudaMalloc(&input, tests.size() * sizeof(Test)));
    check(cudaMalloc(&output, tests.size() * sizeof(Result)));
    check(cudaMemcpy(mech, &mp, sizeof(mp), cudaMemcpyHostToDevice));
    check(cudaMemcpy(input, tests.data(), tests.size() * sizeof(Test), cudaMemcpyHostToDevice));
    check_kernel<<<(tests.size()+63)/64, 64>>>(mech, input, output, int(tests.size()));
    check(cudaGetLastError());
    check(cudaMemcpy(results.data(), output, results.size() * sizeof(Result), cudaMemcpyDeviceToHost));
    check(cudaFree(output));
    check(cudaFree(input));
    check(cudaFree(mech));
#else
    for (size_t i = 0; i < tests.size(); ++i) results[i] = calculate(mp, tests[i]);
#endif
    int errors = 0;
    double max64 = 0., max32 = 0.;
    for (size_t i = 0; i < tests.size(); ++i) {
        const auto& t = tests[i];
        const auto& r = results[i];
        auto compare = [&](const char* field, double value, double truth, bool single) {
            const double err = std::abs(value / truth - 1.);
            double& worst = single ? max32 : max64;
            worst = std::max(worst, err);
            if (!(err < (single ? 8.e-5 : 2.e-10))) {
                if (++errors < 6)
                    std::cerr << field << " mix=" << t.mixture << " T=" << t.temperature << " hint=" << t.hint
                              << " got=" << value << " expected=" << truth << '\n';
            }
        };
        compare("temperature", r.temperature, t.temperature, false);
        compare("pressure", r.pressure, t.pressure, false);
        compare("sound", r.sound, t.sound, false);
        compare("transport sound", r.transport_sound, t.sound, false);
        compare("EQ diffusion", r.diffusion, t.temperature, false);
        compare("NEQ diffusion Tv", r.vibrational, t.temperature, false);
        compare("flux pressure", r.flux_p, t.pressure, true);
        compare("flux sound", r.flux_a, t.sound, true);
        compare("chemistry", r.chemistry, t.temperature, true);
        compare("transport", r.transport, t.temperature, true);
        if (!t.mixture && t.temperature == 1400 && t.hint == 300)
            std::cout << "EQ target=1400 hint=300 transport=" << r.transport << '\n';
    }
    std::cout << "EQ states=" << tests.size() << " max_relative_fp64=" << max64
              << " max_relative_fp32=" << max32 << " failed=" << errors << '\n';
    return errors ? 1 : 0;
}
