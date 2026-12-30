// 三维 CUDA 有限体积计算中的状态恢复、梯度、输运和面通量。
// 输入为设备端网格邻接表、当前 RK 阶段的守恒量及入口数据。
// 单元核恢复热力学量并计算受限梯度、输运系数和稳定步长。
// 面核按相对网格速度计算 HLLC 通量，叠加黏性项及 SST 通量。
// 输出按面面积积分的通量，后续由单元核按方向符号求和。
#pragma once
namespace odw3d::gpu {
// 单精度向量用于局部速度、面法向和三维梯度运算。
struct F3 {
    float x, y, z;
    __device__ F3 operator+(F3 b) const { return {x + b.x, y + b.y, z + b.z}; }
    __device__ F3 operator-(F3 b) const { return {x - b.x, y - b.y, z - b.z}; }
    __device__ F3 operator*(float a) const { return {x * a, y * a, z * a}; }
};
__device__ inline F3 xyz(float4 v) {
    return {v.x, v.y, v.z};
}
__device__ inline float dot(F3 a, F3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
__device__ inline F3 velocity(const Step& d, int i) {
    return {d.at(U, i), d.at(V, i), d.at(W, i)};
}
// 无滑移镜像反射全部相对速度，滑移和对称面只反射法向分量。
__device__ inline F3 reflect(F3 v, F3 n, float vy, bool noslip) {
    F3 rel = v - F3{0, vy, 0};
    return v - (noslip ? rel : n * dot(rel, n)) * 2.f;
}

// Use the same bracketed NEQ energy inversion as the CPU and chemistry kernels.
__device__ inline float vibrational_temperature(const Primitive& a, float hint) {
    float weight[NS];
    for (int s = 0; s < NS; ++s) weight[s] = float(a.q[Y0 + s]) * float(mech.sp[s].R);
    return invert_vibrational_energy(mech, weight, float(a.q[Ev]), hint, float(a.q[Temp]));
}

// One thermodynamic inversion per cell. Keep the kinetic/formation energy
// subtraction in double precision before narrowing the primitive fields.
// 先以双精度扣除动能和生成能，再将面重构所需的原始变量按分量存放。
template <bool neq> __global__ void compute_primitives_3d_kernel(const Control* ctl, bool stage) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    const Step& d = ctl->current();
    if (ctl->p.done || i >= d.n)
        return;
    Flow src = stage ? d.stage : d.base;
    double sound, tv = d.tv[i];
    Primitive a;
    float cp;
    if constexpr (neq) {
        const State& u = src.u[i];
        double rho = 0, cv = 0, R = 0, hf = 0;
#pragma unroll
        for (int s = 0; s < NS; ++s) {
            double r = u.u[s];
            rho += r;
            cv += r * mech.sp[s].cv_tr;
            R += r * mech.sp[s].R;
            hf += r * mech.sp[s].hf0;
        }
        double inv = 1. / fmax(rho, 1.e-12);
        a.q[Rho] = rho;
#pragma unroll
        for (int s = 0; s < NS; ++s)
            a.q[Y0 + s] = u.u[s] * inv;
        Vec m{u.u[IDX3_RHOU], u.u[IDX3_RHOV], u.u[IDX3_RHOW]};
        a.velocity(m * inv);
        double e = u.u[IDX3_RHOE] - 0.5 * odw3d::dot(m, m) * inv - u.u[IDX3_RHOEV] - hf;
        a.q[Temp] = fmin(30000., fmax(100., e / cv));
        a.q[P] = R * a.q[Temp];
        a.q[Ev] = u.u[IDX3_RHOEV] * inv;
        a.q[K] = src.kw[i].k * inv;
        a.q[Omega] = src.kw[i].w * inv;
        tv = mech.n_total_modes ? vibrational_temperature(a, float(tv)) : a.q[Temp];
        sound = sqrt((1. + R / cv) * a.q[P] * inv);
        cp = float((cv + R) * inv);
    } else {
        a = decode(mech, src.u[i], src.kw[i], false, tv, sound);
        cp = 0;
        for (int s = 0; s < NS; ++s) {
            const auto& sp = mech.sp[s];
            cp += float(a.q[Y0 + s] * (sp.cv_tr + sp.R + species_cv_vib(sp, a.q[Temp])));
        }
    }
#pragma unroll
    for (int v = 0; v < NQ; ++v)
        d.q[v * d.stride + i] = float(a.q[v]);
    d.q[VibT * d.stride + i] = float(tv);
    d.q[Sound * d.stride + i] = float(sound);
    d.q[Cp * d.stride + i] = cp;
    d.q[Energy * d.stride + i] = float(src.u[i].u[IDX3_RHOE] / a.q[Rho]);
    if (!stage) {
        d.peak[i] = fmax(d.peak[i], a.q[P]);
        if (d.active(i))
            d.tv[i] = tv;
    }
}

// 按入口面索引取剖面状态，均匀来流直接读取公共入口值。
template <bool Profile> __device__ __forceinline__ const Primitive& face_state(const Step& d, int f) {
    if constexpr (Profile)
        return d.faces.values[d.faces.slot[f]];
    else
        return d.inlet;
}

// Groups of three fields share a CSR traversal. This keeps all extrema
// and gradient components in registers without a large per-thread array.
// 每组三个变量共用一次邻接表遍历，同时计算梯度和重构上下界。
template <bool Profile>
__global__ void __launch_bounds__(256) gradients_3d_kernel(const Control* ctl, bool stage) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    const Step& d = ctl->current();
    if (ctl->p.done || i >= d.n)
        return;
    const auto& g = d.g;
    constexpr int width = GRAD_WIDTH;
    int first = width * blockIdx.y;
    float a[width], lo[width], hi[width], phi[width];
    F3 raw[width]{};
#pragma unroll
    for (int k = 0; k < width; ++k) {
        lo[k] = hi[k] = a[k] = d.at(first + k, i);
        phi[k] = 1.f;
    }
    int start = __ldg(g.off + i), end = __ldg(g.off + i + 1);
    for (int j = start; j < end; ++j) {
        int f = __ldg(g.idx + j);
        bool left = __ldg(g.sign + j) > 0;
        int r = left ? __ldg(g.neighbour + f) : __ldg(g.owner + f);
        F3 n = xyz(__ldg(g.normal + f));
        F3 ds = n * (left ? __ldg(g.left + f).w : __ldg(g.right + f).w);
        int bc = __ldg(g.bc + f);
        F3 ghost{};
        // 边界面没有右单元，按边界类型构造求梯度所需的外侧速度。
        if (r < 0 && bc >= Slip && first <= W)
            ghost = reflect(velocity(d, i), n, ctl->speed[stage], bc == NoSlip);
#pragma unroll
        for (int k = 0; k < width; ++k) {
            int v = first + k;
            float b = a[k];
            if (r >= 0)
                b = d.at(v, r);
            else if (bc == Inflow || bc == PressureOutlet)
                b = float(face_state<Profile>(d, f).q[v]);
            else if (bc >= Slip && v >= U && v <= W)
                b = v == U ? ghost.x : (v == V ? ghost.y : ghost.z);
            else if (bc == NoSlip && v == K)
                b = -a[k];
            else if (bc == NoSlip && v == Temp && d.isothermal) {
                const float tw = __ldg(g.right + f).w;
                if (tw > 0.f) b = 2.f * tw - a[k]; // face is halfway to the ghost
            }
            raw[k] = raw[k] + ds * (b - a[k]);
            lo[k] = fminf(lo[k], b);
            hi[k] = fmaxf(hi[k], b);
        }
    }
    if (ctl->limited() && first < Temp) {
        for (int j = start; j < end; ++j) {
            int f = __ldg(g.idx + j);
            F3 dx = xyz(__ldg(g.sign + j) > 0 ? __ldg(g.left + f) : __ldg(g.right + f));
#pragma unroll
            for (int k = 0; k < width; ++k) {
                float delta = dot(raw[k], dx);
                float bound = delta > 0 ? hi[k] : lo[k];
                if (first + k >= Ev && delta > 0)
                    bound = fminf(bound, 2.f * a[k]);
                if (delta != 0)
                    phi[k] = fminf(phi[k], __fdividef(bound - a[k], delta));
            }
        }
    }
#pragma unroll
    for (int k = 0; k < width; ++k)
        d.grad[(first + k) * d.stride + i] = {raw[k].x, raw[k].y, raw[k].z, phi[k]};
}

__device__ inline float sq(float x) {
    return x * x;
}
// Positive outward Fourier heat flux. Only molecular conduction acts at
// the wall. NEQ Cp is the translational/rotational value at frozen Tv.
template <class Real>
__device__ inline Real wall_heat_flux(Real mu, Real cp, Real gas_T, Real wall_T, Real inv_dn) {
    return mu * cp / Real(0.72) * (gas_T - wall_T) * inv_dn;
}
// 按层流或 SST 模型计算单元输运系数及湍流源项。
__device__ inline Coeff coefficients(const Step& d, int i) {
    float T = d.at(Temp, i), cp = d.at(Cp, i), ratio = T / 273.15f;
    float mu = 1.716e-5f * ratio * sqrtf(ratio) * 383.55f / (T + 110.4f);
    Coeff t{mu, 0.f, cp * mu / 0.72f, mu, mu, 0.f, 0.f};
    if (!d.sst)
        return t;
    float rho = d.at(Rho, i), k = d.at(K, i), w = d.at(Omega, i);
    float y = fmaxf(1.e-12f, __ldg(d.g.lengths + i).x);
    F3 u = xyz(d.slope(U, i)), v = xyz(d.slope(V, i)), z = xyz(d.slope(W, i));
    float div = u.x + v.y + z.z;
    float strain2 = 2.f * (sq(u.x) + sq(v.y) + sq(z.z)) + sq(u.y + v.x) + sq(u.z + z.x) + sq(v.z + z.y);
    float grad_kw = dot(xyz(d.slope(K, i)), xyz(d.slope(Omega, i)));
    float cd = fmaxf(2.f * rho * 0.856f * grad_kw / w, 1.e-20f);
    float a = sqrtf(k) / (0.09f * w * y), b = 500.f * mu / (rho * y * y * w);
    float arg1 = fminf(fmaxf(a, b), 4.f * rho * 0.856f * k / (cd * y * y));
    float f1 = tanhf(sq(sq(arg1))), f2 = tanhf(sq(fmaxf(2.f * a, b)));
    float beta = 0.075f * f1 + 0.0828f * (1.f - f1), gamma = (5.f / 9.f) * f1 + 0.44f * (1.f - f1);
    t.mut = rho * 0.31f * k / fmaxf(0.31f * w, f2 * sqrtf(strain2));
    t.conduct += cp * t.mut / 0.9f;
    t.dk += t.mut * (1.f - 0.15f * f1);
    t.dw += t.mut * (0.856f - 0.356f * f1);
    float diss = 0.09f * rho * k * w;
    float prod = t.mut * (strain2 - (2.f / 3.f) * sq(div)) - (2.f / 3.f) * rho * k * div;
    prod = fminf(fmaxf(prod, 0.f), 10.f * diss);
    t.sk = prod - diss;
    t.sw = gamma * rho * prod / fmaxf(t.mut, 1.e-30f) - beta * rho * w * w +
           2.f * (1.f - f1) * rho * 0.856f * grad_kw / w;
    return t;
}

constexpr int block = 128;
// 先在线程束内求最小值，再合并各束结果。
__device__ inline double block_min(double x) {
    __shared__ double minima[block / 32];
    int t = threadIdx.x;
    for (int k = 16; k; k /= 2)
        x = fmin(x, __shfl_down_sync(0xffffffff, x, k));
    if (!(t & 31))
        minima[t / 32] = x;
    __syncthreads();
    if (t < 32) {
        x = t < block / 32 ? minima[t] : 1.e300;
        for (int k = block / 64; k; k /= 2)
            x = fmin(x, __shfl_down_sync(0xffffffff, x, k));
    }
    return x;
}
// 两个阶段均更新输运系数，只有预测阶段归约各块的稳定步长。
__global__ void properties_3d_kernel(const Control* ctl, bool stage) {
    const Step& d = ctl->current();
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (ctl->p.done || blockIdx.x * blockDim.x >= d.n)
        return;
    double dt = 1.e300;
    if (i < d.n) {
        Coeff t = coefficients(d, i);
        d.tr[i] = t;
        if (!stage && d.active(i)) {
            const auto& g = d.g;
            F3 v = velocity(d, i) - F3{0, ctl->speed[0], 0};
            float diff = 4.f * (t.mu + t.mut) / (d.at(Rho, i) * __ldg(g.lengths + i).y);
            float c = d.at(Sound, i) + diff;
            double spectral = 0, wall_geometry = 0;
            for (int j = __ldg(g.off + i); j < __ldg(g.off + i + 1); ++j) {
                int face = __ldg(g.idx + j);
                float4 f = __ldg(g.normal + face);
                spectral += double(f.w) * (fabsf(dot(v, xyz(f))) + c);
                if (d.isothermal) {
                    float4 r = __ldg(g.right + face);
                    if (r.w > 0.f) wall_geometry += double(f.w) * r.x;
                }
            }
            double rate = 0.5 * spectral / __ldg(g.volume + i);
            if (wall_geometry > 0.) {
                // Sum lambda*A/dn divided by rho*cv*V for all hot or
                // cold faces of this cell, including corners.
                double sound = d.at(Sound, i);
                rate += double(t.mu) / .72 * (sound*sound / d.at(P, i))
                        * wall_geometry / __ldg(g.volume + i);
            }
            if (d.sst)
                rate += C_mu * d.at(Omega, i);
            dt = isfinite(rate) && rate > 0 ? 1. / rate : 0.;
        }
    }
    if (!stage) {
        dt = block_min(dt);
        if (!threadIdx.x)
            d.min_dt[blockIdx.x] = dt;
    }
}

// 面的一侧保存重构值，以及与该组分和压力一致的声速和比总能。
struct Side {
    float q[Temp], sound, energy;
    __device__ F3 vel() const { return {q[U], q[V], q[W]}; }
};

// The limited face state has a different composition and p/rho. Its sound
// speed and energy must follow that state, even with a cell primitive cache.
// 重构改变了组成和密度，需重新计算面状态的热力学量。
__device__ inline void face_eos(Side& a, bool neq) {
    float R = 0, cv = 0, hf = 0;
#pragma unroll
    for (int s = 0; s < NS; ++s) {
        float y = a.q[Y0 + s];
        R += y * float(mech.sp[s].R);
        cv += y * float(mech.sp[s].cv_tr);
        hf += y * float(mech.sp[s].hf0);
    }
    float rt = a.q[P] / a.q[Rho], t = rt / R;
    float e = hf + cv * t;
    if (neq)
        e += a.q[Ev];
    else {
        float inv = 1.f / fmaxf(t, 50.f);
        for (int s = 0; s < NS; ++s) {
            const auto& sp = mech.sp[s];
            for (int j = 0; j < sp.n_modes; ++j) {
                float x = float(sp.theta_v[j]) * inv;
                if (x > 80.f)
                    continue;
                float occ = 1.f / (__expf(x) - 1.f);
                float w = a.q[Y0 + s] * float(sp.g_v[j] * sp.R) * occ;
                e += w * float(sp.theta_v[j]);
                cv += w * x * x * (1.f + occ);
            }
        }
    }
    a.sound = sqrtf((1.f + R / cv) * rt);
    a.energy = e + 0.5f * dot(a.vel(), a.vel());
}
// 二阶外推受限，出现非物理面值时退回单元中心状态。
__device__ inline Side reconstruct_fp32(const Step& d, int i, F3 dx, bool second) {
    Side a;
    if (second) {
#pragma unroll
        for (int v = 0; v < Temp; ++v) {
            float4 g = d.slope(v, i);
            a.q[v] = d.at(v, i) + g.w * dot(xyz(g), dx);
        }
        float sum = 0;
#pragma unroll
        for (int v = Y0; v < Temp; ++v) {
            a.q[v] = fmaxf(a.q[v], 0.f);
            sum += a.q[v];
        }
        if (a.q[Rho] > 0 && a.q[P] > 0 && a.q[Ev] >= 0 && sum > 0) {
#pragma unroll
            for (int v = Y0; v < Temp; ++v)
                a.q[v] = bounded_fraction(a.q[v], d.at(v, i), sum);
            face_eos(a, d.neq);
            return a;
        }
    }
#pragma unroll
    for (int v = 0; v < Temp; ++v)
        a.q[v] = d.at(v, i);
    a.sound = d.at(Sound, i);
    a.energy = d.at(Energy, i);
    return a;
}

// 前 NVAR3D 项为主流守恒通量，末两项为 SST 输运通量。
struct Flux {
    float f[FLUX_SIZE]; // species, momentum, total and vibrational energy, rho*k, rho*omega
};
// 用相对法向速度确定波区，返回质量通量供湍流变量迎风取值。
__device__ inline float hllc_fp32(const Side& l, const Side& r, F3 n, float wn, Flux& out) {
    float ul = dot(l.vel(), n) - wn, ur = dot(r.vel(), n) - wn;
    float sl = fminf(ul - l.sound, ur - r.sound), sr = fmaxf(ul + l.sound, ur + r.sound);
    float dl = l.q[Rho] * (sl - ul), dr = r.q[Rho] * (sr - ur);
    float sm = __fdividef(r.q[P] - l.q[P] + dl * ul - dr * ur, dl - dr);
    bool left = sl >= 0 || (sr > 0 && sm >= 0);
    float s = left ? sl : sr, u = left ? ul : ur;
    float E = left ? l.energy : r.energy, p = left ? l.q[P] : r.q[P];
    float mass = (left ? l.q[Rho] : r.q[Rho]) * u;
    F3 v = left ? l.vel() : r.vel();
    if (sl < 0 && sr > 0) {
        float delta = left ? dl : dr, du = sm - u;
        mass = __fdividef(delta * sm, s - sm);
        E += du * (sm + wn + p / delta);
        v = v + n * du;
        p += delta * du;
        u = sm;
    }
#pragma unroll
    for (int j = 0; j < NS; ++j)
        out.f[j] = mass * (left ? l.q[Y0 + j] : r.q[Y0 + j]);
    F3 mom = v * mass + n * p;
    out.f[IDX3_RHOU] = mom.x;
    out.f[IDX3_RHOV] = mom.y;
    out.f[IDX3_RHOW] = mom.z;
    out.f[IDX3_RHOE] = mass * E + p * (u + wn);
    out.f[IDX3_RHOEV] = mass * (left ? l.q[Ev] : r.q[Ev]);
    return mass;
}

// 先计算 k、ω 的对流通量，再用修正后的面梯度求黏性通量。
template <bool Profile>
__device__ inline void viscous_fp32(const Step& d, int f, int i, int j, int bc, F3 dx, F3 n, float vy,
                                    float mass, float4 right, Flux& out) {
    int other = j >= 0 ? j : i;
    float ak = d.at(K, i), aw = d.at(Omega, i);
    float bk = bc == Inflow ? float(face_state<Profile>(d, f).q[K]) : d.at(K, other);
    float bw = bc == Inflow ? float(face_state<Profile>(d, f).q[Omega]) : d.at(Omega, other);
    out.f[NVAR3D] = d.sst ? mass * (mass >= 0 ? ak : bk) : 0.f;
    out.f[NVAR3D + 1] = d.sst ? mass * (mass >= 0 ? aw : bw) : 0.f;
    // 滑移壁、对称面和出口没有附加黏性通量。
    if (bc == Slip || bc == Symmetry || bc == Outflow || bc == PressureOutlet)
        return;
    F3 a = velocity(d, i), b = velocity(d, other);
    float rho = d.at(Rho, i), rhob = d.at(Rho, other);
    float tb = d.at(Temp, other);
    const auto &l = d.tr[i], &r = d.tr[other];
    bool wall = bc == NoSlip;
    if (bc == Inflow) {
        b = {float(face_state<Profile>(d, f).q[U]), float(face_state<Profile>(d, f).q[V]),
             float(face_state<Profile>(d, f).q[W])};
        rhob = float(face_state<Profile>(d, f).q[Rho]);
        tb = float(face_state<Profile>(d, f).q[Temp]);
    } else if (wall) {
        // 无滑移壁按镜像距离设置速度和比耗散率的外侧值。
        b = reflect(a, n, vy, true);
        float dist = fmaxf(1.e-12f, fabsf(dot(dx, n)));
        dx = dx * 2.f;
        bk = -ak;
        bw = 120.f * l.mu / (rho * 0.075f * sq(dist)) - aw;
    }
    float dn = dot(dx, n);
    float inv = fabsf(dn) * rsqrtf(dot(dx, dx)) > 1.e-12f ? __fdividef(1.f, dn) : 0.f;
    auto corrected = [&](int v, float jump) {
        F3 g = (xyz(d.slope(v, i)) + xyz(d.slope(v, other))) * 0.5f;
        return g + n * ((jump - dot(g, dx)) * inv);
    };
    F3 u = corrected(U, b.x - a.x), v = corrected(V, b.y - a.y), w = corrected(W, b.z - a.z);
    float mu = wall ? l.mu : 0.5f * (l.mu + r.mu + l.mut + r.mut);
    F3 stress = F3{dot(u, n), dot(v, n), dot(w, n)} + u * n.x + v * n.y + w * n.z -
                n * ((2.f / 3.f) * (u.x + v.y + w.z));
    stress = stress * mu;
    if (d.sst && !wall)
        stress = stress - n * ((rho * ak + rhob * bk) / 3.f);
    float heat =
        wall ? 0.f : 0.5f * (l.conduct + r.conduct) * dot(corrected(Temp, tb - d.at(Temp, i)), n);
    out.f[IDX3_RHOU] -= stress.x;
    out.f[IDX3_RHOV] -= stress.y;
    out.f[IDX3_RHOW] -= stress.z;
    out.f[IDX3_RHOE] -= dot(bc == Inflow ? b : (a + b) * 0.5f, stress) + heat;
    if (wall && right.w > 0.f)
        out.f[IDX3_RHOE] += wall_heat_flux(l.mu, d.at(Cp, i), d.at(Temp, i), right.w, right.x);
    if (d.sst) {
        out.f[NVAR3D] -= (wall ? l.mu : 0.5f * (l.dk + r.dk)) * dot(corrected(K, bk - ak), n);
        out.f[NVAR3D + 1] -= (wall ? l.mu : 0.5f * (l.dw + r.dw)) * dot(corrected(Omega, bw - aw), n);
    }
}

// 每个面只计算一次，写回四组 float4，供左右单元共用。
template <bool Profile>
__global__ void __launch_bounds__(256) face_flux_3d_kernel(const Control* ctl, bool stage) {
    int f = blockIdx.x * blockDim.x + threadIdx.x;
    const Step& d = ctl->current();
    if (ctl->p.done || f >= d.nf)
        return;
    const auto& g = d.g;
    int i = __ldg(g.owner + f), j = __ldg(g.neighbour + f), bc = __ldg(g.bc + f);
    if (!d.active(i) && (j < 0 || !d.active(j)))
        return;
    float4 normal = __ldg(g.normal + f);
    float4 right = __ldg(g.right + f);
    F3 n = xyz(normal), x = xyz(__ldg(g.left + f)), y = j >= 0 ? xyz(right) : F3{};
    float vy = ctl->speed[stage], wn = vy * n.y;
    Side l = reconstruct_fp32(d, i, x, ctl->limited()), r;
    // 内面从右邻重构，入口取给定值，出口复制内侧状态，壁面反射法向速度。
    if (j >= 0)
        r = reconstruct_fp32(d, j, y, ctl->limited());
    else if (bc == Inflow || bc == PressureOutlet) {
#pragma unroll
        for (int k = 0; k < Temp; ++k)
            r.q[k] = float(face_state<Profile>(d, f).q[k]);
        face_eos(r, d.neq);
        if constexpr (Profile)
            if (d.faces.slot[f] >= d.faces.count) l = r;
    } else {
        r = l;
        if (bc >= Slip) {
            F3 b = reflect(l.vel(), n, vy, false);
            r.energy += 0.5f * (dot(b, b) - dot(l.vel(), l.vel()));
            r.q[U] = b.x;
            r.q[V] = b.y;
            r.q[W] = b.z;
        }
    }
    Flux out{};
    float mass = hllc_fp32(l, r, n, wn, out);
    // 不可穿透面将质量通量置零，保留法向压力和移动壁面压力功。
    if (bc >= Slip) {
        float pw = fmaxf(0.f, dot(F3{out.f[IDX3_RHOU], out.f[IDX3_RHOV], out.f[IDX3_RHOW]}, n));
        out = {};
        mass = 0.f;
        out.f[IDX3_RHOU] = pw * n.x;
        out.f[IDX3_RHOV] = pw * n.y;
        out.f[IDX3_RHOW] = pw * n.z;
        out.f[IDX3_RHOE] = pw * wn;
    }
    viscous_fp32<Profile>(d, f, i, j, bc, x - y, n, vy, mass, right, out);
#pragma unroll
    for (int k = 0; k < FLUX_SIZE; k += 4) {
        float area = normal.w;
        d.flux[(k / 4) * d.nf + f] = {area * out.f[k], area * out.f[k + 1], area * out.f[k + 2],
                                      area * out.f[k + 3]};
    }
}
} // namespace odw3d::gpu
