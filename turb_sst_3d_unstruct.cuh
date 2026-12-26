// 三维非结构网格的层流输运与 k-ω SST 闭合。
// 输入为单元原始变量、梯度、比热和到物理壁面的距离。
// 根据应变率和 SST 混合函数求涡黏度、扩散系数与源项。
// 对非正交网格修正面梯度，将应力、导热和湍流输运加入面通量。
// 另由 ω 和混合系数计算三维 PaSR 所用的混合时间。
#pragma once
#include "flux_hllc_3d_unstruct.cuh"

namespace odw3d {
constexpr double k_in = 1227.406624757766, omega_in = 213212.34631385212;
constexpr double C_mu = 0.09;
// 单元输运数据包含动力黏度、导热系数、两项扩散系数及源项。
struct Transport {
    double mu, mut, conduct, dk, dw;
    Pair source;
};
ODW_HD double sutherland(double t) {
    return 1.716e-5 * (t / 273.15) * sqrt(t / 273.15) * 383.55 / (t + 110.4);
}
// 三维 PaSR 以 SST 时间尺度 1/(C_mu ω) 为基准。
ODW_HD float mixing_time(double omega, double cmix) {
    return float(cmix / (C_mu * omega));
}
// 层流时直接返回分子输运系数，开启 SST 后再计算湍流贡献。
ODW_HD Transport transport(const Primitive& p, const Grad& grad, double wall, double cp, bool sst) {
    double mu = sutherland(p.q[Temp]);
    Transport t{mu, 0., cp * mu / 0.72, mu, mu, {}};
    if (!sst)
        return t;
    double rho = p.q[Rho], k = p.q[K], w = p.q[Omega], y = fmax(1.e-12, wall);
    const Vec* g = grad.raw;
    double div = g[U].x + g[V].y + g[W].z;
    double strain2 = 0;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            double sij = 0.5 * (g[U + i].axis(j) + g[U + j].axis(i));
            strain2 += 2. * sij * sij;
        }
    // F1 混合近壁区与外层系数，F2 限制涡黏度。
    double grad_kw = dot(g[K], g[Omega]);
    double cd = fmax(2. * rho * 0.856 * grad_kw / w, 1.e-20);
    double a = sqrt(k) / (C_mu * w * y), b = 500. * mu / (rho * y * y * w);
    double arg1 = fmin(fmax(a, b), 4. * rho * 0.856 * k / (cd * y * y));
    double arg2 = fmax(2. * a, b);
    double f1 = tanh(arg1 * arg1 * arg1 * arg1), f2 = tanh(arg2 * arg2);
    double beta = 0.075 * f1 + 0.0828 * (1. - f1), gamma = 5. / 9. * f1 + 0.44 * (1. - f1);
    t.mut = rho * 0.31 * k / fmax(0.31 * w, f2 * sqrt(strain2));
    t.conduct += cp * t.mut / 0.9;
    t.dk = mu + t.mut * (1. - 0.15 * f1);
    t.dw = mu + t.mut * (0.856 - 0.356 * f1);
    // 用耗散率限制湍动能生成项，ω 方程另含交叉扩散。
    double diss = C_mu * rho * k * w;
    double prod = t.mut * (strain2 - 2. / 3. * div * div) - 2. / 3. * rho * k * div;
    prod = fmin(fmax(prod, 0.), 10. * diss);
    t.source.k = prod - diss;
    t.source.w = gamma * rho * prod / fmax(t.mut, 1.e-30) - beta * rho * w * w +
                 2. * (1. - f1) * rho * 0.856 * grad_kw / w;
    return t;
}

// Interpolate the tangential gradient, enforcing the center-to-center
// difference in the normal derivative on skew faces.
// 保持切向梯度，修正法向分量以匹配两单元中心之间的差值。
ODW_HD Vec corrected(Vec avg, Vec dx, Vec n, double jump) {
    double d = dot(dx, n);
    if (fabs(d) < 1.e-12 * norm(dx))
        return avg;
    return avg + n * ((jump - dot(avg, dx)) / d);
}

// 按质量通量符号迎风输运 k 和 ω，再叠加面上的黏性贡献。
ODW_HD void viscous_flux(const Face& f, Grid g, const Primitive* q, const Grad* grad,
                         const Transport* tr, const Primitive& inlet, Vec mesh, bool sst, double mass,
                         State& flux, Pair& kw) {
    int i = f.l, j = f.r;
    const Primitive& a = q[i];
    Primitive b = j >= 0 ? q[j] : outside(a, inlet, f, mesh, true);
    if (sst) {
        const Primitive& up = mass >= 0 ? a : b;
        kw = {mass * up.q[K], mass * up.q[Omega]};
    } else
        kw = {};
    // Adiabatic free-slip and zero-gradient outlet.
    // 滑移、对称和零梯度出口不再附加黏性通量。
    if (f.bc == Slip || f.bc == Symmetry || f.bc == Outflow || f.bc == PressureOutlet)
        return;
    Vec dx = (j >= 0 ? g.cell[j].x : f.x) - g.cell[i].x;
    // 无滑移壁的镜像点与单元中心关于壁面对称，ω 由法向壁距确定。
    if (f.bc == NoSlip) {
        dx = dx * 2.;
        double d = fmax(1e-12, fabs(dot(dx, f.n)) * 0.5);
        double wall_w = 60. * tr[i].mu / (a.q[Rho] * 0.075 * d * d);
        b.q[Omega] = 2. * wall_w - a.q[Omega];
    }
    int other = j >= 0 ? j : i;
    Vec h[3];
    double dn[3];
    for (int r = 0; r < 6; ++r) {
        int v = r < 3 ? U + r : Temp + r - 3;
        Vec avg = (grad[i].raw[v] + grad[other].raw[v]) * 0.5;
        Vec face_grad = corrected(avg, dx, f.n, b.q[v] - a.q[v]);
        if (r < 3)
            h[r] = face_grad;
        else
            dn[r - 3] = dot(face_grad, f.n);
    }
    const Transport &l = tr[i], &r = tr[other];
    double mu = f.bc == NoSlip ? l.mu : 0.5 * (l.mu + r.mu + l.mut + r.mut);
    double div = h[0].x + h[1].y + h[2].z;
    Vec traction = Vec{dot(h[0], f.n), dot(h[1], f.n), dot(h[2], f.n)} + h[0] * f.n.x + h[1] * f.n.y +
                   h[2] * f.n.z - f.n * (2. / 3. * div);
    traction = traction * mu;
    if (sst && f.bc != NoSlip)
        traction = traction - f.n * ((a.q[Rho] * a.q[K] + b.q[Rho] * b.q[K]) / 3.);
    Vec vel = f.bc == Inflow ? inlet.velocity() : (a.velocity() + b.velocity()) * 0.5;
    flux.u[IDX3_RHOU] -= traction.x;
    flux.u[IDX3_RHOV] -= traction.y;
    flux.u[IDX3_RHOW] -= traction.z;
    // 无滑移壁按绝热处理，能量通量中仍保留应力做功。
    flux.u[IDX3_RHOE] -= dot(vel, traction) + (f.bc == NoSlip ? 0. : 0.5 * (l.conduct + r.conduct) * dn[0]);
    if (sst) {
        kw.k -= (f.bc == NoSlip ? l.mu : 0.5 * (l.dk + r.dk)) * dn[1];
        kw.w -= (f.bc == NoSlip ? l.mu : 0.5 * (l.dw + r.dw)) * dn[2];
    }
}
} // namespace odw3d
