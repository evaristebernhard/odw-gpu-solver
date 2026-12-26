// 三维非结构有限体积法的状态定义、面重构和 ALE HLLC 通量。
// 输入为单元守恒量、面几何、来流状态和网格速度。
// 利用单元邻接表做 Green–Gauss 梯度计算，并限制面值的外推幅度。
// 沿单位法向求黎曼问题，返回质量通量并写出各守恒分量的通量。
// 三维状态与公共化学接口之间的动量和能量下标转换也在这里完成。
#pragma once
#include "unstruct_mesh_3d.hpp"
#include "thermo_vt.cuh"
#include "chem_step_v4.cuh"
#include "pasr_tci.cuh"

namespace odw3d {
using namespace odw2d;
// 前 NS 项为组分密度，随后是三向动量、总能量密度和振动能密度。
struct State {
    double u[NVAR3D];
};
// 输运时保存 ρk 和 ρω，恢复原始变量时再除以密度。
struct Pair {
    double k, w;
}; // rho*k and rho*omega in the transported state
// 单元中心、体积、壁距和最小尺度分别用于重构、推进和输运。
struct Cell {
    Vec x;
    double vol, wall, h;
};
// 单位法向从左单元指向右单元，边界面右单元编号为负。
struct Face {
    Vec x, n;
    double area;
    int l, r, bc;
};
// 按 off 的相邻偏移量取出一个单元的面号和通量符号。
struct Grid {
    const Cell* cell;
    const Face* face;
    const int *off, *idx, *sign;
};
enum { Rho, U, V, W, P, Ev, Y0, Temp = Y0 + NS, K, Omega, NQ };
// 原始变量用于梯度计算和面重构，组分以质量分数存储。
struct Primitive {
    double q[NQ];
    ODW_HD Vec velocity() const { return {q[U], q[V], q[W]}; }
    ODW_HD void velocity(Vec v) {
        q[U] = v.x;
        q[V] = v.y;
        q[W] = v.z;
    }
};
// Slots [0,count) store inflow profiles, followed by prescribed patch states.
struct FaceInlets {
    int count;
    const int* slot;
    const double* y;
    Primitive* values;
    ODW_HD const Primitive& get(int f, int bc, const Primitive& fallback) const {
        return (bc == Inflow || bc == PressureOutlet) && values ? values[slot[f]] : fallback;
    }
};
// 原始梯度供黏性项使用，对流外推另乘限制系数。
struct Grad {
    Vec raw[NQ];
    double phi[Temp];
};
// 按面上组分重新计算声速、比总能和定压比热。
struct Gas {
    double a, E, cp;
};

// 把三向动量模长放入二维接口的首个动量槽，使动能保持不变。
ODW_HD void pack_chem(const double* U3, double* U2) {
    for (int s = 0; s < NS; ++s)
        U2[s] = U3[s];
    U2[IDX_RHOU] = sqrt(U3[IDX3_RHOU] * U3[IDX3_RHOU] + U3[IDX3_RHOV] * U3[IDX3_RHOV] + U3[IDX3_RHOW] * U3[IDX3_RHOW]);
    U2[IDX_RHOV] = 0.;
    U2[IDX_RHOE] = U3[IDX3_RHOE];
    U2[IDX_RHOEV] = U3[IDX3_RHOEV];
}
// 热力学量由公共接口反演，速度方向仍从原三维动量恢复。
ODW_HD Primitive decode(const MechParams& mp, const State& state, Pair turb, bool neq, double& tv,
                        double& a) {
    double U2[NVAR], unused1, unused2;
    pack_chem(state.u, U2);
    Primitive p{};
    conserved_to_primitive(mp, U2, neq, p.q[Rho], p.q + Y0, unused1, unused2, p.q[P], p.q[Temp], tv, a);
    double inv = 1. / p.q[Rho];
    for (int i = 0; i < 3; ++i)
        p.q[U + i] = state.u[IDX3_RHOU + i] * inv;
    p.q[Ev] = neq ? state.u[IDX3_RHOEV] * inv : mixture_ev(mp, p.q + Y0, p.q[Temp]);
    p.q[K] = turb.k * inv;
    p.q[Omega] = turb.w * inv;
    return p;
}

// Re-evaluate the EOS at the reconstructed composition and pressure.
ODW_HD Gas gas(const MechParams& mp, const Primitive& p, bool neq) {
    double R = 0, cv = 0, hf = 0;
    for (int s = 0; s < NS; ++s) {
        double y = p.q[Y0 + s];
        R += y * mp.sp[s].R;
        cv += y * mp.sp[s].cv_tr;
        hf += y * mp.sp[s].hf0;
    }
    double rt = p.q[P] / p.q[Rho], t = rt / R;
    double e = hf + cv * t + (neq ? p.q[Ev] : mixture_ev(mp, p.q + Y0, t));
    if (!neq)
        for (int s = 0; s < NS; ++s)
            cv += p.q[Y0 + s] * species_cv_vib(mp.sp[s], t);
    return {sqrt((1. + R / cv) * rt), e + 0.5 * dot(p.velocity(), p.velocity()), cv + R};
}
// 入口给定状态，出口复制内侧值，壁面按相对网格速度构造镜像。
ODW_HD Primitive outside(const Primitive& a, const Primitive& inlet, const Face& face, Vec mesh,
                         bool viscous) {
    if (face.bc == Inflow || face.bc == PressureOutlet)
        return inlet;
    Primitive b = a;
    // 仅黏性计算的无滑移壁反射全部相对速度，其他不可穿透面只反射法向分量。
    if (face.bc >= Slip) {
        Vec rel = a.velocity() - mesh;
        Vec change = viscous && face.bc == NoSlip ? rel : face.n * dot(rel, face.n);
        b.velocity(a.velocity() - change * 2.);
        if (viscous && face.bc == NoSlip)
            b.q[K] = -a.q[K];
    }
    return b;
}

// 遍历相邻面累加梯度，并记录邻域极值以限制二阶重构。
ODW_HD void gradients(int c, Grid g, const Primitive* q, const Primitive& inlet, Vec mesh, bool second,
                      Grad& grad, FaceInlets faces = {}) {
    const Cell& cell = g.cell[c];
    const Primitive& a = q[c];
    double lo[Temp], hi[Temp];
    for (int j = 0; j < NQ; ++j) {
        grad.raw[j] = {};
        if (j < Temp) {
            lo[j] = hi[j] = a.q[j];
            grad.phi[j] = 1.;
        }
    }
    for (int k = g.off[c]; k < g.off[c + 1]; ++k) {
        const Face& f = g.face[g.idx[k]];
        int sign = g.sign[k], r = sign > 0 ? f.r : f.l;
        Primitive b = r < 0 ? outside(a, faces.get(g.idx[k], f.bc, inlet), f, mesh, true) : q[r];
        double weight = 0.5;
        if (r >= 0) {
            double dl = fabs(dot(f.x - cell.x, f.n)), dr = fabs(dot(g.cell[r].x - f.x, f.n));
            weight = dl / fmax(dl + dr, 1e-30);
        } else if (f.bc == Inflow || f.bc == PressureOutlet)
            weight = 1.;
        Vec ds = f.n * (sign * f.area * weight / cell.vol);
        for (int j = 0; j < NQ; ++j) {
            grad.raw[j] = grad.raw[j] + ds * (b.q[j] - a.q[j]);
            if (j < Temp) {
                lo[j] = fmin(lo[j], b.q[j]);
                hi[j] = fmax(hi[j], b.q[j]);
            }
        }
    }
    if (!second)
        return;
    for (int k = g.off[c]; k < g.off[c + 1]; ++k) {
        Vec dx = g.face[g.idx[k]].x - cell.x;
        for (int j = 0; j < Temp; ++j) {
            double delta = dot(grad.raw[j], dx);
            if (delta != 0.) {
                double bound = delta > 0 ? hi[j] : lo[j];
                // Limit enrichment of all positive advected scalars, including
                // vibrational energy behind a cold/hot interface.
                if (j >= Ev && delta > 0)
                    bound = fmin(bound, 2. * a.q[j]);
                grad.phi[j] = fmin(grad.phi[j], (bound - a.q[j]) / delta);
            }
        }
    }
}

// Dividing by a sum below one can undo the donor limit (Y_face <= 2 Y_cell).
// Instead distribute the deficit in proportion to each species' unused
// allowance, (2 Y_cell - Y_face). The allowances sum to 2 - sum.
template<class Real>
ODW_HD Real bounded_fraction(Real face, Real cell, Real sum) {
    if (sum >= Real(1)) return face / sum;
    return face + (Real(1) - sum) / (Real(2) - sum) * (Real(2) * cell - face);
}

// 从单元中心外推到面心，对组分质量分数进行约束。
ODW_HD Primitive reconstruct(int c, Vec x, Grid g, const Primitive* q, const Grad* grad, bool second) {
    if (!second)
        return q[c];
    Primitive a = q[c];
    Vec dx = x - g.cell[c].x;
    for (int j = 0; j < Temp; ++j)
        a.q[j] += grad[c].phi[j] * dot(grad[c].raw[j], dx);
    if (!(a.q[Rho] > 0 && a.q[P] > 0 && a.q[Ev] >= 0))
        return q[c];
    double sum = 0;
    for (int s = 0; s < NS; ++s) {
        a.q[Y0 + s] = fmax(0., a.q[Y0 + s]);
        sum += a.q[Y0 + s];
    }
    if (!(sum > 0))
        return q[c];
    for (int s = 0; s < NS; ++s)
        a.q[Y0 + s] = bounded_fraction(a.q[Y0 + s], q[c].q[Y0 + s], sum);
    return a;
}

// Relative wave speeds, absolute momentum and energy. In the star region
// pressure work uses the absolute contact speed (S* + mesh.n).
// 波速取相对网格的法向速度，动量与能量使用惯性系分量。
ODW_HD double hllc(const MechParams& mp, bool neq, const Primitive& l, const Primitive& r, Vec n,
                   Vec mesh, State& flux) {
    Gas gl = gas(mp, l, neq), gr = gas(mp, r, neq);
    double wn = dot(mesh, n);
    double ul = dot(l.velocity(), n) - wn, ur = dot(r.velocity(), n) - wn;
    double sl = fmin(ul - gl.a, ur - gr.a), sr = fmax(ul + gl.a, ur + gr.a);
    double dl = l.q[Rho] * (sl - ul), dr = r.q[Rho] * (sr - ur);
    double sm = (r.q[P] - l.q[P] + dl * ul - dr * ur) / (dl - dr);
    bool left = sl >= 0 || (sr > 0 && sm >= 0);
    const Primitive& a = left ? l : r;
    double s = left ? sl : sr, u = left ? ul : ur, E = left ? gl.E : gr.E;
    double p = a.q[P], mass = a.q[Rho] * u;
    Vec vel = a.velocity();
    if (sl < 0 && sr > 0) {
        double d = left ? dl : dr, du = sm - u;
        mass = d * sm / (s - sm);
        E += du * (sm + wn + p / d);
        vel = vel + n * du;
        p += d * du;
        u = sm;
    }
    for (int j = 0; j < NS; ++j)
        flux.u[j] = mass * a.q[Y0 + j];
    Vec mom = vel * mass + n * p;
    flux.u[IDX3_RHOU] = mom.x;
    flux.u[IDX3_RHOV] = mom.y;
    flux.u[IDX3_RHOW] = mom.z;
    flux.u[IDX3_RHOE] = mass * E + p * (u + wn);
    flux.u[IDX3_RHOEV] = mass * a.q[Ev];
    return mass;
}
} // namespace odw3d
