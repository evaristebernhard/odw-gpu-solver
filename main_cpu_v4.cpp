// 二维 OpenMP 求解器，支持笛卡尔、Plot3D 和局部重叠网格。
// 从命令行读取网格、来流、输运模型及输出设置。
// 按网格块并行计算 HLLC 通量，用两阶段 RK2 推进对流项。
// 按配置加入湍流、组分扩散、振动弛豫及化学反应。
// 输出步长与场量统计、笛卡尔网格探针以及 VTK 或 Tecplot 快照。
#include "chem_step_v4.cuh"
#include "curvilinear_grid.cuh"
#include "k_omega_sst_gpu.cuh"
#include "snapshot_2d.hpp"
#include "options_2d.hpp"
#include "reliability_2d.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

using namespace odw2d;
using Plane = std::vector<double>;
using State = std::array<float, NVAR>;
using std::size_t;

// 面法向为单位向量，边长单独存放。
struct Face {
    float x, y, len;
};

// 等距网格只需 dx，曲线网格还需缓存两组面法向和边长。
struct Mesh {
    int nx, ny;
    size_t n;
    double dx;
    CurvilinearGridHost grid;
    std::vector<Face> fi, fj;

    TransportFrame frame;
    Mesh(int x, int y, double h, TransportFrame axes)
        : nx(x), ny(y), n(size_t(x)*y), dx(h), frame(axes) {}

    explicit Mesh(const SimConfig& cfg) : dx(cfg.dx) {
        if (!cfg.grid_file.empty()) {
            // The loader validates the block and calls compute_metrics.
            if (!load_plot3d_2d(cfg.grid_file, grid))
                throw std::runtime_error("Cannot load " + cfg.grid_file);
            nx = grid.nx;
            ny = grid.ny;
            auto normals = [](const Plane& x, const Plane& y, std::vector<Face>& faces) {
                faces.resize(x.size());
                for (size_t p = 0; p < x.size(); ++p) {
                    float sx = x[p], sy = y[p], len = std::hypot(sx, sy);
                    faces[p] = {sx/len, sy/len, len};
                }
            };
            normals(grid.Sxi, grid.Syi, fi);
            normals(grid.Sxj, grid.Syj, fj);
        } else {
            nx = dimension(cfg.Lx/dx);
            ny = dimension(cfg.Ly/dx);
        }
        n = size_t(nx)*ny;
        if (n > Plane().max_size()/NVAR) throw std::invalid_argument("Grid too large");
    }

    static int dimension(double cells) {
        cells = std::round(cells);
        if (!(cells >= 1 && cells < std::numeric_limits<int>::max()-32))
            throw std::invalid_argument("Invalid grid dimension");
        return int(cells);
    }
    bool curved() const { return !fi.empty(); }
    double h(size_t p) const { return curved() ? grid.h_min[p] : dx; }
    float wall(size_t p) const { return !grid.y_wall.empty() ? grid.y_wall[p] : (p/nx+0.5)*dx; }
};

// local 为空时所有单元共用同一步长。
struct TimeStep {
    double global;
    const double* local;
    double operator[](size_t p) const { return local ? local[p] : global; }
};

// 镜像相对壁面的法向动量，移动壁面还需修正镜像状态的动能。
static inline void reflect(State& q, Face f, float wy) {
    float rho = 0;
    for (int s=0; s<NS; ++s) rho += std::max(q[s], 0.f);
    const float wn = wy*f.y;
    const float jump = 2.f*(rho*wn - (f.x*q[IDX_RHOU]+f.y*q[IDX_RHOV]));
    q[IDX_RHOU] += jump*f.x;
    q[IDX_RHOV] += jump*f.y;
    q[IDX_RHOE] += jump*wn;
}

static inline float minmod(float a, float b) {
    return a*b > 0 ? std::copysign(std::min(std::abs(a),std::abs(b)),a) : 0.f;
}

// 壁面采用一阶状态，内面按网格类型选用 minmod 或 Venkat 限制器。
template<bool Curved>
static inline void riemann(const MechParams& mp, bool neq, float wy, Face f,
                           const State* r, int stride, bool wall, State& flux) {
    const State& l = r[-stride];
    State L, R;
    if (wall) {
        L = l;
        R = *r;
    } else {
        const State& m = r[-2*stride];
        const State& p = r[stride];
        #pragma omp simd
        for (int k=0; k<NVAR; ++k) {
            const float a = l[k]-m[k], b = (*r)[k]-l[k], c = p[k]-(*r)[k];
            L[k] = l[k]+0.5f*(Curved ? minmod(a,b) : venkat_limiter_f32(a,b));
            R[k] = (*r)[k]-0.5f*(Curved ? minmod(b,c) : venkat_limiter_f32(b,c));
        }
        float rl=0, rr=0;
        for (int s=0; s<NS; ++s) { rl+=L[s]; rr+=R[s]; }
        if (!(rl>1e-10f && L[IDX_RHOE]>0)) L=l;
        if (!(rr>1e-10f && R[IDX_RHOE]>0)) R=*r;
    }
    const float wn = wy*f.y;
    hllc_flux_2d_f32(mp,L.data(),R.data(),f.x,f.y,neq,flux.data(),wn);
    if (Curved && !neq) flux[IDX_RHOEV]=0;
    if (Curved && wall) {
        const float pressure = flux[IDX_RHOU]*f.x + flux[IDX_RHOV]*f.y;
        flux.fill(0);
        flux[IDX_RHOU]=pressure*f.x;
        flux[IDX_RHOV]=pressure*f.y;
        flux[IDX_RHOE]=pressure*wn;
    }
}

// Each tile keeps two halo layers and just one row of j fluxes. The second
// stage reads only U1 and its own original cell in U, so no third plane is needed.
// 每块保留两层邻居及一行面通量，预测写 U1，校正写回 U。
template <bool Curved>
static void convection(const Mesh& m, TimeStep dt, float wy, const MechParams& mp, bool neq,
                       const State& inflow, Plane& U, Plane& U1, const State* faces, bool top_outflow) {
    constexpr int BX=32, BY=8, pitch=BX+4;
    const int nx=m.nx, ny=m.ny;
    const size_t n=m.n;
    const double inv_dx=1./m.dx;
    #pragma omp parallel
    {
        for (int stage=1; stage<=2; ++stage) {
            const Plane& src = stage==1 ? U : U1;
            #pragma omp for collapse(2) schedule(dynamic,1)
            for (int j0=0; j0<ny; j0+=BY) {
                for (int i0=0; i0<nx; i0+=BX) {
                    State q[(BY+4)*pitch], lower[BX];
                    const int w=std::min(BX,nx-i0), h=std::min(BY,ny-j0);
                    bool uniform = !Curved && j0 > 0 && (!faces || (i0 > 0 && j0 + h + 2 <= ny));
                    for (int y=-2; y<h+2; ++y) {
                        for (int x=-2; x<w+2; ++x) {
                            int i=i0+x, j=top_row(j0+y,ny,top_outflow);
                            State& a=q[(y+2)*pitch+x+2];
                            // 左侧取入口值，右侧零梯度外推，底部镜像。
                            if (i < 0 || j >= ny) {
                                a = faces ? faces[inlet_index(i, j, nx, ny)] : inflow;
                                continue;
                            }
                            i=std::min(i,nx-1);
                            const size_t p=size_t(std::max(j,0))*nx+i;
                            for (int k=0; k<NVAR; ++k) a[k]=float(src[k*n+p]);
                            if (j<0) reflect(a, Curved ? m.fj[i] : Face{0,1,1}, wy);
                            if (uniform && std::memcmp(a.data(),inflow.data(),sizeof(float)*NVAR))
                                uniform=false;
                        }
                    }
                    // 均匀来流块的通量散度为零，可直接保留双精度状态。
                    // A Cartesian tile surrounded by identical FP32 inflow has
                    // exactly zero divergence. Preserve the original FP64 states.
                    if (uniform) {
                        for (int k=0; k<NVAR; ++k)
                            for (int y=0; y<h; ++y) {
                                const size_t off=k*n+size_t(j0+y)*nx+i0;
                                #pragma omp simd
                                for (int x=0; x<w; ++x) {
                                    if (stage==1) U1[off+x]=U[off+x];
                                    else U[off+x]=0.5*(U[off+x]+U1[off+x]);
                                }
                            }
                        continue;
                    }
                    for (int x=0; x<w; ++x) {
                        const Face f=Curved ? m.fj[size_t(j0)*nx+i0+x] : Face{0,1,1};
                        riemann<Curved>(mp,neq,wy,f,q+2*pitch+2+x,pitch,j0==0,lower[x]);
                    }
                    for (int y=0; y<h; ++y) {
                        const int j=j0+y;
                        const size_t base=size_t(j)*nx+i0;
                        const State* row=q+(y+2)*pitch+2;
                        State left;
                        Face fl=Curved ? m.fi[base+j] : Face{1,0,1};
                        riemann<Curved>(mp,neq,wy,fl,row,1,false,left);
                        for (int x=0; x<w; ++x) {
                            const size_t p=base+x;
                            const Face fr=Curved ? m.fi[p+j+1] : Face{1,0,1};
                            const Face ft=Curved ? m.fj[p+nx] : Face{0,1,1};
                            const float bottom=Curved ? m.fj[p].len : 1.f;
                            State right, top;
                            riemann<Curved>(mp,neq,wy,fr,row+x+1,1,false,right);
                            riemann<Curved>(mp,neq,wy,ft,row+x+pitch,pitch,false,top);
                            const double fac=Curved ? dt[p]/m.grid.area[p] : dt[p]*inv_dx;
                            for (int k=0; k<NVAR; ++k) {
                                const double div=(double(right[k])*fr.len-double(left[k])*fl.len)
                                                +(double(top[k])*ft.len-double(lower[x][k])*bottom);
                                const size_t off=k*n+p;
                                if (stage==1) U1[off]=U[off]-fac*div;
                                else U[off]=0.5*(U[off]+U1[off]-fac*div);
                            }
                            left=right;
                            fl=fr;
                            lower[x]=top;
                        }
                    }
                }
            }
        }
    }
}

// Recover temperature without inverting vibrational energy in NEQ. Keep
// the CFL and activity tests in double precision, transport in float.
// 单元热力学状态按用途选用精度，CFL 计算使用双精度。
template<class Real>
struct Gas {
    Real rho, u, v, T, a, R, cv, ev;
};

template<class Real>
static inline Gas<Real> gas_at(const MechParams& mp, const Plane& U, size_t n,
                              size_t p, bool neq, double hint, Real* fractions=nullptr) {
    Real rho=0, cv=0, R=0, hf=0;
    for (int s=0; s<NS; ++s) {
        Real rs=std::max(Real(U[s*n+p]),Real(0));
        if (fractions) fractions[s]=rs;
        rho+=rs;
        cv+=rs*Real(mp.sp[s].cv_tr);
        R+=rs*Real(mp.sp[s].R);
        hf+=rs*Real(mp.sp[s].hf0);
    }
    rho=std::max(rho,Real(1e-10));
    const Real inv=1/rho;
    if (fractions)
        for (int s=0; s<NS; ++s) fractions[s]*=inv;
    R*=inv;
    cv=std::max(cv*inv,Real(1));
    const Real u=Real(U[IDX_RHOU*n+p])*inv, v=Real(U[IDX_RHOV*n+p])*inv;
    const Real ev=std::max(Real(U[IDX_RHOEV*n+p])*inv,Real(0));
    if (neq) {
        const Real e=Real(U[IDX_RHOE*n+p])*inv-Real(0.5)*(u*u+v*v);
        const Real T=std::clamp((e-ev-hf*inv)/cv,Real(100),Real(30000));
        return {rho,u,v,T,std::sqrt((1+R/cv)*R*T),R,cv,ev};
    }
    double state[NVAR], Y[NS], r, vx, vy, pressure, T=hint, Tv=hint, a;
    for (int k=0; k<NVAR; ++k) state[k]=U[k*n+p];
    conserved_to_primitive(mp,state,false,r,Y,vx,vy,pressure,T,Tv,a);
    return {rho,u,v,Real(T),Real(a),R,cv,0};
}

static inline float viscosity(float T) {
    return 1.458e-6f*T*std::sqrt(T)/(T+110.4f);
}

// 边界外的邻居先指回中心单元，需要镜像的分量在求梯度时处理。
struct Neighbors {
    size_t l,r,b,t;
    Neighbors(size_t p, int i, int j, int nx, int ny)
        : l(i ? p-1:p), r(i+1<nx ? p+1:p), b(j ? p-nx:p), t(j+1<ny ? p+nx:p) {}
};

// 存储速度和密度的一阶导数，供应变率及 PySR 特征计算。
struct Gradient {
    float ux, uy, vx, vy, rx, ry;
    float strain() const {
        float shear=uy+vx;
        return std::sqrt(2.f*(ux*ux+vy*vy)+shear*shear);
    }
};

// 相邻面复用单元的气体状态、组分、输运系数和梯度。
struct Cell {
    Gas<float> q;
    float Y[NS], lam, mut, conductivity, D, dt, h, y;
    Gradient grad;
};

static inline Gradient gradient(const std::vector<Cell>& cells, const Neighbors& nb,
                                float sx, float sy, bool wall, bool noslip, float wy) {
    const auto& l=cells[nb.l].q;
    const auto& r=cells[nb.r].q;
    const auto& b=cells[nb.b].q;
    const auto& t=cells[nb.t].q;
    return {(r.u-l.u)*sx, (t.u-(wall && noslip ? -b.u:b.u))*sy,
            (r.v-l.v)*sx, (t.v-(wall ? 2*wy-b.v:b.v))*sy,
            (r.rho-l.rho)*sx, (t.rho-b.rho)*sy};
}

static inline float algebraic(float rho, float lam, float h, float y,
                              const Gradient& g, float a,
                              const GpuTurbConfig& cfg) {
    if (!cfg.enabled) return 0;
    const float S=g.strain();
    if (S==0) return 0;
    const float yp=y*std::sqrt(rho*S/lam);
    const float lm=std::min(float(cfg.Cs)*h,0.41f*std::max(y,0.5f*h))
                  *(-std::expm1(-yp/26.f));
    float factor=1;
    if (cfg.use_pysr) {
        float scale=lm/std::max(a,1.f);
        factor=eval_gpu_pysr_factor(S*scale,std::abs(g.vx-g.uy)*scale,S*scale,
                                    std::hypot(g.rx,g.ry)*h/rho,cfg);
    }
    return std::min(rho*lm*lm*S*factor,float(cfg.mu_t_ratio_cap)*lam);
}

// SST 混合函数与局部扩散系数由同一时间层的流场计算。
struct SSTLocal {
    float S, W, grad, kw, F1, F2, mut, Dk, Dw, limit;

    float eddy(const Cell& c, float k, float w, const GpuTurbConfig& cfg, bool pysr) const {
        const float bradshaw=c.q.rho*0.31f*k/std::max(0.31f*w,S*F2);
        float factor=1;
        if (pysr && cfg.use_pysr) {
            const float scale=std::max(0.09f*w,1e-6f);
            factor=eval_gpu_pysr_factor(S/scale,W/scale,std::sqrt(2*k)/std::max(c.q.a,1.f),grad,cfg);
        }
        return std::min(bradshaw*factor,float(cfg.mu_t_ratio_cap)*c.lam);
    }
};

// 两套 k、ω 数组分别用于读和写，所有单元更新后再交换。
struct SST {
    double kin=sst_k_in, win=sst_omega_in;
    std::vector<float> k_arr, w_arr, k1_arr, w1_arr;
    std::vector<SSTLocal> local;

    void init(size_t n) {
        k_arr.assign(n,kin);
        w_arr.assign(n,win);
        k1_arr.resize(n);
        w1_arr.resize(n);
        local.resize(n);
    }

    // Match the two tiled GPU discretizations. Curved grids use shared,
    // bounded face diffusion. Cartesian grids use the local five-point stencil.
    template<bool Curved>
    void advance(const Mesh& m, std::vector<Cell>& cells, const GpuTurbConfig& cfg, float wy) {
        const int nx=m.nx, ny=m.ny;
        #pragma omp parallel for schedule(static)
        for (int j=0; j<ny; ++j) {
            for (int i=0; i<nx; ++i) {
                const size_t p=size_t(j)*nx+i;
                const auto& c=cells[p];
                const Neighbors b(p,i,j,nx,ny);
                float sx=(Curved && (!i || i==nx-1) ? 1.f:0.5f)/c.h;
                float sy=(Curved && (!j || j==ny-1) ? 1.f:0.5f)/c.h;
                const auto g=gradient(cells,b,sx,!j ? 0.5f/c.h:sy,!j,cfg.noslip_at(i),wy);
                auto& a=local[p];
                const float k=k_arr[p], w=w_arr[p], rho=c.q.rho, y=std::max(c.y,1e-9f);
                a.S=g.strain();
                a.W=std::abs(g.vx-g.uy);
                a.grad=std::hypot(g.rx,(cells[b.t].q.rho-cells[b.b].q.rho)*sy)*c.h/rho;
                a.kw=((k_arr[b.r]-k_arr[b.l])*sx)*((w_arr[b.r]-w_arr[b.l])*sx)
                    +((k_arr[b.t]-k_arr[b.b])*sy)*((w_arr[b.t]-w_arr[b.b])*sy);
                const float cd=std::max(2*rho*0.856f*a.kw/w,1e-10f);
                const float outer=std::sqrt(k)/(0.09f*w*y), visc=500*c.lam/(rho*y*y*w);
                const float arg1=std::min(std::max(outer,visc),4*rho*0.856f*k/(cd*y*y));
                const float arg2=std::max(2*outer,visc);
                a.F1=std::tanh((arg1*arg1)*(arg1*arg1));
                a.F2=std::tanh(arg2*arg2);
                a.mut=a.eddy(c,k,w,cfg,Curved);
                a.Dk=c.lam+(1-0.15f*a.F1)*a.mut;
                a.Dw=c.lam+(0.856f-0.356f*a.F1)*a.mut;
                a.limit=0.2f*rho*c.h/c.dt;
            }
        }
        #pragma omp parallel for schedule(static)
        for (int j=0; j<ny; ++j) {
            for (int i=0; i<nx; ++i) {
                const size_t p=size_t(j)*nx+i;
                auto& c=cells[p];
                const auto& a=local[p];
                const float k=k_arr[p], w=w_arr[p], rho=c.q.rho;
                const float u=c.q.u, v=c.q.v, dt=c.dt;
                // 入口固定湍流量，无滑移底壁按局部壁距设置 ω。
                const bool inlet=!m.frame.mask && cfg.sst_inlet(i,j,ny);
                float kn,wn;
                if (m.frame.receptor(p)) {
                    kn=k;
                    wn=w;
                } else if (inlet) {
                    kn=kin;
                    wn=win;
                } else if (!j && cfg.noslip_at(i)) {
                    const float y=std::max(c.y,1e-9f);
                    kn=1e-12f;
                    wn=std::min(1e12f,60*(c.lam/rho)/(0.075f*y*y));
                } else {
                    const Neighbors nb(p,i,j,nx,ny);
                    float fk=0, fw=0;
                    if constexpr (Curved) {
                        const size_t ids[]={nb.l,nb.r,nb.b,nb.t};
                        for (int d=0; d<4; ++d) {
                            if (d==2 && !j) continue;
                            const size_t b=ids[d];
                            const auto& q=cells[b].q;
                            const float un=(d%2 ? 0.5f:-0.5f)*(d<2 ? u+q.u:v+q.v);
                            const size_t up=un>=0 ? p:b;
                            const float mass=un*cells[up].q.rho;
                            const float lim=std::min(a.limit,local[b].limit);
                            const float dh=c.h+cells[b].h;
                            fk+=std::min((a.Dk+local[b].Dk)/dh,lim)*(k_arr[b]-k)-mass*k_arr[up];
                            fw+=std::min((a.Dw+local[b].Dw)/dh,lim)*(w_arr[b]-w)-mass*w_arr[up];
                        }
                        fk/=c.h;
                        fw/=c.h;
                    } else {
                        const float inv=1/c.h;
                        const float scale=std::min(1.f,a.limit*c.h/std::max(a.Dk,a.Dw));
                        auto transport=[&](const std::vector<float>& z, float D) {
                            const size_t x=u>=0 ? nb.l:nb.r, y=v>=0 ? nb.b:nb.t;
                            float conv=std::abs(u)*(cells[x].q.rho*z[x]-rho*z[p])
                                      +std::abs(v)*(cells[y].q.rho*z[y]-rho*z[p]);
                            float lap=z[nb.r]+z[nb.l]+z[nb.t]+z[nb.b]-4*z[p];
                            return inv*conv+D*scale*lap*inv*inv;
                        };
                        fk=transport(k_arr,a.Dk);
                        fw=transport(w_arr,a.Dw);
                    }
                    const float beta=0.0828f+a.F1*(0.075f-0.0828f);
                    const float gamma=0.44f+a.F1*(5.f/9.f-0.44f);
                    const float pk=std::min(a.mut*a.S*a.S,0.9f*rho*k*w);
                    const float pw=gamma*pk/std::max(a.mut/rho,1e-15f);
                    const float cross=2*(1-a.F1)*rho*0.856f*a.kw/w;
                    kn=std::max((rho*k+dt*(fk+pk))/(rho*(1+dt*0.09f*w)),1e-12f);
                    wn=std::max((rho*w+dt*(fw+pw+cross))/(rho*(1+dt*beta*w)),1e-6f);
                }
                k1_arr[p]=kn;
                w1_arr[p]=wn;
                c.mut=(!Curved && inlet) ? std::min(rho*kn/wn,float(cfg.mu_t_ratio_cap)*c.lam)
                                         : a.eddy(c,kn,wn,cfg,true);
            }
        }
        k_arr.swap(k1_arr);
        w_arr.swap(w1_arr);
    }
};

// 平均面矢量用于曲线网格上的导数变换。
struct Vector2 { float x,y; };

static inline Vector2 mean_face(const Mesh& m, size_t p, bool jf) {
    const auto& g=m.grid;
    const size_t i=p+p/m.nx;
    if (jf) return {float(0.5*(g.Sxj[p]+g.Sxj[p+m.nx])),float(0.5*(g.Syj[p]+g.Syj[p+m.nx]))};
    return {float(0.5*(g.Sxi[i]+g.Sxi[i+1])),float(0.5*(g.Syi[i]+g.Syi[i+1]))};
}

static inline float limited_flux(float f, float mass, float heat, float mu, float K, float D) {
    return std::min(f,std::min(0.2f*mass/std::max(2*mu,D),0.2f*heat/std::max(K,1e-30f)));
}

// Cache primitives and gradients once per cell, shared by all four faces.
// 先恢复单元状态并更新涡黏度，再逐面累加应力、热流和组分通量。
template<bool Curved>
static void turbulent_step(const Mesh& m, TimeStep dt, float wy, const MechParams& mp,
                           bool neq, const GpuTurbConfig& cfg, SST& sst, std::vector<Cell>& cells,
                           const Plane& Tv, const Plane& U, Plane& out) {
    const int nx=m.nx, ny=m.ny;
    const size_t n=m.n;
    const bool use_sst=!sst.k_arr.empty();
    #pragma omp parallel for schedule(static)
    for (size_t p=0; p<n; ++p) {
        auto& c=cells[p];
        c.q=gas_at<float>(mp,U,n,p,neq,Tv[p],c.Y);
        m.frame.local(c.q.u,c.q.v);
        c.lam=viscosity(Curved ? std::clamp(c.q.T,200.f,8000.f):c.q.T);
        c.dt=dt[p];
        c.h=m.h(p);
        c.y=m.wall(p);
    }
    if (use_sst) sst.advance<Curved>(m,cells,cfg,wy);

    const float invPr=1.f/float(cfg.Pr_t), invSc=1.f/float(cfg.Sc_t);
    #pragma omp parallel for schedule(static)
    for (int j=0; j<ny; ++j) {
        for (int i=0; i<nx; ++i) {
            const size_t p=size_t(j)*nx+i;
            auto& c=cells[p];
            const Neighbors nb(p,i,j,nx,ny);
            if constexpr (Curved) {
                const bool wall=!j && cfg.noslip_at(i);
                const float area=m.grid.area[p];
                const float di=(i && i+1<nx ? 0.5f:1.f)/area;
                const float dj=((j || wall) && j+1<ny ? 0.5f:1.f)/area;
                const auto g=gradient(cells,nb,di,dj,wall,cfg.noslip_at(i),wy);
                const auto a=mean_face(m,p,false), b=mean_face(m,p,true);
                c.grad={a.x*g.ux+b.x*g.uy,a.y*g.ux+b.y*g.uy,
                        a.x*g.vx+b.x*g.vy,a.y*g.vx+b.y*g.vy,
                        a.x*g.rx+b.x*g.ry,a.y*g.rx+b.y*g.ry};
            } else {
                c.grad=gradient(cells,nb,0.5f/c.h,0.5f/c.h,!j,cfg.noslip_at(i),wy);
            }
            if (!use_sst)
                c.mut=algebraic(c.q.rho,c.lam,c.h,c.y,c.grad,Curved ? c.q.a:std::sqrt(490.f*c.q.T),cfg);
            const float cp=Curved ? c.q.cv+c.q.R:1.4f*c.q.cv;
            c.conductivity=cp*(c.lam/0.72f+c.mut*invPr);
            c.D=c.mut*invSc;
        }
    }

    #pragma omp parallel for schedule(static)
    for (int j=0; j<ny; ++j) {
        for (int i=0; i<nx; ++i) {
            const size_t p=size_t(j)*nx+i;
            const auto& c=cells[p];
            if (m.frame.receptor(p)) {
                for (int k=0; k<NVAR; ++k) out[k*n+p]=U[k*n+p];
                continue;
            }
            const float mu=c.lam+c.mut, K=c.conductivity, rho=c.q.rho;
            const float u=c.q.u, v=c.q.v;
            const float mass=Curved ? float(m.grid.area[p])*rho:rho;
            double fac;
            if constexpr (Curved) {
                fac=1./m.grid.area[p];
            } else {
                const float nu=std::max(std::max(mu,c.D)/rho,K/std::max(rho*c.q.cv,1.f));
                const float dnum=c.dt*nu/(c.h*c.h);
                fac=c.dt*(dnum>0.2f ? 0.2f/dnum:1.f)/c.h;
            }
            double mx=0,my=0,E=0,ev=0,ds[NS]{};
            // 无滑移壁按相对速度求应力，能量方程计入移动壁面做功。
            if (!j && cfg.noslip_at(i)) {
                const auto f=Curved ? m.fj[i]:Face{0,1,1};
                float coeff=mu/c.y;
                if constexpr (Curved)
                    coeff=mu*limited_flux(c.dt*f.len/c.y,mass,mass*c.q.cv,mu,K,c.D);
                const float un=(u*f.x+(v-wy)*f.y)/3.f;
                mx-=coeff*(u+un*f.x);
                my-=coeff*(v-wy+un*f.y);
                E+=wy*my;
            }

            const Neighbors nb(p,i,j,nx,ny);
            const size_t ids[]={nb.l,nb.r,nb.b,nb.t};
            for (int d=0; d<4; ++d) {
                const size_t b=ids[d];
                if (b==p) continue;
                const auto& z=cells[b];
                const bool jf=d>=2;
                const int up=d%2, dir=up ? 1:-1;
                const auto& g=c.grad;
                const auto& h=z.grad;
                float fx,fy,coef;
                if constexpr (Curved) {
                    const Face f=jf ? m.fj[p+up*nx]:m.fi[p+j+up];
                    const float ax=dir*f.x, ay=dir*f.y;
                    const auto mc=mean_face(m,p,!jf), mb=mean_face(m,b,!jf);
                    const float dx=0.5f*(mc.y+mb.y),dy=-0.5f*(mc.x+mb.x);
                    const float dn=ax*dx+ay*dy, dist=std::max(std::abs(dn),1e-30f);
                    const float skew=std::copysign(1.f,dn)*(ax*dy-ay*dx);
                    const float massb=float(m.grid.area[b])*z.q.rho, mub=z.lam+z.mut;
                    coef=limited_flux(std::min(c.dt,z.dt)*f.len/dist,std::min(mass,massb),
                        std::min(mass*c.q.cv,massb*z.q.cv),std::max(mu,mub),
                        std::max(K,z.conductivity),std::max(c.D,z.D));
                    const float dut=0.5f*(ax*(g.uy+h.uy)-ay*(g.ux+h.ux));
                    const float dvt=0.5f*(ax*(g.vy+h.vy)-ay*(g.vx+h.vx));
                    const float du=z.q.u-u-skew*dut,dv=z.q.v-v-skew*dvt;
                    const float tn=(4*(ax*du+ay*dv)-2*dist*(ax*dvt-ay*dut))/3.f;
                    const float tt=ax*dv-ay*du+dist*(ax*dut+ay*dvt);
                    const float qmu=0.5f*coef*(mu+mub);
                    fx=qmu*(ax*tn-ay*tt);
                    fy=qmu*(ay*tn+ax*tt);
                } else {
                    coef=1/c.h;
                    const float du=(z.q.u-u)*dir*coef, dv=(z.q.v-v)*dir*coef;
                    const float ux=jf ? 0.5f*(g.ux+h.ux):du, vy=jf ? dv:0.5f*(g.vy+h.vy);
                    const float shear=jf ? du+0.5f*(g.vx+h.vx):dv+0.5f*(g.uy+h.uy);
                    const float tr=(2.f/3.f)*(ux+vy);
                    const float mf=dir*0.5f*(mu+z.lam+z.mut);
                    fx=mf*(jf ? shear:2*ux-tr);
                    fy=mf*(jf ? 2*vy-tr:shear);
                }
                mx+=fx;
                my+=fy;
                E+=0.5f*((u+z.q.u)*fx+(v+z.q.v)*fy+coef*(K+z.conductivity)*(z.q.T-c.q.T));
                const float qD=0.5f*coef*(c.D+z.D);
                if (qD==0) continue;
                if (neq) ev+=qD*(z.q.ev-c.q.ev);
                const float Tf=0.5f*(c.q.T+z.q.T);
                float enthalpy=0;
                for (int s=0; s<NS; ++s) {
                    const float flux=qD*(z.Y[s]-c.Y[s]);
                    ds[s]+=flux;
                    if constexpr (Curved) {
                        const auto& sp=mp.sp[s];
                        float hs=float(sp.hf0)+float(sp.cv_tr+sp.R)*Tf;
                        if (!neq && flux!=0) hs+=species_ev(sp,Tf);
                        enthalpy+=hs*flux;
                    }
                }
                E+=enthalpy;
            }
            double old=0,sum=0;
            for (int s=0; s<NS; ++s) {
                const double rs=U[s*n+p];
                old+=std::max(rs,0.);
                ds[s]=std::max(rs+fac*ds[s],0.);
                sum+=ds[s];
            }
            const double scale=sum>1e-30 ? old/sum:1.;
            for (int s=0; s<NS; ++s) out[s*n+p]=ds[s]*scale;
            m.frame.world(mx,my);
            out[IDX_RHOU*n+p]=U[IDX_RHOU*n+p]+fac*mx;
            out[IDX_RHOV*n+p]=U[IDX_RHOV*n+p]+fac*my;
            out[IDX_RHOE*n+p]=U[IDX_RHOE*n+p]+fac*(Curved ? E+ev:E);
            out[IDX_RHOEV*n+p]=neq ? std::max(U[IDX_RHOEV*n+p]+fac*ev,0.):U[IDX_RHOEV*n+p];
        }
    }
}

// 独立扩散步只处理笛卡尔网格的内部面。
static void species_diffusion_cpu(
    int nx, int ny, double dt_global, double inv_dx,
    bool use_lts, const std::vector<double>& dt_cell,
    const MechParams& mp, bool is_neq, double le_override,
    const std::vector<double>& Tv_hint,
    const std::vector<double>& U_in, std::vector<double>& U_out) {
    const std::size_t n = static_cast<std::size_t>(nx) * ny;
    const int di[4] = {1, -1, 0, 0};
    const int dj[4] = {0, 0, 1, -1};
    #pragma omp parallel for schedule(static)
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            std::size_t idx = static_cast<std::size_t>(j) * nx + i;
            double Uc[NVAR], YC[NS], TC = 1000.0, TvC = 1000.0;
            for (int k = 0; k < NVAR; ++k) Uc[k] = U_in[static_cast<std::size_t>(k) * n + idx];
            fast_cell_Y_T(mp, Uc, Tv_hint[idx], is_neq, YC, TC, TvC);
            double dU[NS]{}, dE = 0.0, dev = 0.0;
            for (int dir = 0; dir < 4; ++dir) {
                int ni = i + di[dir], nj = j + dj[dir];
                if (ni < 0 || ni >= nx || nj < 0 || nj >= ny) continue;
                std::size_t id = static_cast<std::size_t>(nj) * nx + ni;
                double Unb[NVAR], YN[NS], TN = 1000.0, TvN = 1000.0;
                for (int k = 0; k < NVAR; ++k) Unb[k] = U_in[static_cast<std::size_t>(k) * n + id];
                fast_cell_Y_T(mp, Unb, Tv_hint[id], is_neq, YN, TN, TvN);
                add_fick_inward_flux(mp, is_neq, le_override, inv_dx, YC, TC, TvC, YN, TN, TvN, dU, dE, dev);
            }
            double fac = (use_lts ? dt_cell[idx] : dt_global) * inv_dx;
            double rho_old = 0.0, rho_new = 0.0, Un[NS];
            for (int s = 0; s < NS; ++s) {
                rho_old += Uc[s];
                double v = Uc[s] + fac * dU[s];
                if (v < 0.0) v = 0.0;
                Un[s] = v;
                rho_new += v;
            }
            double scale = (rho_new > 1e-30) ? (rho_old / rho_new) : 1.0;
            for (int s = 0; s < NS; ++s) U_out[static_cast<std::size_t>(s) * n + idx] = Un[s] * scale;
            U_out[IDX_RHOU  * n + idx] = Uc[IDX_RHOU];
            U_out[IDX_RHOV * n + idx] = Uc[IDX_RHOV];
            U_out[IDX_RHOE * n + idx] = Uc[IDX_RHOE] + fac * dE;
            double ev_new = is_neq ? (Uc[IDX_RHOEV] + fac * dev) : Uc[IDX_RHOEV];
            if (ev_new < 0.0) ev_new = 0.0;
            U_out[IDX_RHOEV * n + idx] = ev_new;
        }
    }
}

// 按局部网格尺度和相对速度求稳定步长，同时记录压力峰值。
static double cfl_step(const Mesh& m, const SimConfig& cfg, const MechParams& mp, double wy,
                       const Plane& U, Plane& Tv, Plane& pmax, Plane& local) {
    double dt=std::numeric_limits<double>::max();
    #pragma omp parallel for schedule(static) reduction(min:dt)
    for (size_t p=0; p<m.n; ++p) {
        const auto q=gas_at<double>(mp,U,m.n,p,cfg.is_neq,Tv[p]);
        if (!cfg.is_neq) Tv[p]=q.T;
        pmax[p]=std::max(pmax[p],q.rho*q.R*q.T);
        const double h=m.h(p);
        double speed=std::abs(q.u)+std::abs(q.v-wy)+2*q.a;
        if (cfg.use_diffusion && !m.curved())
            speed=std::max(speed,4*max_species_diffusivity(q.rho,q.T,cfg.lewis_num)/h);
        const double d=std::min(cfg.cfl*h/std::max(speed,1.), cfg.dt_max);
        if (cfg.use_lts) local[p]=d;
        dt=std::min(dt,d);
    }
    return dt;
}

// 活动列表只存需处理源项的单元编号，stiff 统计首个化学子步未完成的单元。
struct Sources {
    std::vector<std::size_t> active_cells;
    size_t active=0, stiff=0;
    bool independent_tv = false;

    // 分块筛选高温单元，重叠网格还要排除洞区和插值带。
    void filter(const MechParams& mp, bool neq, const Plane& U, const std::vector<int>& mask) {
        const size_t n=U.size()/NVAR;
        active_cells.resize(n);
        size_t count=0;
        // Compact in blocks to avoid a critical section or atomic per active cell.
        constexpr size_t block=256;
        #pragma omp parallel for schedule(static)
        for (size_t start=0; start<n; start+=block) {
            size_t ids[block], used=0;
            for (size_t p=start; p<std::min(start+block,n); ++p) {
                if (!mask.empty() && mask[p]!=1) continue;
                double rho=0, cv=0, hf=0;
                for (int s=0; s<NS; ++s) {
                    const double rs=std::max(U[s*n+p],0.);
                    rho+=rs;
                    cv+=rs*mp.sp[s].cv_tr;
                    hf+=rs*mp.sp[s].hf0;
                }
                const double ru=U[IDX_RHOU*n+p], rv=U[IDX_RHOV*n+p];
                const double ke=0.5*(ru*ru+rv*rv)/std::max(rho,1e-12);
                const double T_est=(U[IDX_RHOE*n+p]-ke-hf-(neq ? U[IDX_RHOEV*n+p]:0.))/std::max(cv,1e-12);
                // The radical indices and cold-gas cutoff apply only to H2/air.
                if (independent_tv || !ODW_USE_REDUCED_H2_SOLVER || T_est>450. || U[n+p]+U[3*n+p]+U[4*n+p]>1e-9)
                    ids[used++]=p;
            }
            if (used) {
                size_t pos;
                #pragma omp atomic capture
                { pos=count; count+=used; }
                std::copy_n(ids,used,active_cells.data()+pos);
            }
        }
        active=count;
    }

    // Use a separate pass so algebraic PaSR reads all neighboring velocities
    // before chemistry updates any of their species densities.
    // 先统一求混合时间，避免读取已被其他线程更新的相邻状态。
    void mixing_times(const Mesh& m, const MechParams& mp, bool neq, const Plane& U,
                      const Plane& Tv, const GpuTurbConfig& cfg, const PaSRConfig& pasr,
                      const SST& sst, std::vector<float>& tau_m) const {
        #pragma omp parallel for schedule(static)
        for (size_t a=0; a<active; ++a) {
            const size_t p=active_cells[a];
            const auto q=gas_at<float>(mp,U,m.n,p,neq,Tv[p]);
            const float lam=viscosity(q.T);
            if (!sst.k_arr.empty()) {
                tau_m[p]=pasr_tau_mix_sst_f32(sst.k_arr[p],sst.w_arr[p],lam/q.rho,pasr.C_mix);
                continue;
            }
            auto flow=[&](size_t b) {
                float rho=0;
                for (int s=0; s<NS; ++s) rho+=std::max(float(U[s*m.n+b]),0.f);
                rho=std::max(rho,1e-10f);
                struct Velocity { float rho,u,v; };
                return Velocity{rho,float(U[IDX_RHOU*m.n+b])/rho,float(U[IDX_RHOV*m.n+b])/rho};
            };
            const Neighbors nb(p,p%m.nx,p/m.nx,m.nx,m.ny);
            const auto l=flow(nb.l), r=flow(nb.r), b=flow(nb.b), t=flow(nb.t);
            const float h=m.h(p), half=0.5f/h;
            const Gradient g{(r.u-l.u)*half,(t.u-b.u)*half,(r.v-l.v)*half,(t.v-b.v)*half,
                             (r.rho-l.rho)*half,(t.rho-b.rho)*half};
            const float mut=algebraic(q.rho,lam,h,m.wall(p),g,std::sqrt(490.f*q.T),cfg);
            tau_m[p]=pasr_tau_mix_alg_f32(q.rho,lam,mut,g.strain(),pasr.C_mix);
        }
    }

    // 双温模式先做 V-T 弛豫，再按剩余时间推进化学反应。
    void advance(const MechParams& mp, const WuVtTableHost& vt, bool neq, TimeStep dt,
                 Plane& U, Plane& Tv, const std::vector<float>& tau_m, float kmin,
                 int step, double time, bool foreground = false) {
        const size_t count=active, n=Tv.size();
        size_t stiff_count=0, failed=n;
        #pragma omp parallel for schedule(dynamic, 32) reduction(+:stiff_count) reduction(min:failed) if(count>32)
        for (size_t a=0; a<count; ++a) {
            const size_t idx=active_cells[a];
            double state[NVAR];
            for (int k=0; k<NVAR; ++k) state[k]=U[k*n+idx];
            double remaining=dt[idx];
            if (neq) advance_vt_cell_v4(mp,vt.meta,vt.table.data(),state,remaining,Tv[idx]);
            const float tau=tau_m.empty() ? 0.0f:tau_m[idx];
            for (int sub=0; sub<16 && remaining>1e-18; ++sub) {
                remaining=advance_chem_single_substep(mp,state,remaining,neq,sub==15,Tv[idx],tau,kmin);
                if (sub==0 && remaining>1e-18) ++stiff_count;
            }
            if (!(remaining >= 0.)) {
                failed = std::min(failed, idx);
                continue;
            }
            for (int s=0; s<NS; ++s) U[s*n+idx]=state[s];
            if (neq) U[IDX_RHOEV*n+idx]=state[IDX_RHOEV];
        }
        if (failed < n)
            throw reliability::divergence(failed, step, time, foreground ?
                "foreground implicit chemistry solve failed" : "implicit chemistry solve failed");
        stiff=stiff_count;
    }
};

// 沿给定高度查找密度梯度峰值，并输出波后采样点的状态。
static void probe(std::ostream& file, const Mesh& m, double y, const MechParams& mp,
                  bool neq, const Plane& U, const Plane& Tv) {
    if (m.nx<3 || m.ny<3) { file << ",0,0,0,0"; return; }
    int j=std::clamp(int(std::round(y/m.dx)),1,m.ny-2);
    auto density=[&](size_t p) {
        double r=0;
        for (int s=0; s<NS; ++s) r+=U[s*m.n+p];
        return r;
    };
    auto grad=[&](int i) {
        size_t p=size_t(j)*m.nx+i;
        return std::hypot(density(p+1)-density(p-1),density(p+m.nx)-density(p-m.nx));
    };
    int peak=1;
    double high=0;
    for (int i=1; i<m.nx-1; ++i) {
        double g=grad(i);
        if (g>high) { high=g; peak=i; }
    }
    for (int i=peak+1; i<m.nx-1; ++i)
        if (grad(i)<high/3) { peak=i; break; }
    const size_t p=size_t(j)*m.nx+peak;
    double state[NVAR],rho,Y[NS],u,v,P,T=1000,tv=Tv[p],a;
    for (int k=0; k<NVAR; ++k) state[k]=U[k*m.n+p];
    conserved_to_primitive(mp,state,neq,rho,Y,u,v,P,T,tv,a);
    file << ',' << (peak+0.5)*m.dx << ',' << P << ',' << T << ',' << T-tv;
    if constexpr (!ODW_USE_REDUCED_H2_SOLVER)
        for (double y : Y) file << ',' << y;
}

// 汇总温度、压力和非有限值计数，有异常时终止计算。
static void report(const MechParams& mp, bool neq, const Plane& U, const Plane& Tv, Plane& pmax,
                   const SST& sst, const std::vector<float>& tau_m, const Sources& sources,
                   int step, int first, double t, double dt, double wall, std::chrono::steady_clock::time_point begin) {
    const size_t n=Tv.size();
    constexpr int report_species = ODW_USE_REDUCED_H2_SOLVER ? 5 : 0;
    double maxT=0,maxDiff=0,maxY=0;
    size_t bad = 0, first_bad = n;
#pragma omp parallel for reduction(max : maxT, maxDiff, maxY) reduction(+ : bad) reduction(min : first_bad)
    for (size_t p=0; p<n; ++p) {
        double state[NVAR],rho,Y[NS],u,v,P,T=1000,tv=Tv[p],a;
        bool ok=std::isfinite(tv);
        for (int k=0; k<NVAR; ++k) {
            state[k]=U[k*n+p];
            ok &= std::isfinite(state[k]);
        }
        if (!sst.k_arr.empty()) ok &= std::isfinite(sst.k_arr[p]) && std::isfinite(sst.w_arr[p]);
        if (!tau_m.empty()) ok &= std::isfinite(tau_m[p]);
        conserved_to_primitive(mp,state,neq,rho,Y,u,v,P,T,tv,a);
        pmax[p]=std::max(pmax[p],P);
        if (!ok || !std::isfinite(T) || !std::isfinite(tv) || !std::isfinite(P) || !std::isfinite(pmax[p]) ||
            !std::isfinite(a) || P <= 0) {
            ++bad;
            first_bad = std::min(first_bad, p);
        }
        maxT=std::max(maxT,T);
        maxDiff=std::max(maxDiff,T-tv);
        maxY=std::max(maxY,Y[report_species]);
    }
    double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();
    std::cout << "step=" << step << std::defaultfloat << std::setprecision(12) << " t=" << t*1e6
              << " us dt=" << std::fixed << std::setprecision(3) << dt*1e9 << " ns active=" << 100.*sources.active/n
              << "% stiff=" << 100.*sources.stiff/n << "% maxT=" << maxT
              << " K max(T-Tv)=" << maxDiff << " K maxY_" << SPECIES_NAMES[report_species]
              << "=" << std::setprecision(6) << maxY
              << " y_wall=" << wall*1e6 << "um nonfinite_cells=" << bad
              << " (" << ms/(step - first) << " ms/step)\n";
    if (bad || !std::isfinite(t) || !std::isfinite(wall))
        throw reliability::divergence(bad ? first_bad : 0, step, t);
}

// Cartesian overset background and a rotated, subcycled foreground. Both
// keep world-frame momentum, so HLLC can use the rotated face normals directly.
// 前景单独推进对流和源项，与背景交换守恒量及振动温度。
struct Overset {
    enum { hole=0, field=1, fringe=2 };
    // 每行保存一个接收单元、四个供体单元及双线性权重。
    struct Stencil {
        size_t dst, src[4];
        double w[4];
    };
    CurvilinearGridHost grid;
    double dx=0;
    int substeps=1;
    std::vector<int> bg_mask, fg_mask;
    std::vector<Stencil> donors, receivers, holes;
    Plane U,U1,Tv,pmax;
    Sources sources;
    Face fi{},fj{};
    std::optional<Mesh> transport;
    SST sst;
    std::vector<Cell> cells;
    std::vector<float> tau_m;
    GpuTurbConfig tcfg;

    static Stencil stencil(size_t dst, double x, double y, double h, int nx, int ny) {
        const double a=std::clamp(x/h-0.5,0.,nx-1.), b=std::clamp(y/h-0.5,0.,ny-1.);
        const int i=int(a), j=int(b);
        const double s=a-i,t=b-j;
        const size_t p=size_t(j)*nx+i, r=p+(i+1<nx), stride=j+1<ny ? nx:0;
        return {dst,{p,r,p+stride,r+stride},{(1-s)*(1-t),s*(1-t),(1-s)*t,s*t}};
    }

    static void repair(Plane& state, size_t n, size_t p) {
        double rho=0,sum=0;
        for (int s=0; s<NS; ++s) {
            double& v=state[s*n+p];
            rho+=v;
            v=std::max(v,0.);
            sum+=v;
        }
        rho=std::max(rho,1e-10);
        if (sum==0) state[(NS-1)*n+p]=rho;
        else if (sum!=rho)
            for (int s=0; s<NS; ++s) state[s*n+p]*=rho/sum;
        state[IDX_RHOEV*n+p]=std::max(state[IDX_RHOEV*n+p],0.);
    }

    static void exchange(const std::vector<Stencil>& list, const Plane& src, const Plane& tv,
                         Plane& dst, Plane& hint, const SST& from, SST& to) {
        #pragma omp parallel for schedule(static)
        for (size_t a=0; a<list.size(); ++a) {
            const auto& st=list[a];
            auto sample=[&](const auto* data) {
                double v=0;
                for (int d=0; d<4; ++d)
                    if (st.w[d]>0) v+=data[st.src[d]]*st.w[d];
                return v;
            };
            for (int k=0; k<NVAR; ++k)
                dst[k*hint.size()+st.dst]=sample(src.data()+k*tv.size());
            hint[st.dst]=sample(tv.data());
            if (!from.k_arr.empty()) {
                to.k_arr[st.dst]=sample(from.k_arr.data());
                to.w_arr[st.dst]=sample(from.w_arr.data());
            }
            repair(dst,hint.size(),st.dst);
        }
    }

    // 初始化时建立双向插值关系，洞区另存一份仅在输出前使用的映射。
    void init(const Mesh& bg, const SimConfig& cfg, const double* initial,
              const SST& background, GpuTurbConfig model, const PaSRConfig& pasr) {
        dx=cfg.ov_dx>0 ? cfg.ov_dx:0.5*bg.dx;
        const int nx=grid.nx=Mesh::dimension(cfg.ov_lx/dx);
        const int ny=grid.ny=Mesh::dimension(cfg.ov_ly/dx);
        const size_t n=size_t(nx)*ny;
        if (n>Plane().max_size()/NVAR) throw std::invalid_argument("Overset grid too large");
        substeps=Mesh::dimension(std::ceil(bg.dx/dx));
        const double angle=cfg.ov_alpha*std::acos(-1.)/180.;
        const double c=std::cos(angle), s=std::sin(angle);
        fi={float(c),float(s),1};
        fj={float(-s),float(c),1};
        for (int j=0; j<=ny; ++j)
            for (int i=0; i<=nx; ++i) {
                grid.x_node.push_back(cfg.ov_x0+dx*(i*c-j*s));
                grid.y_node.push_back(cfg.ov_y0+dx*(i*s+j*c));
            }
        if (!curvilinear_detail::compute_metrics(grid,"overset"))
            throw std::invalid_argument("Invalid overset geometry");
        bg_mask.resize(bg.n,field);
        for (size_t p=0; p<bg.n; ++p) {
            const double x=(p%bg.nx+0.5)*bg.dx-cfg.ov_x0, y=(p/bg.nx+0.5)*bg.dx-cfg.ov_y0;
            const double a=x*c+y*s,b=y*c-x*s;
            const double edge=std::min({a,b,nx*dx-a,ny*dx-b});
            if (edge<dx) continue;
            bg_mask[p]=edge>3*dx ? hole:fringe;
            (bg_mask[p]==hole ? holes:receivers).push_back(stencil(p,a,b,dx,nx,ny));
        }
        fg_mask.resize(n,field);
        for (size_t p=0; p<n; ++p) {
            const int i=p%nx,j=p/nx;
            if ((i>=2 && i<nx-2 && j>=2 && j<ny-2) || (j<2 && grid.yc[p]<dx)) continue;
            fg_mask[p]=fringe;
            auto st=stencil(p,grid.xc[p],grid.yc[p],bg.dx,bg.nx,bg.ny);
            double sum=0;
            for (int d=0; d<4; ++d) {
                if (bg_mask[st.src[d]]==hole) st.w[d]=0;
                sum+=st.w[d];
            }
            if (sum==0) continue;
            for (auto& w:st.w) w/=sum;
            donors.push_back(st);
        }
        if (cfg.run.dry) return;
        if (!background.k_arr.empty()) {
            sst.kin=background.kin;
            sst.win=background.win;
            sst.init(n);
            tcfg=model;
            tcfg.i_wedge=wedge_start(nx,dx,grid,cfg.wedge_x);
            transport.emplace(nx,ny,dx,TransportFrame{fg_mask.data(),fi.x,fi.y});
            transport->grid.y_wall=grid.yc;
            for (double& y:transport->grid.y_wall) y=std::max(y,0.5*dx);
            cells.resize(n);
            if (pasr.enabled) tau_m.resize(n);
        }
        U.resize(n*NVAR);
        U1.resize(n*NVAR);
        Tv.assign(n,cfg.initial_tv());
        sources.independent_tv = cfg.independent_tv();
        pmax.assign(n,cfg.p1);
        for (int k=0; k<NVAR; ++k) std::fill_n(U.data()+k*n,n,initial[k]);
    }

    void advance(const MechParams& mp, const WuVtTableHost& vt, bool neq, bool chem, float wy,
                 double global, Plane& bg, Plane& hint, SST& background, const PaSRConfig& pasr,
                 int step, double time) {
        const size_t n=Tv.size();
        const int nx=grid.nx,ny=grid.ny;
        const double dt=global/substeps;
        // 每个子步先接收背景数据，RK2 只推进前景计算区。
        for (int sub=0; sub<substeps; ++sub) {
            exchange(donors,bg,hint,U,Tv,background,sst);
            for (int stage=1; stage<=2; ++stage) {
                const Plane& src=stage==1 ? U:U1;
                Plane& dst=stage==1 ? U1:U;
                #pragma omp parallel for schedule(static)
                for (size_t p=0; p<n; ++p) {
                    if (fg_mask[p]==fringe) {
                        if (stage==1) for (int k=0; k<NVAR; ++k) U1[k*n+p]=U[k*n+p];
                        continue;
                    }
                    const int i=p%nx,j=p/nx;
                    double div[NVAR]{};
                    for (int d=0; d<4; ++d) {
                        const bool jf=d>=2;
                        const int up=d%2;
                        State q[4],flux;
                        for (int a=0; a<4; ++a) {
                            int x=jf ? i:std::clamp(i+up+a-2,0,nx-1);
                            int y=jf ? std::clamp(j+up+a-2,0,ny-1):j;
                            const size_t b=size_t(y)*nx+x;
                            for (int k=0; k<NVAR; ++k) q[a][k]=src[k*n+b];
                        }
                        // 前景下沿贴近物理底壁时，改用壁面镜像求通量。
                        bool wall=d==2 && !j && grid.yc[p]<dx;
                        if (wall) reflect(q[1],fj,wy);
                        riemann<true>(mp,neq,wy,jf ? fj:fi,q+2,1,wall,flux);
                        for (int k=0; k<NVAR; ++k) div[k]+=up ? flux[k]:-flux[k];
                    }
                    for (int k=0; k<NVAR; ++k) {
                        size_t off=k*n+p;
                        double next=src[off]-(dt/dx)*div[k];
                        dst[off]=stage==1 ? next:0.5*(U[off]+next);
                    }
                    repair(dst,n,p);
                    if (stage==2) {
                        auto q=gas_at<double>(mp,U,n,p,neq,Tv[p]);
                        pmax[p]=std::max(pmax[p],q.rho*q.R*q.T);
                    }
                }
            }
            if (transport) {
                turbulent_step<false>(*transport,{dt,nullptr},wy,mp,neq,tcfg,sst,cells,Tv,U,U1);
                U.swap(U1);
            }
            if (chem) {
                sources.filter(mp,neq,U,fg_mask);
                if (!tau_m.empty())
                    sources.mixing_times(*transport,mp,neq,U,Tv,tcfg,pasr,sst,tau_m);
                sources.advance(mp,vt,neq,{dt,nullptr},U,Tv,tau_m,pasr.kappa_min,step,time,true);
            }
        }
        exchange(receivers,U,Tv,bg,hint,sst,background);
    }

};

int main(int argc, char** argv) try {
    if (argc > 1 && (std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h"))
        return odw2d::print_help(argv[0], false);
    auto options = parse_options_2d(argc, argv);
    auto& cfg = options.cfg;
    auto& tcfg = options.tcfg;
    const auto& pasr = options.pasr;
    const int mode = options.mode;
    SST sst;
    sst.kin = options.kin;
    sst.win = options.win;
    const Mesh mesh(cfg);
    tcfg.i_wedge=wedge_start(mesh.nx, cfg.dx, mesh.grid, cfg.wedge_x);
    tcfg.top_outflow=cfg.top_outflow;
    const size_t n=mesh.n;
    if (mesh.curved() && cfg.use_diffusion)
        std::cerr << "Separate Fick diffusion is Cartesian only, as in the GPU solver.\n";
    const MechParams mp=cfg.mechanism();
    WuVtTableHost vt;
    if (cfg.chem) vt.build(mp);
    double initial[NVAR];
    compute_inflow_conserved(mp,cfg,initial);
    State inflow;
    const auto profile = cfg.inflow.view();
    const auto face_y = profile.active() ? inlet_face_y(mesh.nx, mesh.ny, cfg.dx, mesh.grid) : Plane{};
    std::vector<State> faces(face_y.size());
    Overset ov;
    // 二维前景插值依赖等距背景，读入 Plot3D 时停用重叠网格。
    if (mesh.curved() && cfg.use_overset) {
        std::cerr << "Disabling overset on a Plot3D background.\n";
        cfg.use_overset=false;
    }
    if (mode == 2 && !cfg.run.dry) sst.init(n);
    if (cfg.use_overset) ov.init(mesh,cfg,initial,sst,tcfg,pasr);
    const size_t nf = size_t(ov.grid.nx) * ov.grid.ny;
    auto grid_bytes = [](const CurvilinearGridHost& g) {
        return (2 * g.x_node.size() + 5 * g.area.size() + 3 * (g.Sxi.size() + g.Sxj.size())) * sizeof(double);
    };
    // Persistent grid/solver arrays, including the full chemistry work list.
    size_t bytes = vt.bytes() + cfg.inflow.table.size() * sizeof(InflowPoint) + grid_bytes(mesh.grid) +
                   grid_bytes(ov.grid) + (mesh.fi.size() + mesh.fj.size()) * sizeof(Face) +
                   (ov.holes.size() + ov.donors.size() + ov.receivers.size()) * sizeof(Overset::Stencil) +
                   (ov.bg_mask.size() + ov.fg_mask.size()) * sizeof(int) +
                   faces.size() * (sizeof(State) + sizeof(double)) +
                   (n + nf) * ((2 * NVAR + 2) * sizeof(double) + (cfg.chem ? sizeof(size_t) : 0));
    if (mode == 2)
        bytes += (n + nf) * (4 * sizeof(float) + sizeof(SSTLocal)) + nf * (sizeof(Cell) + sizeof(double));
    if (tcfg.enabled || tcfg.noslip_wall) bytes += n * sizeof(Cell);
    if (pasr.enabled) bytes += (n + (mode == 2 ? nf : 0)) * sizeof(float);
    if (cfg.use_lts) bytes += n * sizeof(double);
    restart::Checkpoint cp(layout2d(options, mesh.nx, mesh.ny, ov.grid.nx, ov.grid.ny, mesh.grid, mp));
    if (!cfg.run.load.empty() || !cfg.run.save.empty()) bytes += 2 * cp.layout.count() * sizeof(double);
    reliability::PointLog points(cfg.run, 2);
    reliability::Performance perf("odw2d_cpu", n + nf,
                                  bytes + points.bytes() + reliability::History::bytes(cfg.run, n));
    cp.initialize(cfg);
    auto fg_centre = [&](size_t i, double& x, double& y) { x = ov.grid.xc[i]; y = ov.grid.yc[i]; };
    locate_points_2d(points, cfg, mesh.grid, mesh.nx, n, nf, fg_centre, [&](size_t i, bool fg) {
        return (fg ? ov.fg_mask : ov.bg_mask)[i] == Overset::field;
    });
    if (cfg.run.dry) {
        initial_2d(cfg, mp, mesh.grid, mesh.nx, n, nf, fg_centre);
        perf.preflight();
        return 0;
    }
    Plane U(n * NVAR), U1(n * NVAR), Tv(n, cfg.initial_tv()), pmax(n, cfg.p1), local(cfg.use_lts ? n : 0);
    for (int k = 0; k < NVAR; ++k) {
        inflow[k] = float(initial[k]);
        std::fill_n(U.data() + k * n, n, initial[k]);
    }
    initial_2d(cfg, mp, mesh.grid, mesh.nx, n, nf, fg_centre,
               {U.data(), Tv.data(), pmax.data()}, {ov.U.data(), ov.Tv.data(), ov.pmax.data()});
    std::vector<Cell> cells(tcfg.enabled || tcfg.noslip_wall ? n:0);
    std::vector<float> tau_m(pasr.enabled ? n:0);
    Sources sources;
    sources.independent_tv = cfg.independent_tv();
    const bool moving=cfg.move_vy!=0 || cfg.move_amp!=0;
    std::cout << "ODW2D CPU V4 (" << (cfg.is_neq ? "NEQ":"EQ")
              << (cfg.use_diffusion && !mesh.curved() ? ", Fick-Diff":"")
              << (cfg.use_lts ? ", LTS":", Global-dt")
              << (moving ? ", ALE-Moving":"") << (mesh.curved() ? ", Plot3D-Curvilinear":"")
              << (cfg.use_overset ? ", Overset-2D":"")
              << (mode==2 ? ", kOmegaSST":mode==1 ? ", AlgTurb":", Laminar")
              << (tcfg.enabled && tcfg.use_pysr ? "+PySR":"")
              << (pasr.enabled ? ", PaSR":"") << ") grid=" << mesh.nx << "x" << mesh.ny << "\n";

    const std::string prefix=cfg.out_prefix+(cfg.is_neq ? "_neq":"_eq");
    std::ofstream probes;
    if (!mesh.curved() && !cfg.run.init_only) {
        probes.open(prefix+"_probes.csv");
        if (!probes) throw std::runtime_error("Cannot open probe output");
        output::probe_header(probes);
    }
    double t=0,y_wall=0,cfl_dt=0;
    double next_snap=cfg.snap_interval>0 ? cfg.snap_interval:std::numeric_limits<double>::infinity();
    int step=0,snap=0;
    auto transfer = [&](restart::Frame& f, bool load) {
        size_t pos = 0;
        if (!load) {
            f.data.clear();
            f.data.reserve(cp.layout.count());
            f.time = t;
            f.wall = y_wall;
            f.step = step;
        } else {
            t = f.time;
            y_wall = f.wall;
            step = f.step;
        }
        fields2d(f, load, pos, n, U.data(), Tv.data(), pmax.data(), sst.k_arr.data(), sst.w_arr.data());
        if (nf)
            fields2d(f, load, pos, nf, ov.U.data(), ov.Tv.data(), ov.pmax.data(), ov.sst.k_arr.data(),
                     ov.sst.w_arr.data());
    };
    auto validate = [&](const Plane& u, const Plane& tv, const SST& model) {
        size_t bad = tv.size();
#pragma omp parallel for reduction(min : bad)
        for (size_t i = 0; i < tv.size(); ++i)
            if (!healthy2d(mp, cfg.is_neq, tv.size(), i, u.data(), tv.data(), model.k_arr.data(),
                           model.w_arr.data()))
                bad = std::min(bad, i);
        if (bad < tv.size()) throw reliability::divergence(bad, step, t);
    };
    if (!cfg.run.load.empty()) {
        transfer(cp.current, true);
    }
    validate(U, Tv, sst);
    reliability::History log;
    log.open(cfg.run, n);
    points.open(cfg.run);
    auto sample = [&](bool endpoint = true) {
        if (endpoint || cfg.run.history_due(step))
            log.sample(step, t, History2D{&mp, U.data(), Tv.data(), mesh.curved() ? mesh.grid.area.data() : nullptr,
                                         n, cfg.dx, cfg.is_neq});
        if (endpoint || cfg.run.point_due(step))
            points.sample(step, t, y_wall, Points2D{&mp, U.data(), ov.U.data(), Tv.data(), ov.Tv.data(),
                                                  n, nf, cfg.is_neq});
    };
    sample();
    if (cfg.run.conservation) totals2d("initial", U.data(), n, cfg.dx, mesh.grid);
    reliability::RunControl control(cfg.run, cfg.t_end, cfg.max_steps, step, t);
    if (control.running() && !cfg.run.load.empty()) transfer(cp.previous, true);
    if (cfg.snap_interval > 0) next_snap = (std::floor(t / cfg.snap_interval) + 1) * cfg.snap_interval;
    const int first = step;
    auto checkpoint = [&] {
        transfer(cp.current, false);
        cp.save(cfg.run.save);
    };
    auto write_snapshot = [&](const std::string& suffix) {
        cfg.check_snapshot(prefix, suffix, cfg.use_overset);
        output::Tecplot dat(cfg.tecplot, prefix + suffix, t);
        auto diagnostics = [&](size_t i) -> output::Turbulence {
            if (mode != 2) return {};
            return {sst.k_arr[i], sst.w_arr[i], cfg.run.init_only ? 0.f : cells[i].mut};
        };
        output::zone2d(dat, prefix + suffix, false, cfg, mp, mesh.nx, mesh.ny, mesh.grid, y_wall, U,
                       pmax, ov.bg_mask, diagnostics, pasr.enabled && !cfg.run.init_only ? tau_m.data() : nullptr,
                       pasr.kappa_min);
        if (cfg.use_overset) {
            auto foreground = [&](size_t i) -> output::Turbulence {
                if (!ov.transport) return {};
                return {ov.sst.k_arr[i], ov.sst.w_arr[i], cfg.run.init_only ? 0.f : ov.cells[i].mut};
            };
            output::zone2d(dat, prefix + "_fg" + suffix, true, cfg, mp, ov.grid.nx, ov.grid.ny,
                           ov.grid, y_wall, ov.U, ov.pmax, ov.fg_mask, foreground,
                           ov.tau_m.empty() || cfg.run.init_only ? nullptr : ov.tau_m.data(), pasr.kappa_min);
        }
        dat.close();
        if (cfg.tecplot) std::cout << "  -> Wrote " << prefix + suffix << ".dat\n";
    };
    if (cfg.run.init_only && cfg.write_fields()) write_snapshot("_init");
    const auto start=std::chrono::steady_clock::now();
    // 每步先确定网格速度和步长，再推进输运、网格交换和化学源项。
    // A local step can hit tend before the global minimum does.
    bool clipped = false;
    while (control.running()) {
        if (!cfg.run.save.empty() && !clipped && step % 10 == 0) transfer(cp.previous, false);
        const double wy=eval_mesh_vy(cfg,t);
        // Use the GPU's ten-step CFL cadence except when mesh speed varies.
        if (step%10==0 || cfg.move_amp!=0)
            cfl_dt=cfl_step(mesh,cfg,mp,wy,U,Tv,pmax,local);
        const double remaining=cfg.t_end-t;
        const double global=std::min(cfl_dt,remaining);
        if (cfg.use_lts)
            for (auto& h : local) {
                clipped |= h > remaining;
                h = std::min(h, remaining);
            }
        if (!(global>0 && std::isfinite(global) && t+global>t))
            throw std::runtime_error("Invalid CFL time step");
        const TimeStep dt{global,cfg.use_lts ? local.data():nullptr};
        // 定常剖面只在首步采样，非定常剖面每步更新一次。
        if (profile.active() && (step == first || profile.unsteady())) {
            for (size_t f = 0; f < faces.size(); ++f) {
                double u[NVAR];
                auto q = profile.sample(face_y[f], t, cfg.Ly, base_inflow(cfg));
                inflow_conserved(mp, q, cfg.is_neq, cfg.theta_deg, u);
                std::copy_n(u, NVAR, faces[f].begin());
            }
        }
        if (mesh.curved())
            convection<true>(mesh, dt, wy, mp, cfg.is_neq, inflow, U, U1,
                             faces.empty() ? nullptr : faces.data(), cfg.top_outflow);
        else
            convection<false>(mesh, dt, wy, mp, cfg.is_neq, inflow, U, U1,
                              faces.empty() ? nullptr : faces.data(), cfg.top_outflow);
        // 黏性和独立扩散均写入另一套数组，计算完成后交换指针。
        if (tcfg.enabled || tcfg.noslip_wall) {
            if (mesh.curved()) turbulent_step<true>(mesh,dt,wy,mp,cfg.is_neq,tcfg,sst,cells,Tv,U,U1);
            else turbulent_step<false>(mesh,dt,wy,mp,cfg.is_neq,tcfg,sst,cells,Tv,U,U1);
            U.swap(U1);
        }
        if (cfg.use_diffusion && !mesh.curved()) {
            species_diffusion_cpu(mesh.nx,mesh.ny,global,1/cfg.dx,cfg.use_lts,local,
                                  mp,cfg.is_neq,cfg.lewis_num,Tv,U,U1);
            U.swap(U1);
        }
        if (cfg.use_overset) ov.advance(mp,vt,cfg.is_neq,cfg.chem,wy,global,U,Tv,sst,pasr,step+1,t);
        // 背景先接收前景插值，再筛选本步需要积分的活动单元。
        if (cfg.chem) {
            sources.filter(mp,cfg.is_neq,U,ov.bg_mask);
            if (pasr.enabled) sources.mixing_times(mesh,mp,cfg.is_neq,U,Tv,tcfg,pasr,sst,tau_m);
            sources.advance(mp,vt,cfg.is_neq,dt,U,Tv,tau_m,pasr.kappa_min,step+1,t);
        }
        t=global>=remaining ? cfg.t_end:t+global;
        y_wall+=wy*global;
        ++step;
        validate(U, Tv, sst);
        if (nf) validate(ov.U, ov.Tv, ov.sst);
        control.accepted(step, t, start);
        const bool done=!control.running(), output=done || t>=next_snap;
        // 只在写快照前补齐背景洞区，避免输出被遮盖的旧状态。
        if (output && cfg.use_overset) ov.exchange(ov.holes,ov.U,ov.Tv,U,Tv,ov.sst,sst);
        if (done || cfg.run.sample_due(step)) sample(done);
        if (step%200==0 || output) {
            report(mp,cfg.is_neq,U,Tv,pmax,sst,tau_m,sources,step,first,t,global,y_wall,start);
            if (!mesh.curved()) {
                probes << std::setprecision(8) << t*1e6;
                probe(probes,mesh,options.py1,mp,cfg.is_neq,U,Tv);
                probe(probes,mesh,options.py2,mp,cfg.is_neq,U,Tv);
                probes << '\n';
            }
        }
        if (output && cfg.write_fields()) write_snapshot("_snap" + std::to_string(++snap));
        if (output && cfg.snap_interval>0) next_snap=(std::floor(t/cfg.snap_interval)+1)*cfg.snap_interval;
        if (!done && cp.due(cfg.run, step)) checkpoint();
    }
    const double seconds = std::chrono::duration<double>(reliability::Clock::now() - start).count();
    if (cfg.run.conservation) totals2d("final", U.data(), n, cfg.dx, mesh.grid);
    if (!cfg.run.save.empty()) checkpoint();
    perf.write(cfg.run.perf, step - first, t, seconds, double(step - first) * (n + nf * ov.substeps),
               control, step);
    return 0;
} catch (const std::exception& e) {
    std::cerr << "CPU solver error: " << e.what() << '\n';
    return 1;
}
