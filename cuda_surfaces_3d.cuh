#pragma once
// Accepted-state patch and plane reductions. Geometry is selected on the
// original mesh. No predictor flux, primitive cache or stage hint is reused.
namespace odw3d::surface_cuda {
constexpr int tile = 128, batch_limit = 16384, threads = 128;

struct Site {
    Vec normal;
    double area, distance, tw;
    int cell, bc, slot; // Negative bc encodes a plane normal to axis -1-bc.
};

struct Range {
    int begin, end, group;
};

struct Result {
    SurfaceIntegral values;
    WallLoad load;
    int bad; // first invalid cell + 1, zero for a valid sample

    __device__ void merge(const Result& b) {
        if (b.bad && (!bad || b.bad < bad)) bad = b.bad;
        auto& a = values;
        const auto& v = b.values;
        if (v.area == 0.) return;
        if (a.area == 0.) {
            values = v;
            load = b.load;
            return;
        }
        // Combine area-weighted means and central moments. Forming a
        // difference of two squared means loses precision for uniform flow.
        const double delta = v.mean_speed-a.mean_speed, area = a.area+v.area;
        a.variance += v.variance + delta*delta*a.area*v.area/area;
        a.mean_speed += delta*v.area/area;
        a.area = area;
        a.mass += v.mass;
        a.p += v.p;
        a.pt += v.pt;
        a.mach += v.mach;
        a.temperature += v.temperature;
        a.wall_heat += v.wall_heat;
        for (int s = 0; s < NS; ++s) {
            a.species[s] += v.species[s];
            a.species_flow[s] += v.species_flow[s];
        }
        load.area += b.load.area;
        load.pressure = load.pressure + b.load.pressure;
        load.shear = load.shear + b.load.shear;
    }

    __device__ void reduce_warp() {
        // All 32 lanes participate, with empty records in the tail.
        for (int delta = 16; delta; delta /= 2) {
            auto next = [=](double v) { return __shfl_down_sync(0xffffffffu, v, delta); };
            Result b;
            b.bad = __shfl_down_sync(0xffffffffu, bad, delta);
            auto& v = b.values;
            v.area = next(values.area);
            v.mass = next(values.mass);
            v.p = next(values.p);
            v.pt = next(values.pt);
            v.mach = next(values.mach);
            v.temperature = next(values.temperature);
            v.wall_heat = next(values.wall_heat);
            v.mean_speed = next(values.mean_speed);
            v.variance = next(values.variance);
            for (int s = 0; s < NS; ++s) {
                v.species[s] = next(values.species[s]);
                v.species_flow[s] = next(values.species_flow[s]);
            }
            b.load.area = next(load.area);
            b.load.pressure = {next(load.pressure.x), next(load.pressure.y), next(load.pressure.z)};
            b.load.shear = {next(load.shear.x), next(load.shear.y), next(load.shear.z)};
            if ((threadIdx.x & 31) < delta) merge(b);
        }
    }
};

__device__ inline Primitive accepted(const Step& d, int cell) {
    double tv = d.tv[cell], sound;
    return decode(gpu::mech, d.base.u[cell], {}, d.neq, tv, sound);
}

// Only mass-flow patches need a common pressure. Use the same patch state
// law as the solver, with FP64 pressures at the actual sample time.
__global__ void prescribed(Step d, Vec motion, Primitive* boundary) {
    const auto& r = d.patches.ranges[blockIdx.x];
    const int lane = threadIdx.x;
    double mean = 0.;
    if (r.bc.mdot > 0) {
        __shared__ double pressure[threads];
        for (int k = r.begin+lane; k < r.end; k += threads) {
            const auto& f = d.patches.faces[k];
            mean += accepted(d, f.cell).q[P] * f.area / r.area;
        }
        pressure[lane] = mean;
        __syncthreads();
        for (int width = threads/2; width; width /= 2) {
            if (lane < width) pressure[lane] += pressure[lane+width];
            __syncthreads();
        }
        mean = pressure[0];
    }
    for (int k = r.begin+lane; k < r.end; k += threads) {
        const auto& f = d.patches.faces[k];
        boundary[k] = patch_state(gpu::mech, d.neq, accepted(d, f.cell), d.inlet, r, f, motion, mean);
    }
}

struct Context {
    InflowProfile profile;
    InflowValues base;
    double height, theta, time;
    Vec motion;
    const Primitive* boundary;
    bool forces;

    __device__ void add(const Step& d, Site f, Result& result) const {
        if (!valid(d.base.u[f.cell], gpu::mech, d.neq) || !isfinite(d.tv[f.cell])) {
            result.bad = f.cell+1;
            return;
        }
        auto q = accepted(d, f.cell);
        const auto& mp = gpu::mech;
        if (f.bc < 0) {
            Vec v = q.velocity();
            result.values.add(q, f.area, q.q[Rho]*v.axis(-1-f.bc), norm(v), gas(mp, q, d.neq).a);
            return;
        }
        const Vec n = f.normal;
        double flux;
        if (f.slot >= d.faces.count) {
            q = boundary[f.slot-d.faces.count];
            flux = q.q[Rho] * dot(q.velocity()-motion, n);
        } else if (f.bc == Inflow) {
            Primitive b = d.inlet;
            if (f.slot >= 0) {
                const auto inputs = profile.sample(d.faces.y[f.slot], time, height, base);
                b = face_inflow(mp, inputs, d.neq, theta);
            }
            State u;
            flux = hllc(mp, d.neq, q, b, n, motion, u);
            q = b;
        } else if (f.bc >= Slip) {
            flux = 0.;
            Vec rel = q.velocity()-motion;
            if (forces && f.bc != Symmetry) {
                auto& wall = result.load;
                wall.area += f.area;
                wall.pressure = wall.pressure + n * (f.area*q.q[P]);
                if (f.bc == NoSlip)
                    wall.shear = wall.shear + (rel-n*dot(rel, n)) * (sutherland(q.q[Temp])*f.area/f.distance);
            }
            q.velocity(f.bc == NoSlip ? motion : q.velocity()-n*dot(rel, n));
        } else flux = q.q[Rho] * dot(q.velocity()-motion, n);
        const auto props = gas(mp, q, d.neq);
        if (f.tw > 0.)
            result.values.wall_heat += f.area * gpu::wall_heat_flux(
                sutherland(q.q[Temp]), props.cp, q.q[Temp], f.tw, 1./f.distance);
        result.values.add(q, f.area, flux, norm(q.velocity()-motion), props.a);
    }
};

// Every range belongs to one warp. The two passes visit only the selected
// faces and cuts, then merge their partials in fixed order by surface.
__global__ void measure(Step d, Context ctx, const Site* sites, const Range* pieces, int count,
                        Result* partial) {
    int warp = (blockIdx.x*blockDim.x+threadIdx.x)/32;
    if (warp >= count) return;
    const auto span = pieces[warp];
    int lane = threadIdx.x & 31;
    Result local{};
    for (int i = span.begin+lane; i < span.end; i += 32) ctx.add(d, sites[i], local);
    local.reduce_warp();
    if (!lane) partial[warp] = local;
}

__global__ void combine(const Result* partial, const Range* rows, int count, Result* totals) {
    int warp = (blockIdx.x*blockDim.x+threadIdx.x)/32;
    if (warp >= count) return;
    const auto span = rows[warp];
    int lane = threadIdx.x & 31;
    Result local{};
    for (int i = span.begin+lane; i < span.end; i += 32) local.merge(partial[i]);
    local.reduce_warp();
    if (!lane) totals[span.group].merge(local);
}

class Plan {
    vector<vector<Site>> groups;
    vector<Result> output;
    size_t capacity = 0, patch_count = 0;
    Site* sites = nullptr;
    Range *pieces = nullptr, *rows = nullptr;
    Result *partial = nullptr, *totals = nullptr;
    Primitive* boundary = nullptr;
    vector<Site> page;
    vector<Range> spans, ranges;
    bool cached = false;

    void launch(const Step& d, Context ctx, bool upload) {
        if (upload) {
            checked(cudaMemcpy(sites, page.data(), page.size()*sizeof(Site), cudaMemcpyHostToDevice));
            checked(cudaMemcpy(pieces, spans.data(), spans.size()*sizeof(Range), cudaMemcpyHostToDevice));
            checked(cudaMemcpy(rows, ranges.data(), ranges.size()*sizeof(Range), cudaMemcpyHostToDevice));
        }
        auto blocks = [](size_t n) { return unsigned((32*n+threads-1)/threads); };
        measure<<<blocks(spans.size()), threads>>>(d, ctx, sites, pieces, int(spans.size()), partial);
        checked(cudaGetLastError());
        combine<<<blocks(ranges.size()), threads>>>(partial, rows, int(ranges.size()), totals);
        checked(cudaGetLastError());
    }

    // A large surface can span several pages. A single page contains at
    // most one range for each output, so accumulation needs no atomics.
    void submit(const Step& d, Context ctx) {
        if (cached) return launch(d, ctx, false);
        page.clear();
        spans.clear();
        ranges.clear();
        int pages = 1;
        for (size_t g = 0; g < groups.size(); ++g) {
            const auto& entries = groups[g];
            for (size_t start = 0; start < entries.size();) {
                if (page.size() == capacity) {
                    launch(d, ctx, true);
                    ++pages;
                    page.clear();
                    spans.clear();
                    ranges.clear();
                }
                size_t n = std::min(capacity-page.size(), entries.size()-start);
                int first = int(page.size()), part = int(spans.size());
                page.insert(page.end(), entries.begin()+start, entries.begin()+start+n);
                for (int i = first; i < int(page.size()); i += tile)
                    spans.push_back({i, std::min(i+tile, int(page.size())), int(g)});
                ranges.push_back({part, int(spans.size()), int(g)});
                start += n;
            }
        }
        if (!page.empty()) launch(d, ctx, true);
        cached = pages == 1 && !page.empty();
    }

  public:
    void cut(size_t j, int axis, const PlaneProbe::Cuts& points) {
        auto& entries = groups[patch_count+j];
        entries.clear();
        for (const auto& p : points) entries.push_back({{}, p.second, 0., 0., p.first, -1-axis, -1});
        cached = false;
    }

    void open(Storage& mem, const Options& o, const Mesh3D& m, const PatchLayout& layout,
              const vector<PlaneProbe::Cuts>& cuts, bool moving) {
        patch_count = m.patch_names.size();
        groups.resize(patch_count + cuts.size());
        for (int f = 0; f < m.nfaces; ++f) {
            if (m.neighbour[f] >= 0) continue;
            const int cell = m.owner[f];
            Vec n = m.normal(f);
            Vec r{m.xf[f]-m.xc[cell], m.yf[f]-m.yc[cell], m.zf[f]-m.zc[cell]};
            int slot = layout.slots.empty() ? -1 : layout.slots[f];
            const auto patch = m.patch[f];
            const double tw = layout.wall_temperature.empty() ? 0. : layout.wall_temperature[patch];
            double dn = dot(r, n);
            groups[patch].push_back({n, m.Sf[f], tw ? dn : std::max(1.e-12, fabs(dn)), tw,
                                     cell, m.bc_type[f], slot});
        }
        for (size_t j = 0; j < cuts.size(); ++j) cut(j, o.probes[j].axis, cuts[j]);
        size_t n = 0;
        vector<unsigned char> selected(m.ncells);
        for (const auto& section : groups) {
            n += section.size();
            for (const auto& site : section) selected[site.cell] = 1;
        }
        std::cout << "surface_cells=" << std::count(selected.begin(), selected.end(), 1)
                  << " planes=" << cuts.size() << " surface_records=" << groups.size() << std::endl;
        if (!n) throw std::invalid_argument("no sampling surfaces");
        // A moving plane can pick up at most one contribution per cell.
        if (moving) {
            for (size_t j = 0; j < cuts.size(); ++j)
                if (o.probes[j].axis == 1) n += size_t(m.ncells) - cuts[j].size();
        }
        capacity = std::min<size_t>(batch_limit, n);
        const size_t max_rows = std::min(capacity, groups.size());
        const size_t max_spans = std::min(capacity, capacity/tile + max_rows);
        sites = mem.allocate<Site>(capacity);
        pieces = mem.allocate<Range>(max_spans);
        rows = mem.allocate<Range>(max_rows);
        partial = mem.allocate<Result>(max_spans);
        totals = mem.allocate<Result>(groups.size());
        if (!layout.faces.empty()) boundary = mem.allocate<Primitive>(layout.faces.size());
        if (!mem.plan) output.resize(groups.size());
    }

    void sample(const Options& o, const Step& d, int step, double time,
                vector<SurfaceIntegral>& patches, vector<SurfaceIntegral>& planes, vector<WallLoad>& loads) {
        const auto& s = o.sim;
        auto profile = s.inflow.view();
        profile.points = d.inlet_table;
        Context ctx{profile, base_inflow(s), s.Ly, s.theta_deg, time,
                    {0., eval_mesh_vy(s, time), 0.}, boundary, o.forces};
        checked(cudaMemset(totals, 0, output.size()*sizeof(Result)));
        if (d.patches.count) {
            prescribed<<<d.patches.count, threads>>>(d, ctx.motion, boundary);
            checked(cudaGetLastError());
        }
        submit(d, ctx);
        checked(cudaMemcpy(output.data(), totals, output.size()*sizeof(Result), cudaMemcpyDeviceToHost));
        patches.resize(patch_count);
        loads.resize(patch_count);
        planes.resize(output.size()-patch_count);
        for (size_t j = 0; j < output.size(); ++j) {
            const auto& r = output[j];
            if (r.bad) throw reliability::divergence(r.bad-1, step, time, "invalid surface sample");
            if (j < patch_count) {
                patches[j] = r.values;
                loads[j] = r.load;
            } else planes[j-patch_count] = r.values;
        }
    }
};
} // namespace odw3d::surface_cuda
