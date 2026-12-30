#pragma once
#include <cuda_runtime.h>
#include <algorithm>
#include <iostream>
#include <string>

namespace reliability {
struct ChemBudget {
    static constexpr int default_limit = 16;
    int limit = default_limit;
    bool strict = false;

    bool customized() const { return limit != default_limit || strict; }
    std::string failure(bool fg = false) const {
        return std::string(fg ? "foreground " : "") + "chemistry exceeded --chem_max_substeps " +
               std::to_string(limit) + " with --chem_strict 1";
    }
};

// One event per source update that would otherwise leave time unconsumed.
// The 31-bit cell index is local to the grid. The packed minimum breaks
// ties by background first, then lowest cell, independent of warp order.
struct ChemCounts {
    using Count = unsigned long long;
    Count bg = 0, fg = 0, first = ~Count(0);

    __host__ __device__ static Count key(int step, bool foreground, int cell) {
        return (Count(step) << 32) | (Count(foreground) << 31) | Count(cell);
    }
    __device__ void record(int step, bool foreground, int cell) {
        const unsigned mask = __activemask();
        if (int(threadIdx.x % warpSize) == __ffs(mask)-1)
            atomicAdd(foreground ? &fg : &bg, Count(__popc(mask)));
        atomicMin(&first, key(step, foreground, cell));
    }
    void add_reactor(int i, int events, int step) {
        bg += events;
        if (events) first = std::min(first, key(step, false, i));
    }
    int step() const { return int(first >> 32); }
    int cell() const { return int(first & 0x7fffffffu); }
    const char* grid(bool reactor) const {
        return reactor ? "reactor" : (first & (1ull << 31)) ? "fg" : "bg";
    }
};

struct ChemReport {
    ChemBudget budget;
    ChemCounts counts;
    bool enabled = false, reactor = false;

    void warn() const {
        if (!enabled || !(counts.bg || counts.fg)) return;
        std::cerr << "warning: chemistry forced the last substep in " << counts.bg + counts.fg
                  << " source updates (--chem_max_substeps " << budget.limit
                  << "), first step=" << counts.step() << " grid=" << counts.grid(reactor)
                  << " cell=" << counts.cell()
                  << ". Check time-step sensitivity or use --chem_strict 1.\n";
    }

    void write(std::ostream& out) const {
        if (!enabled) return;
        out << ",\n  \"chem_max_substeps\": " << budget.limit
            << ",\n  \"chem_strict\": " << (budget.strict ? "true" : "false")
            << ",\n  \"chem_forced\": " << counts.bg + counts.fg;
        if (!reactor) out << ",\n  \"chem_forced_fg\": " << counts.fg;
        if (counts.bg || counts.fg)
            out << ",\n  \"chem_first_forced_step\": " << counts.step()
                << ",\n  \"chem_first_forced_grid\": \"" << counts.grid(reactor) << '"'
                << ",\n  \"chem_first_forced_cell\": " << counts.cell();
    }
};
} // namespace reliability
