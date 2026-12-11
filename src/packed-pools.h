#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>
#include <cstdlib>
#include <cstring>
#include "compact-pools.h"

inline bool qsa_compact_device_enabled() {
    static const bool enabled = [] {
        const char * flag = std::getenv("QWEN4OP_QSA_COMPACT_DEVICE");
        return flag && std::strcmp(flag, "1") == 0;
    }();
    return enabled;
}

// The one-slot ordered QSA layout uses exactly four members per pool.
struct qsa_packed_pools {
    static constexpr uint32_t width = 4;
    std::vector<int32_t> indices;
    std::vector<int32_t> representatives;
    std::vector<uint8_t> occupied;
    qsa_compact_prefix compact;

    void truncate(size_t count) {
        while (representatives.size() > count) {
            occupied[representatives.back()] = 0;
            representatives.pop_back();
        }
        indices.resize(representatives.size()*width);
        if (qsa_compact_device_enabled()) {
            compact.update(indices, representatives.size());
        }
    }

    template<class Pools, class Cells>
    void extend(uint32_t capacity, const Pools & pools, const Cells & cells) {
        occupied.resize(capacity, 0);
        const size_t retained = representatives.size();
        for (size_t i = representatives.size(); i < pools.size(); ++i) {
            const size_t j = pools[i];
            for (size_t k = 0; k < width; ++k) {
                indices.push_back(cells[j + k].second);
            }
            const int32_t rep = indices.back();
            representatives.push_back(rep);
            occupied[rep] = 1;
        }
        if (qsa_compact_device_enabled()) {
            compact.update(indices, retained);
        }
    }

    void publish(int32_t * cells, int32_t * members) const {
        std::copy(representatives.begin(), representatives.end(), cells);
        std::copy(indices.begin(), indices.end(), members);
    }
};
