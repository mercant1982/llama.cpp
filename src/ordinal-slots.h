#pragma once

#include <cassert>
#include <cstdint>

// Pool rank is stable while the sequence prefix is stable. Raw keys keep their
// original physical indices; a regroup can rebuild pooled rows from those keys.
struct qsa_ordinal_slots {
    static constexpr uint32_t width = 4;
    uint32_t cache_cells;
    uint32_t batch_limit;

    constexpr uint32_t live_capacity() const { return cache_cells / width; }
    constexpr uint32_t read_dummy() const { return live_capacity(); }
    constexpr uint32_t padding_capacity() const { return batch_limit / width + 1; }
    constexpr uint32_t total_rows() const { return read_dummy() + 1 + padding_capacity(); }

    constexpr uint32_t live(uint32_t rank) const {
        assert(rank < live_capacity());
        return rank;
    }

    constexpr uint32_t pad_write(uint32_t index) const {
        assert(index < padding_capacity());
        return read_dummy() + 1 + index;
    }
};
