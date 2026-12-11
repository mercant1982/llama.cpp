#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#if defined(__CUDACC__)
#define QSA_COMPACT_HD __host__ __device__
#else
#define QSA_COMPACT_HD
#endif

// Device-independent input description for four-cell pools in a single ordered sequence.
// Existing input generation remains necessary when too many pools have irregular locations.
struct qsa_compact_pools {
    static constexpr uint32_t width = 4;
    static constexpr uint32_t suffix_limit = 32;
    static constexpr uint32_t token_limit = 16;

    int32_t first_cell = 0;
    int32_t dummy_cell = 0;
    int32_t sentinel = 0;
    uint32_t real_pools = 0;
    uint32_t linear_pools = 0;
    uint32_t tokens = 0;
    uint32_t rank_representatives = 0;
    int32_t suffix[width * suffix_limit]{};
    uint32_t visible[token_limit]{};

    QSA_COMPACT_HD int32_t member(uint32_t pool, uint32_t offset) const {
        if (pool >= real_pools) {
            return sentinel;
        }
        if (pool < linear_pools) {
            return first_cell + static_cast<int32_t>(width * pool + offset);
        }
        return suffix[width * (pool - linear_pools) + offset];
    }

    QSA_COMPACT_HD int32_t representative(uint32_t pool) const {
        if (pool >= real_pools) {
            return dummy_cell;
        }
        return rank_representatives ? static_cast<int32_t>(pool) : member(pool, width - 1);
    }
};

#undef QSA_COMPACT_HD

class qsa_compact_prefix {
public:
    // The caller supplies the number of unmodified pools after append, rollback, or edit.
    void update(const std::vector<int32_t> & members, size_t retained_pools) {
        constexpr auto width = qsa_compact_pools::width;
        linear_members = std::min({linear_members, retained_pools * width, members.size()});
        if (members.empty()) {
            return;
        }
        const int64_t base = members.front();
        while (linear_members < members.size() && members[linear_members] == base + static_cast<int64_t>(linear_members)) {
            ++linear_members;
        }
    }

    std::optional<qsa_compact_pools> describe(const std::vector<int32_t> & members,
            int32_t dummy_cell, int32_t sentinel, const std::vector<int64_t> & ranks) const {
        constexpr auto width = qsa_compact_pools::width;
        const size_t real = members.size() / width;
        const size_t linear = linear_members / width;
        if (members.size() % width != 0 || linear > real || real - linear > qsa_compact_pools::suffix_limit ||
                ranks.empty() || ranks.size() > qsa_compact_pools::token_limit || dummy_cell < 0 || dummy_cell >= sentinel) {
            return std::nullopt;
        }
        const auto suffix_start = members.begin() + linear * width;
        if ((linear != 0 && (members.front() < 0 || members[linear * width - 1] >= sentinel)) ||
                std::any_of(suffix_start, members.end(), [sentinel](int32_t cell) { return cell < 0 || cell >= sentinel; })) {
            return std::nullopt;
        }
        qsa_compact_pools out;
        out.first_cell = members.empty() ? 0 : members.front();
        out.dummy_cell = dummy_cell;
        out.sentinel = sentinel;
        out.real_pools = static_cast<uint32_t>(real);
        out.linear_pools = static_cast<uint32_t>(linear);
        out.tokens = static_cast<uint32_t>(ranks.size());
        std::copy(suffix_start, members.end(), out.suffix);
        for (size_t i = 0; i < ranks.size(); ++i) {
            if (ranks[i] < 0 || static_cast<uint64_t>(ranks[i]) >= width * (real + 1)) {
                return std::nullopt;
            }
            out.visible[i] = static_cast<uint32_t>(std::min<int64_t>(real, (ranks[i] + 1) / width));
        }
        return out;
    }

private:
    size_t linear_members = 0;
};
