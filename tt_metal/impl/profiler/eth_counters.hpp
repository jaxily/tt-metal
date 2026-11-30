// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <chrono>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <tt-metalium/vocabulary/device_types.hpp>

#include "perf_counters/eth_counters_inventory.h"

namespace tt::tt_metal {
class IDevice;
class Program;
class MetalContext;
}  // namespace tt::tt_metal

// Host snapshots of the ethernet queue and firmware link counters, taken around each slow-dispatch program and
// around the device lifetime, written as deltas to eth_traffic.csv and eth_run.csv.
// Reference: tt_metal/tt-llk/docs/performance_counters/eth_counters.md.
namespace tt::tt_metal::eth_counters {

inline constexpr std::string_view TRAFFIC_LOG = llk::perf::eth::TRAFFIC_LOG;
inline constexpr std::string_view RUN_LOG = llk::perf::eth::RUN_LOG;
inline constexpr std::string_view IDLE_LOG = llk::perf::eth::IDLE_LOG;
inline constexpr std::string_view TRAFFIC_HEADER = llk::perf::eth::TRAFFIC_HEADER;
inline constexpr std::string_view RUN_HEADER = llk::perf::eth::RUN_HEADER;
inline constexpr std::string_view IDLE_HEADER = llk::perf::eth::IDLE_HEADER;
using llk::perf::eth::FLAG_FW_UNCHECKED;
using llk::perf::eth::FLAG_NOT_FINISHED;
using llk::perf::eth::FLAG_OVERLAPPED;
using llk::perf::eth::FLAG_RESET;
using llk::perf::eth::FLAG_STALE;
using llk::perf::eth::FLAG_WRAP_RISK;

inline constexpr int8_t NO_QUEUE = -1;

enum class Kind : uint8_t { TX_QUEUE, RX_QUEUE, L1 };

// One value of a reading.
struct Item {
    llk::perf::eth::EthCounter counter = llk::perf::eth::EthCounter::UNDEF;
    Kind kind = Kind::L1;
    int8_t queue = NO_QUEUE;
    uint8_t words = 1;        // 32-bit words of the value
    bool high_first = false;  // L1 values only: the high word comes first in memory
    uint32_t address = 0;     // register address, or L1 byte address
};

struct Reading {
    std::chrono::steady_clock::time_point time;
    // [core][item], layout fixed by Plan.
    std::vector<uint64_t> values;
};

// Which values are read from every ethernet core; independent of any device access so it can be tested without
// hardware.
struct Plan {
    llk::perf::eth::Arch arch = llk::perf::eth::Arch::BLACKHOLE;
    uint32_t num_cores = 0;
    std::vector<Item> items;
    uint32_t l1_base = 0;  // one block read per core covers every L1 item
    uint32_t l1_bytes = 0;
    double min_wrap_seconds = 0;  // shortest time a 32-bit register can take to go round at the link rate, 0 if unknown

    size_t reading_size() const { return size_t(num_cores) * items.size(); }
};

// nullopt when the architecture has no known register map. include_l1 is false when the ethernet firmware is too old
// to keep the link counters in L1.
std::optional<Plan> make_plan(llk::perf::eth::Arch arch, uint32_t num_cores, bool include_l1);

bool is_register(const Item& item);

struct Delta {
    uint32_t core;
    size_t item;
    uint64_t count;
};

// Nonzero differences only. A 64-bit value that went down is dropped and sets FLAG_RESET; stale L1 values of a core
// are dropped and set FLAG_STALE; L1 values of an arch with no poll counter set FLAG_FW_UNCHECKED.
std::vector<Delta> diff(const Plan& plan, const Reading& before, const Reading& after, uint32_t* flags);

// FLAG_WRAP_RISK when a window of this length can hold more than one period of some 32-bit register, else 0.
uint32_t wrap_flags(const Plan& plan, double seconds);

// Reads a block until two consecutive reads agree (up to max_reads), so a 64-bit value the firmware is rewriting is
// not returned half old and half new. The last read is returned if they never agree.
std::vector<uint32_t> read_stable(const std::function<void(uint32_t*)>& read_once, size_t words, int max_reads = 4);

// Adds the wrapped difference of every register value to totals, which is reading_size() long. Summed snapshot by
// snapshot, a run keeps the counter periods that one open to close difference of a 32-bit register would lose.
void add_register_deltas(const Plan& plan, const Reading& before, const Reading& after, std::vector<uint64_t>& totals);

std::string counter_name(llk::perf::eth::EthCounter counter);

// Hooks, no-ops unless TT_METAL_PROFILE_ETH_COUNTERS is set. begin_program snapshots before the go signal of a
// slow-dispatch program; end_pending closes the program in flight once its cores are idle, only that program when
// program_id is given.
void begin_run(MetalContext& ctx, IDevice& device);
void end_run(MetalContext& ctx, IDevice& device);
void begin_program(MetalContext& ctx, IDevice& device, const Program& program);
void end_pending(MetalContext& ctx, ChipId chip, std::optional<uint64_t> program_id = std::nullopt);

}  // namespace tt::tt_metal::eth_counters
