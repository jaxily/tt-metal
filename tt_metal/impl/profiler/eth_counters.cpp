// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "eth_counters.hpp"

#include <algorithm>
#include <atomic>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>

#include <tt-logger/tt-logger.hpp>
#include <tt-umd/types/core_coordinates.hpp>
#include <tt-metalium/workload/program.hpp>

#include "impl/context/metal_context.hpp"
#include "impl/profiler/profiler_paths.hpp"
#include "llrt/rtoptions.hpp"
#include "llrt/tt_cluster.hpp"
#include <tt-metalium/mesh/legacy/device.hpp>

namespace tt::tt_metal::eth_counters {

namespace ec = llk::perf::eth;

namespace {

constexpr int kCalibrationPairs = 3;
constexpr auto kCalibrationGap = std::chrono::milliseconds(50);

std::optional<ec::Arch> arch_of(tt::ARCH arch) {
    switch (arch) {
        case tt::ARCH::BLACKHOLE: return ec::Arch::BLACKHOLE;
        case tt::ARCH::WORMHOLE_B0: return ec::Arch::WORMHOLE;
        case tt::ARCH::QUASAR: return ec::Arch::QUASAR;
        default: return std::nullopt;
    }
}

// The first ethernet firmware that keeps the link counters in L1.
tt::umd::SemVer min_l1_firmware(ec::Arch arch) {
    return arch == ec::Arch::BLACKHOLE ? tt::umd::SemVer(1, 5, 0) : tt::umd::SemVer(6, 14, 0);
}

struct Pending {
    Reading before;
    uint64_t program_id = 0;
    uint32_t flags = 0;
};

struct DeviceState {
    std::mutex mutex;
    bool disabled = false;
    bool prepared = false;
    bool calibrated = false;
    Plan plan;
    std::vector<std::pair<uint32_t, uint32_t>> cores;  // translated coordinates
    std::vector<int> channels;
    std::vector<double> idle_per_second;
    std::optional<Reading> run_start;
    std::optional<Reading> last;          // latest snapshot of the run
    std::vector<uint64_t> run_registers;  // register deltas summed over the run
    double longest_gap_seconds = 0;       // longest time between two snapshots of the run
    std::optional<Pending> pending;
};

std::mutex g_devices_mutex;
// Contexts can share chip ids, so the state is per context and chip.
std::map<std::pair<int, ChipId>, std::unique_ptr<DeviceState>> g_devices;
// The files and the sequence numbers are shared by every device and context of the process.
std::mutex g_log_mutex;
bool g_traffic_started = false;
bool g_run_started = false;
bool g_idle_started = false;
std::atomic<uint64_t> g_launch_seq{0};
std::atomic<uint64_t> g_run_id{0};

DeviceState* state_of(MetalContext& ctx, ChipId chip, bool create) {
    std::lock_guard<std::mutex> lock(g_devices_mutex);
    const auto key = std::make_pair(ctx.get_context_id().get(), chip);
    auto it = g_devices.find(key);
    if (it == g_devices.end()) {
        if (!create) {
            return nullptr;
        }
        it = g_devices.emplace(key, std::make_unique<DeviceState>()).first;
    }
    return it->second.get();
}

Reading read_all(MetalContext& ctx, ChipId chip, const DeviceState& st) {
    const Plan& plan = st.plan;
    Reading reading;
    reading.values.reserve(plan.reading_size());
    reading.time = std::chrono::steady_clock::now();
    for (const auto& [x, y] : st.cores) {
        const tt_cxy_pair core(chip, x, y);
        const std::vector<uint32_t> block = read_stable(
            [&](uint32_t* out) { ctx.get_cluster().read_core(out, plan.l1_bytes, core, plan.l1_base); },
            plan.l1_bytes / sizeof(uint32_t));
        for (const Item& item : plan.items) {
            if (item.kind == Kind::L1) {
                const size_t word = (item.address - plan.l1_base) / sizeof(uint32_t);
                const uint64_t first = block[word];
                if (item.words == 1) {
                    reading.values.push_back(first);
                } else {
                    const uint64_t second = block[word + 1];
                    reading.values.push_back(item.high_first ? (first << 32 | second) : (second << 32 | first));
                }
            } else {
                uint32_t value = 0;
                ctx.get_cluster().read_reg(&value, core, item.address);
                reading.values.push_back(value);
            }
        }
    }
    return reading;
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

// Counts per second that the queue registers move with no program running: keepalives and fabric heartbeats.
void calibrate_idle(MetalContext& ctx, ChipId chip, DeviceState& st) {
    std::vector<std::vector<double>> rates(st.plan.reading_size());
    for (int i = 0; i < kCalibrationPairs; i++) {
        const Reading a = read_all(ctx, chip, st);
        std::this_thread::sleep_for(kCalibrationGap);
        const Reading b = read_all(ctx, chip, st);
        const double seconds = std::chrono::duration<double>(b.time - a.time).count();
        for (size_t v = 0; v < rates.size(); v++) {
            const Item& item = st.plan.items[v % st.plan.items.size()];
            const double moved = is_register(item) ? double(uint32_t(b.values[v] - a.values[v])) : 0.0;
            rates[v].push_back(moved / seconds);
        }
    }
    st.idle_per_second.assign(rates.size(), 0.0);
    for (size_t v = 0; v < rates.size(); v++) {
        st.idle_per_second[v] = median(rates[v]);
    }
}

std::filesystem::path log_path(std::string_view name) {
    const std::filesystem::path dir = get_profiler_logs_dir();
    std::error_code error;
    std::filesystem::create_directories(dir, error);
    return dir / name;
}

// The first write of a process starts a fresh file. Callers hold g_log_mutex.
std::ofstream open_log(std::string_view name, std::string_view header, bool& started) {
    std::ofstream out(log_path(name), started ? std::ios::app : std::ios::trunc);
    if (!started) {
        out << header << "\n";
    }
    started = true;
    return out;
}

void write_idle_log(ChipId chip, const DeviceState& st) {
    std::lock_guard<std::mutex> lock(g_log_mutex);
    std::ofstream out = open_log(IDLE_LOG, IDLE_HEADER, g_idle_started);
    const size_t per_core = st.plan.items.size();
    for (size_t v = 0; v < st.idle_per_second.size(); v++) {
        if (st.idle_per_second[v] == 0.0) {
            continue;
        }
        const size_t core = v / per_core;
        const Item& item = st.plan.items[v % per_core];
        out << chip << "," << st.cores[core].first << "," << st.cores[core].second << "," << st.channels[core] << ","
            << counter_name(item.counter) << "," << int(item.queue) << "," << st.idle_per_second[v] << "\n";
    }
}

bool prepare(MetalContext& ctx, IDevice& device, DeviceState& st) {
    if (st.disabled) {
        return false;
    }
    if (st.prepared) {
        return true;
    }
    const ChipId chip = device.id();
    const auto arch = arch_of(ctx.get_cluster().arch());
    const auto& soc = ctx.get_cluster().get_soc_desc(chip);
    std::vector<int> channels;
    for (const CoreCoord& logical : device.get_active_ethernet_cores(false)) {
        const auto it = soc.logical_eth_core_to_chan_map.find(logical);
        if (it != soc.logical_eth_core_to_chan_map.end()) {
            channels.push_back(it->second);
        }
    }
    std::sort(channels.begin(), channels.end());
    bool include_l1 = false;
    if (arch) {
        // Discovery requires one ethernet firmware version on every core, so one version covers every chip.
        const auto version = ctx.get_cluster().get_ethernet_firmware_version();
        include_l1 = version.has_value() && *version >= min_l1_firmware(*arch);
        if (!include_l1) {
            log_warning(
                tt::LogMetal,
                "TT_METAL_PROFILE_ETH_COUNTERS: the ethernet firmware is older than the first one that keeps the "
                "link counters in L1, only the queue counters are captured");
        }
    }
    const auto plan = arch ? make_plan(*arch, static_cast<uint32_t>(channels.size()), include_l1) : std::nullopt;
    if (!plan || channels.empty()) {
        log_warning(
            tt::LogMetal,
            "TT_METAL_PROFILE_ETH_COUNTERS: no known ethernet counter map or no active ethernet core on device {}, "
            "nothing is captured",
            chip);
        st.disabled = true;
        return false;
    }
    st.plan = *plan;
    st.channels = std::move(channels);
    for (const int channel : st.channels) {
        const CoreCoord core = ctx.get_cluster().get_virtual_eth_core_from_channel(chip, channel);
        st.cores.emplace_back(core.x, core.y);
    }
    st.prepared = true;
    return true;
}

void disable_after_failure(DeviceState& st, const std::exception& e) {
    log_warning(
        tt::LogMetal,
        "TT_METAL_PROFILE_ETH_COUNTERS: reading the ethernet cores failed ({}), capture is off",
        e.what());
    st.disabled = true;
    st.pending.reset();
    st.run_start.reset();
    st.last.reset();
}

// Every snapshot of a run also advances its register totals.
void advance(DeviceState& st, const Reading& now) {
    if (st.last) {
        add_register_deltas(st.plan, *st.last, now, st.run_registers);
        st.longest_gap_seconds =
            std::max(st.longest_gap_seconds, std::chrono::duration<double>(now.time - st.last->time).count());
    }
    st.last = now;
}

uint64_t elapsed_ns(const Reading& a, const Reading& b) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(b.time - a.time).count();
}

void write_launch(DeviceState& st, ChipId chip, const Pending& pending, const Reading& after, uint32_t extra_flags) {
    uint32_t flags = pending.flags | extra_flags;
    const std::vector<Delta> deltas = diff(st.plan, pending.before, after, &flags);
    const uint64_t ns = elapsed_ns(pending.before, after);
    flags |= wrap_flags(st.plan, double(ns) * 1e-9);
    const uint64_t seq = g_launch_seq++;
    std::lock_guard<std::mutex> lock(g_log_mutex);
    std::ofstream out = open_log(TRAFFIC_LOG, TRAFFIC_HEADER, g_traffic_started);
    for (const Delta& d : deltas) {
        const Item& item = st.plan.items[d.item];
        out << chip << "," << pending.program_id << "," << seq << "," << flags << "," << ns << ","
            << st.cores[d.core].first << "," << st.cores[d.core].second << "," << st.channels[d.core] << ","
            << counter_name(item.counter) << "," << int(item.queue) << "," << d.count << "\n";
    }
    if (deltas.empty()) {
        out << chip << "," << pending.program_id << "," << seq << "," << flags << "," << ns << ",-1,-1,-1,NONE,-1,0\n";
    }
}

void write_run(DeviceState& st, ChipId chip, const Reading& before, const Reading& after) {
    uint32_t flags = 0;
    std::vector<Delta> deltas;
    for (const Delta& d : diff(st.plan, before, after, &flags)) {
        if (!is_register(st.plan.items[d.item])) {
            deltas.push_back(d);
        }
    }
    flags |= wrap_flags(st.plan, st.longest_gap_seconds);
    const size_t per_core = st.plan.items.size();
    for (size_t v = 0; v < st.run_registers.size(); v++) {
        if (st.run_registers[v] != 0) {
            deltas.push_back({static_cast<uint32_t>(v / per_core), v % per_core, st.run_registers[v]});
        }
    }
    std::sort(deltas.begin(), deltas.end(), [](const Delta& a, const Delta& b) {
        return std::pair(a.core, a.item) < std::pair(b.core, b.item);
    });
    const uint64_t ns = elapsed_ns(before, after);
    const uint64_t run = g_run_id++;
    std::lock_guard<std::mutex> lock(g_log_mutex);
    std::ofstream out = open_log(RUN_LOG, RUN_HEADER, g_run_started);
    for (const Delta& d : deltas) {
        const Item& item = st.plan.items[d.item];
        out << chip << "," << run << "," << flags << "," << ns << "," << st.cores[d.core].first << ","
            << st.cores[d.core].second << "," << st.channels[d.core] << "," << counter_name(item.counter) << ","
            << int(item.queue) << "," << d.count << "\n";
    }
    if (deltas.empty()) {
        out << chip << "," << run << "," << flags << "," << ns << ",-1,-1,-1,NONE,-1,0\n";
    }
}

// The idle rate is measured once per device, before the first window that needs it.
void ensure_calibrated(MetalContext& ctx, ChipId chip, DeviceState& st) {
    if (!st.calibrated && ctx.rtoptions().get_profiler_eth_counters_calibrate()) {
        calibrate_idle(ctx, chip, st);
        write_idle_log(chip, st);
    }
    st.calibrated = true;
}

}  // namespace

std::optional<Plan> make_plan(ec::Arch arch, uint32_t num_cores, bool include_l1) {
    const ec::Tables tables = ec::tables_for(arch);
    const ec::Layout& layout = tables.layout;
    const ec::QueueTable& tx = tables.tx_queue;
    const ec::QueueTable& rx = tables.rx_queue;
    if (layout.txq_base == 0 || layout.rxq_base == 0 || layout.txq_word_bytes == 0 || tx.size == 0 || rx.size == 0) {
        return std::nullopt;
    }
    Plan plan;
    plan.arch = arch;
    plan.num_cores = num_cores;
    const double bytes_per_second = double(layout.link_mbytes_per_second) * 1e6;
    // A register counts at most once per `bytes_per_count` bytes of link traffic; RXQ_BYTE_CNT counts bytes.
    auto bound_wrap = [&](uint32_t bytes_per_count) {
        if (bytes_per_second == 0.0) {
            return;
        }
        const double seconds = double(1ull << 32) * bytes_per_count / bytes_per_second;
        plan.min_wrap_seconds = plan.min_wrap_seconds == 0.0 ? seconds : std::min(plan.min_wrap_seconds, seconds);
    };
    for (uint32_t q = 0; q < layout.num_txq; q++) {
        for (size_t i = 0; i < tx.size; i++) {
            plan.items.push_back(
                {tx.data[i].first,
                 Kind::TX_QUEUE,
                 static_cast<int8_t>(q),
                 1,
                 false,
                 ec::tx_queue_address(arch, q, tx.data[i].second)});
            bound_wrap(layout.txq_word_bytes);
        }
    }
    for (uint32_t q = 0; q < layout.num_rxq; q++) {
        for (size_t i = 0; i < rx.size; i++) {
            plan.items.push_back(
                {rx.data[i].first,
                 Kind::RX_QUEUE,
                 static_cast<int8_t>(q),
                 1,
                 false,
                 ec::rx_queue_address(arch, q, rx.data[i].second)});
            bound_wrap(rx.data[i].first == ec::EthCounter::RXQ_BYTE_CNT ? 1 : layout.rxq_word_bytes);
        }
    }
    const ec::L1Table& l1 = tables.l1;
    if (include_l1 && l1.size != 0) {
        uint32_t low = UINT32_MAX, high = 0;
        for (size_t i = 0; i < l1.size; i++) {
            const ec::L1Entry& e = l1.data[i];
            plan.items.push_back(
                {e.counter,
                 Kind::L1,
                 e.queue == ec::NO_QUEUE ? NO_QUEUE : static_cast<int8_t>(e.queue),
                 e.words,
                 e.order == ec::WordOrder::HIGH_FIRST,
                 e.address});
            low = std::min(low, e.address);
            high = std::max(high, e.address + 4u * e.words);
        }
        plan.l1_base = low;
        plan.l1_bytes = high - low;
    }
    return plan;
}

bool is_register(const Item& item) { return item.kind != Kind::L1; }

std::vector<Delta> diff(const Plan& plan, const Reading& before, const Reading& after, uint32_t* flags) {
    std::vector<Delta> out;
    const size_t n = std::min(before.values.size(), after.values.size());
    const size_t per_core = plan.items.size();
    // Only arches whose firmware block has a poll counter can tell a stale block from a quiet link.
    bool has_poll_counter = false;
    bool has_link_values = false;
    std::vector<bool> stale(per_core == 0 ? 0 : (n + per_core - 1) / per_core, false);
    for (size_t i = 0; i < per_core; i++) {
        has_link_values |= plan.items[i].kind == Kind::L1;
        if (plan.items[i].counter == ec::EthCounter::FW_LINK_POLL_ALIVE_COUNT) {
            has_poll_counter = true;
            for (size_t v = i; v < n; v += per_core) {
                if (uint32_t(after.values[v] - before.values[v]) == 0) {
                    stale[v / per_core] = true;
                    *flags |= FLAG_STALE;
                }
            }
        }
    }
    if (has_link_values && !has_poll_counter) {
        *flags |= FLAG_FW_UNCHECKED;
    }
    for (size_t v = 0; v < n; v++) {
        const Item& item = plan.items[v % per_core];
        if (stale[v / per_core] && item.kind == Kind::L1) {
            continue;
        }
        uint64_t count = 0;
        if (item.words == 1) {
            count = uint32_t(after.values[v] - before.values[v]);
        } else if (after.values[v] >= before.values[v]) {
            count = after.values[v] - before.values[v];
        } else {
            *flags |= FLAG_RESET;
            continue;
        }
        if (count != 0) {
            out.push_back({static_cast<uint32_t>(v / per_core), v % per_core, count});
        }
    }
    return out;
}

uint32_t wrap_flags(const Plan& plan, double seconds) {
    return plan.min_wrap_seconds != 0.0 && seconds > plan.min_wrap_seconds ? FLAG_WRAP_RISK : 0u;
}

std::vector<uint32_t> read_stable(const std::function<void(uint32_t*)>& read_once, size_t words, int max_reads) {
    std::vector<uint32_t> block(words), again(words);
    if (words == 0) {
        return block;
    }
    read_once(block.data());
    for (int i = 1; i < max_reads; i++) {
        read_once(again.data());
        const bool agree = again == block;
        block.swap(again);
        if (agree) {
            break;
        }
    }
    return block;
}

void add_register_deltas(const Plan& plan, const Reading& before, const Reading& after, std::vector<uint64_t>& totals) {
    const size_t n = std::min({before.values.size(), after.values.size(), totals.size()});
    for (size_t v = 0; v < n; v++) {
        if (is_register(plan.items[v % plan.items.size()])) {
            totals[v] += uint32_t(after.values[v] - before.values[v]);
        }
    }
}

std::string counter_name(ec::EthCounter counter) {
#define ETH_COUNTER_NAME(name) {ec::EthCounter::name, #name}
    static constexpr std::pair<ec::EthCounter, const char*> kNames[] = {
        ETH_COUNTER_NAME(TXQ_TRANSFER_CNT),
        ETH_COUNTER_NAME(TXQ_PKT_START_CNT),
        ETH_COUNTER_NAME(TXQ_PKT_END_CNT),
        ETH_COUNTER_NAME(TXQ_WORD_CNT),
        ETH_COUNTER_NAME(TXQ_RESEND_CNT),
        ETH_COUNTER_NAME(RXQ_WORD_CNT),
        ETH_COUNTER_NAME(RXQ_PKT_START_CNT),
        ETH_COUNTER_NAME(RXQ_PKT_END_CNT),
        ETH_COUNTER_NAME(RXQ_PKT_DROP_CNT),
        ETH_COUNTER_NAME(RXQ_BYTE_CNT),
        ETH_COUNTER_NAME(FW_RETRAIN_COUNT),
        ETH_COUNTER_NAME(FW_LINK_FLAP_COUNT),
        ETH_COUNTER_NAME(FW_LINK_POLL_ALIVE_COUNT),
        ETH_COUNTER_NAME(FW_FRAMES_TXD),
        ETH_COUNTER_NAME(FW_FRAMES_TXD_OK),
        ETH_COUNTER_NAME(FW_FRAMES_TXD_BADFCS),
        ETH_COUNTER_NAME(FW_BYTES_TXD),
        ETH_COUNTER_NAME(FW_BYTES_TXD_OK),
        ETH_COUNTER_NAME(FW_BYTES_TXD_BADFCS),
        ETH_COUNTER_NAME(FW_FRAMES_RXD),
        ETH_COUNTER_NAME(FW_FRAMES_RXD_OK),
        ETH_COUNTER_NAME(FW_FRAMES_RXD_BADFCS),
        ETH_COUNTER_NAME(FW_FRAMES_RXD_DROPPED),
        ETH_COUNTER_NAME(FW_BYTES_RXD),
        ETH_COUNTER_NAME(FW_BYTES_RXD_OK),
        ETH_COUNTER_NAME(FW_BYTES_RXD_BADFCS),
        ETH_COUNTER_NAME(FW_BYTES_RXD_DROPPED),
        ETH_COUNTER_NAME(FW_CORR_CW),
        ETH_COUNTER_NAME(FW_UNCORR_CW),
        ETH_COUNTER_NAME(FW_TXQ_RESEND_CNT),
        ETH_COUNTER_NAME(FW_RXQ_PKT_DROP),
        ETH_COUNTER_NAME(FW_CRC_ERR),
    };
#undef ETH_COUNTER_NAME
    for (const auto& [value, name] : kNames) {
        if (value == counter) {
            return name;
        }
    }
    return "UNDEF";
}

void begin_run(MetalContext& ctx, IDevice& device) {
    if (!ctx.rtoptions().get_profiler_eth_counters_enabled()) {
        return;
    }
    DeviceState& st = *state_of(ctx, device.id(), true);
    std::lock_guard<std::mutex> lock(st.mutex);
    try {
        if (prepare(ctx, device, st)) {
            // Measured first so the run window does not include it, and a run total can take the idle rate off.
            ensure_calibrated(ctx, device.id(), st);
            st.run_start = read_all(ctx, device.id(), st);
            st.last = st.run_start;
            st.run_registers.assign(st.plan.reading_size(), 0);
            st.longest_gap_seconds = 0;
        }
    } catch (const std::exception& e) {
        disable_after_failure(st, e);
    }
}

void end_run(MetalContext& ctx, IDevice& device) {
    if (!ctx.rtoptions().get_profiler_eth_counters_enabled()) {
        return;
    }
    const ChipId chip = device.id();
    DeviceState* found = state_of(ctx, chip, false);
    if (found == nullptr) {
        return;
    }
    {
        DeviceState& st = *found;
        std::lock_guard<std::mutex> lock(st.mutex);
        try {
            if (!st.disabled && st.run_start) {
                const Reading now = read_all(ctx, chip, st);
                advance(st, now);
                if (st.pending) {
                    // A program nobody waited for: its rows are written now, like any other launch.
                    const Pending pending = *st.pending;
                    st.pending.reset();
                    write_launch(st, chip, pending, now, FLAG_NOT_FINISHED);
                }
                write_run(st, chip, *st.run_start, now);
            }
        } catch (const std::exception& e) {
            disable_after_failure(st, e);
        }
    }
    std::lock_guard<std::mutex> lock(g_devices_mutex);
    g_devices.erase({ctx.get_context_id().get(), chip});
}

void begin_program(MetalContext& ctx, IDevice& device, const Program& program) {
    if (!ctx.rtoptions().get_profiler_eth_counters_enabled()) {
        return;
    }
    const ChipId chip = device.id();
    DeviceState& st = *state_of(ctx, chip, true);
    std::lock_guard<std::mutex> lock(st.mutex);
    try {
        if (!prepare(ctx, device, st)) {
            return;
        }
        ensure_calibrated(ctx, chip, st);
        Reading now = read_all(ctx, chip, st);
        advance(st, now);
        const bool overlapped = st.pending.has_value();
        if (overlapped) {
            // The earlier program is still in flight: close it at this instant, its number includes the new program.
            write_launch(st, chip, *st.pending, now, FLAG_OVERLAPPED);
        }
        st.pending = Pending{std::move(now), program.get_runtime_id(), overlapped ? FLAG_OVERLAPPED : 0u};
    } catch (const std::exception& e) {
        disable_after_failure(st, e);
    }
}

void end_pending(MetalContext& ctx, ChipId chip, std::optional<uint64_t> program_id) {
    if (!ctx.rtoptions().get_profiler_eth_counters_enabled()) {
        return;
    }
    DeviceState* found = state_of(ctx, chip, false);
    if (found == nullptr) {
        return;
    }
    DeviceState& st = *found;
    std::lock_guard<std::mutex> lock(st.mutex);
    if (!st.pending || (program_id && st.pending->program_id != *program_id)) {
        return;
    }
    const Pending pending = *st.pending;
    st.pending.reset();
    try {
        const Reading now = read_all(ctx, chip, st);
        advance(st, now);
        write_launch(st, chip, pending, now, 0u);
    } catch (const std::exception& e) {
        disable_after_failure(st, e);
    }
}

}  // namespace tt::tt_metal::eth_counters
