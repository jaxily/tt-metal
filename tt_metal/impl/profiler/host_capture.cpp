// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "host_capture.hpp"

#include <algorithm>
#include <mutex>
#include <system_error>

#include <tt-logger/tt-logger.hpp>

#include "impl/context/metal_context.hpp"
#include "impl/profiler/dram_counters.hpp"
#include "impl/profiler/eth_counters.hpp"
#include "impl/profiler/profiler_paths.hpp"
#include "llrt/rtoptions.hpp"

namespace tt::tt_metal::host_capture {

std::filesystem::path log_path(std::string_view name) {
    const std::filesystem::path dir = get_profiler_logs_dir();
    std::error_code error;
    std::filesystem::create_directories(dir, error);
    return dir / name;
}

std::ofstream open_log(std::string_view name, std::string_view header, bool& started) {
    std::ofstream out(log_path(name), started ? std::ios::app : std::ios::trunc);
    if (!started) {
        out << header << "\n";
    }
    started = true;
    return out;
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

void warn_fast_dispatch(const llrt::RunTimeOptions& rtoptions) {
    if (rtoptions.get_profiler_dram_counters_enabled()) {
        static std::once_flag warned;
        std::call_once(warned, [] {
            log_warning(
                tt::LogMetal,
                "TT_METAL_PROFILE_DRAM_COUNTERS measures slow dispatch only: programs enqueued through fast dispatch "
                "are not captured.");
        });
    }
    if (rtoptions.get_profiler_eth_counters_enabled()) {
        static std::once_flag warned;
        std::call_once(warned, [] {
            log_warning(
                tt::LogMetal,
                "TT_METAL_PROFILE_ETH_COUNTERS measures slow dispatch programs one by one: with fast dispatch only "
                "the totals from device open to device close are written.");
        });
    }
}

void begin_run(MetalContext& ctx, IDevice& device) { eth_counters::begin_run(ctx, device); }

void end_run(MetalContext& ctx, IDevice& device) { eth_counters::end_run(ctx, device); }

void begin_program(MetalContext& ctx, IDevice& device, const Program& program) {
    dram_counters::begin_program(ctx, device, program);
    eth_counters::begin_program(ctx, device, program);
}

void end_pending(MetalContext& ctx, ChipId chip, std::optional<uint64_t> program_id) {
    dram_counters::end_pending(ctx, chip, program_id);
    eth_counters::end_pending(ctx, chip, program_id);
}

void release(MetalContext& ctx) { dram_counters::release(ctx); }

}  // namespace tt::tt_metal::host_capture
