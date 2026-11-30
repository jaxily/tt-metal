// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string_view>
#include <vector>

#include <tt-metalium/vocabulary/device_types.hpp>

namespace tt::llrt {
class RunTimeOptions;
}
namespace tt::tt_metal {
class IDevice;
class Program;
class MetalContext;
}  // namespace tt::tt_metal

// What the host-side counter captures (DRAM and ethernet) share: their log files and one entry point per hook site.
namespace tt::tt_metal::host_capture {

std::filesystem::path log_path(std::string_view name);

// The first write of a process starts a fresh file with the header. Callers hold the mutex of the log.
std::ofstream open_log(std::string_view name, std::string_view header, bool& started);

// Upper median; v is not empty.
double median(std::vector<double> v);

// Logs once per process which enabled captures cannot follow programs enqueued through fast dispatch.
void warn_fast_dispatch(const llrt::RunTimeOptions& rtoptions);

// Hooks of the device open and close, of each slow-dispatch program and of the context teardown. Each capture
// ignores them unless its option is set.
void begin_run(MetalContext& ctx, IDevice& device);
void end_run(MetalContext& ctx, IDevice& device);
void begin_program(MetalContext& ctx, IDevice& device, const Program& program);
void end_pending(MetalContext& ctx, ChipId chip, std::optional<uint64_t> program_id = std::nullopt);
void release(MetalContext& ctx);

}  // namespace tt::tt_metal::host_capture
