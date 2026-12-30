// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "mixed_bfp_matmul_program_factory.hpp"

#include <algorithm>
#include <string>
#include <vector>

#include <tt-metalium/constants.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/experimental/noc.hpp>

namespace ttnn::operations::experimental::mixed_bfp_matmul {

using namespace tt::tt_metal;

namespace {

constexpr uint32_t kTileBytesBfp8 = 1088;

CBDescriptor cb_from_tensor(uint32_t index, const Tensor& t, DataFormat fmt, uint32_t page_size, uint32_t total_size) {
    CBDescriptor cb;
    cb.total_size = total_size;
    cb.core_ranges = t.shard_spec()->grid;
    cb.format_descriptors = {
        CBFormatDescriptor{.buffer_index = static_cast<uint8_t>(index), .data_format = fmt, .page_size = page_size}};
    cb.tensor = &t.mesh_tensor();
    return cb;
}

CBDescriptor sync_cb(uint32_t index, const CoreRangeSet& cores) {
    CBDescriptor cb;
    cb.total_size = 64;
    cb.core_ranges = cores;
    cb.format_descriptors = {CBFormatDescriptor{
        .buffer_index = static_cast<uint8_t>(index), .data_format = DataFormat::UInt32, .page_size = 64}};
    return cb;
}

}  // namespace

ProgramDescriptor MixedBfpMatmulProgramFactory::create_descriptor(
    const MixedBfpMatmulParams& attrs, const MixedBfpMatmulInputs& in, Tensor& output) {
    auto* device = output.device();
    const auto& a_shard = in.activation.shard_spec().value();
    const CoreRangeSet cores = a_shard.grid;
    const auto core_list = corerange_to_cores(cores, std::nullopt, true);
    const uint32_t num_cores = core_list.size();

    const uint32_t K = in.activation.logical_shape()[-1];
    const uint32_t kt = K / tt::constants::TILE_WIDTH;
    const uint32_t sbk = attrs.subblock_k;
    const uint32_t nsb = kt / sbk;
    const uint32_t per_core_n = output.shard_spec()->shape[1] / tt::constants::TILE_WIDTH / attrs.split;
    const uint32_t nit = per_core_n * nsb;
    const uint32_t fmt_off = tt::align(64 + 4 * nit, 64);
    const uint32_t meta_bytes = tt::align(fmt_off + 4 * per_core_n * kt, 64);

    // DRAM bank -> preferred worker core, and the ring order of cores that share a bank.
    const auto prim = device->get_optimal_dram_bank_to_logical_worker_assignment(NOC::NOC_0);
    const uint32_t banks = prim.size();
    TT_FATAL(
        num_cores == banks * attrs.cores_per_bank,
        "mixed_bfp_matmul: {} cores on the activation grid, expected banks ({}) * cores_per_bank ({})",
        num_cores,
        banks,
        attrs.cores_per_bank);

    ProgramDescriptor desc;

    const uint32_t act_tile_bytes = tt::tile_size(DataFormat::Float16_b);  // activation uses 1x32 tiles: fixed below
    (void)act_tile_bytes;
    const auto& a_tile = in.activation.tensor_spec().tile();
    const uint32_t a_page = a_tile.get_tile_size(DataFormat::Float16_b);
    desc.cbs.push_back(cb_from_tensor(0, in.activation, DataFormat::Float16_b, a_page, kt * a_page));

    const uint32_t in1_bytes = sbk * 3 * kTileBytesBfp8;
    desc.cbs.push_back(cb_from_tensor(1, in.in1_cb, DataFormat::Bfp8_b, tt::tile_size(DataFormat::Bfp8_b), in1_bytes));

    const uint32_t out_tiles = per_core_n * attrs.split;
    const uint32_t bf16_tile = tt::tile_size(DataFormat::Float16_b);
    desc.cbs.push_back(cb_from_tensor(2, output, DataFormat::Float16_b, bf16_tile, out_tiles * bf16_tile));
    desc.cbs.push_back(sync_cb(3, cores));
    desc.cbs.push_back(sync_cb(4, cores));

    const std::string kernel_path =
        "ttnn/cpp/ttnn/operations/experimental/mixed_bfp_matmul/device/kernels/mixed_bfp_matmul_kernel.cpp";
    const KernelDescriptor::IncludePaths includes{
        "ttnn/cpp/ttnn/operations/experimental/mixed_bfp_matmul/device/kernels"};

    KernelDescriptor::NamedCompileTimeArgs common_ct = {
        {"subblock_k", sbk},
        {"per_core_n", per_core_n},
        {"num_subblocks_k", nsb},
        {"fmt_off", fmt_off},
        {"split", attrs.split},
        {"cb_in1_size_bytes", in1_bytes},
    };

    // Reader (NCRISC): streams metadata and compressed weight blocks from DRAM.
    KernelDescriptor reader;
    reader.kernel_source = kernel_path;
    reader.core_ranges = cores;
    reader.named_compile_time_args = common_ct;
    reader.named_compile_time_args.push_back({"noc_max_page_size", 16384});
    reader.named_compile_time_args.push_back({"meta_stride", attrs.cores_per_bank * meta_bytes});
    reader.named_compile_time_args.push_back({"meta_bytes", meta_bytes});
    reader.named_compile_time_args.push_back({"cores_per_bank", attrs.cores_per_bank});
    reader.config =
        DataMovementConfigDescriptor{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default};
    reader.compiler_include_paths = includes;
    reader.emplace_common_runtime_args(
        {attrs.first, attrs.count, in.metadata.buffer(), in.weights.buffer(), in.scratch.buffer()});

    std::vector<uint32_t> bank_ids;
    for (uint32_t bi = 0; bi < banks; bi++) {
        uint32_t vc = bi & 3;
        for (uint32_t j = 0; j < bi; j++) {
            if (prim[j].y == prim[bi].y && (bank_ids[j] & 3) == (bi & 3)) {
                vc = (vc + 1) & 3;
                break;
            }
        }
        bank_ids.push_back(bi);
        for (uint32_t o = 0; o < attrs.cores_per_bank; o++) {
            const CoreCoord c(prim[bi].x + o, prim[bi].y);
            const CoreCoord nxt(prim[bi].x + (o + 1) % attrs.cores_per_bank, prim[bi].y);
            TT_FATAL(
                cores.contains(c), "mixed_bfp_matmul: expected compute core ({}, {}) on the activation grid", c.x, c.y);
            const auto nn = device->worker_core_from_logical_core(nxt);
            reader.emplace_runtime_args(c, {bi, vc, o, static_cast<uint32_t>(nn.x), static_cast<uint32_t>(nn.y)});
        }
    }

    // Compute (TRISC): compressed mixed-format matmul with optional FP32 destination accumulation.
    KernelDescriptor compute;
    compute.kernel_source = kernel_path;
    compute.core_ranges = cores;
    compute.named_compile_time_args = common_ct;
    compute.config = ComputeConfigDescriptor{
        .math_fidelity = attrs.math_fidelity,
        .fp32_dest_acc_en = attrs.fp32_dest_acc,
        .dst_full_sync_en = false,
        .math_approx_mode = false,
    };
    if (attrs.fp32_dest_acc) {
        compute.defines = {{"TT_FP32_ACC", "1"}};
    }
    compute.compiler_include_paths = includes;
    // Common arg 5: L1 address of the weight CB backing tensor, bound so cache hits patch it.
    compute.emplace_common_runtime_args(
        {attrs.first, attrs.count, in.metadata.buffer(), in.weights.buffer(), in.scratch.buffer(), in.in1_cb.buffer()});

    desc.kernels.push_back(std::move(reader));
    desc.kernels.push_back(std::move(compute));
    desc.semaphores.push_back(SemaphoreDescriptor{.id = 0, .core_ranges = cores, .initial_value = 0});
    return desc;
}

}  // namespace ttnn::operations::experimental::mixed_bfp_matmul
