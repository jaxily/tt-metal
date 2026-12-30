// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"

namespace ttnn::operations::experimental::mixed_bfp_matmul {

struct MixedBfpMatmulParams {
    uint32_t subblock_k = 32;
    uint32_t split = 1;
    uint32_t cores_per_bank = 4;
    uint32_t first = 0;
    uint32_t count = 1;
    bool fp32_dest_acc = true;
    tt::tt_metal::MathFidelity math_fidelity = tt::tt_metal::MathFidelity::HiFi4;
};

struct MixedBfpMatmulInputs {
    Tensor activation;  // [num_cores, K] BF16 TILE, height sharded in L1, one row-tile shard per core
    Tensor weights;     // packed mixed BFP8/BFP4/BFP2 tiles, UINT8 ROW_MAJOR, width sharded in DRAM by bank
    Tensor metadata;    // per-matrix, per-bank, per-core metadata blocks, UINT8 ROW_MAJOR, width sharded in DRAM
    Tensor in1_cb;      // L1 backing for the weight circular buffer, width sharded on the compute grid
    Tensor scratch;     // L1 scratch for one metadata block per core, height sharded on the compute grid
    std::optional<Tensor> output;  // [1, N * split] BF16 TILE, width sharded on the compute grid
};

}  // namespace ttnn::operations::experimental::mixed_bfp_matmul
