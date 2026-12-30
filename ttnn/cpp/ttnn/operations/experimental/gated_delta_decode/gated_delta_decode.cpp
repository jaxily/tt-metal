// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/experimental/gated_delta_decode/gated_delta_decode.hpp"

#include <tt-metalium/constants.hpp>

#include "ttnn/operations/matmul/matmul.hpp"
#include "ttnn/operations/eltwise/binary/binary.hpp"

namespace ttnn::operations::experimental {

namespace {

using tt::tt_metal::Layout;
using tt::tt_metal::StorageType;

void check_fp32_tile(const Tensor& t, const char* name) {
    TT_FATAL(t.storage_type() == StorageType::DEVICE, "gated_delta_rule_decode: {} must be on device", name);
    TT_FATAL(t.layout() == Layout::TILE, "gated_delta_rule_decode: {} must be TILE layout", name);
    TT_FATAL(t.dtype() == DataType::FLOAT32, "gated_delta_rule_decode: {} must be FLOAT32, got {}", name, t.dtype());
    TT_FATAL(t.logical_shape().rank() == 4, "gated_delta_rule_decode: {} must be rank 4", name);
}

}  // namespace

std::vector<Tensor> gated_delta_rule_decode(
    const Tensor& state,
    const Tensor& q,
    const Tensor& k,
    const Tensor& v,
    const Tensor& decay,
    const Tensor& beta,
    bool in_place,
    const std::optional<DeviceComputeKernelConfig>& compute_kernel_config) {
    for (const auto& [t, name] :
         {std::pair<const Tensor&, const char*>{state, "state"},
          {q, "q"},
          {k, "k"},
          {v, "v"},
          {decay, "decay"},
          {beta, "beta"}}) {
        check_fp32_tile(t, name);
    }

    const auto& ss = state.logical_shape();
    const uint32_t heads = ss[1];
    const uint32_t dk = ss[2];
    const uint32_t dv = ss[3];
    TT_FATAL(ss[0] == 1, "gated_delta_rule_decode: state must be [1, H, Dk, Dv], got batch {}", ss[0]);
    TT_FATAL(
        dk % tt::constants::TILE_HEIGHT == 0 && dv % tt::constants::TILE_WIDTH == 0,
        "gated_delta_rule_decode: Dk ({}) and Dv ({}) must be multiples of 32",
        dk,
        dv);
    auto check_row = [&](const Tensor& t, const char* name, uint32_t dim) {
        const auto& s = t.logical_shape();
        TT_FATAL(
            s[0] == 1 && s[1] == heads && s[3] == dim && s[2] <= tt::constants::TILE_HEIGHT,
            "gated_delta_rule_decode: {} must be [1, H={}, R<=32, {}], with the vector in row 0",
            name,
            heads,
            dim);
    };
    check_row(q, "q", dk);
    check_row(k, "k", dk);
    check_row(v, "v", dv);
    for (const auto& [t, name] : {std::pair<const Tensor&, const char*>{decay, "decay"}, {beta, "beta"}}) {
        const auto& s = t.logical_shape();
        TT_FATAL(
            s[0] == 1 && s[1] == heads && s[2] == 1 && s[3] == 1,
            "gated_delta_rule_decode: {} must be [1, H, 1, 1]",
            name);
    }

    const DeviceComputeKernelConfig cfg = compute_kernel_config.value_or(ComputeKernelConfig{
        .math_fidelity = tt::tt_metal::MathFidelity::HiFi4,
        .math_approx_mode = false,
        .fp32_dest_acc_en = true,
        .packer_l1_acc = false,
    });

    // 1. S <- decay * S. decay is [1, H, 1, 1] and broadcasts over the Dk x Dv state.
    Tensor s_new =
        in_place ? ttnn::multiply(state, decay, std::nullopt, std::nullopt, state) : ttnn::multiply(state, decay);

    // 2. mem = k @ S:  [1, H, 32, Dk] x [1, H, Dk, Dv] -> [1, H, 32, Dv]
    Tensor mem = ttnn::matmul(
        k,
        s_new,
        /*transpose_a=*/false,
        /*transpose_b=*/false,
        std::nullopt,
        std::nullopt,
        std::nullopt,
        std::nullopt,
        cfg);

    // 3. delta = (v - mem) * beta
    Tensor delta = ttnn::subtract(v, mem);
    delta = ttnn::multiply(delta, beta);

    // 4. S <- S + k^T @ delta (rank-1 update): [1, H, Dk, 32] x [1, H, 32, Dv] -> [1, H, Dk, Dv]
    Tensor upd = ttnn::matmul(
        k,
        delta,
        /*transpose_a=*/true,
        /*transpose_b=*/false,
        std::nullopt,
        std::nullopt,
        std::nullopt,
        std::nullopt,
        cfg);
    ttnn::add(s_new, upd, std::nullopt, std::nullopt, s_new);

    // 5. o = q @ S
    Tensor out = ttnn::matmul(
        q,
        s_new,
        /*transpose_a=*/false,
        /*transpose_b=*/false,
        std::nullopt,
        std::nullopt,
        std::nullopt,
        std::nullopt,
        cfg);
    return {out, s_new};
}

}  // namespace ttnn::operations::experimental
