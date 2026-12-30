// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/experimental/mixed_bfp_matmul/mixed_bfp_matmul.hpp"
#include "device/mixed_bfp_matmul_device_operation.hpp"

namespace ttnn::operations::experimental {

Tensor mixed_bfp_matmul(
    const Tensor& activation,
    const Tensor& weights,
    const Tensor& metadata,
    const Tensor& in1_cb,
    const Tensor& scratch,
    const std::optional<Tensor>& output,
    uint32_t subblock_k,
    uint32_t split,
    uint32_t cores_per_bank,
    uint32_t first,
    uint32_t count,
    bool fp32_dest_acc,
    tt::tt_metal::MathFidelity math_fidelity) {
    return ttnn::prim::mixed_bfp_matmul(
        activation,
        weights,
        metadata,
        in1_cb,
        scratch,
        output,
        subblock_k,
        split,
        cores_per_bank,
        first,
        count,
        fp32_dest_acc,
        math_fidelity);
}

}  // namespace ttnn::operations::experimental
