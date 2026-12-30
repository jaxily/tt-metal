// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>

#include "ttnn/tensor/tensor.hpp"

namespace ttnn::operations::experimental {

Tensor mixed_bfp_matmul(
    const Tensor& activation,
    const Tensor& weights,
    const Tensor& metadata,
    const Tensor& in1_cb,
    const Tensor& scratch,
    const std::optional<Tensor>& output = std::nullopt,
    uint32_t subblock_k = 32,
    uint32_t split = 1,
    uint32_t cores_per_bank = 4,
    uint32_t first = 0,
    uint32_t count = 1,
    bool fp32_dest_acc = true,
    tt::tt_metal::MathFidelity math_fidelity = tt::tt_metal::MathFidelity::HiFi4);

}  // namespace ttnn::operations::experimental
