// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <vector>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"

namespace ttnn::operations::experimental {

// One decode step of the gated delta rule, evaluated as batched tile matmuls on the Tensix matrix unit.
// Returns {output, updated_state}. When in_place is true the updated state is written back into state.
std::vector<Tensor> gated_delta_rule_decode(
    const Tensor& state,
    const Tensor& q,
    const Tensor& k,
    const Tensor& v,
    const Tensor& decay,
    const Tensor& beta,
    bool in_place = true,
    const std::optional<DeviceComputeKernelConfig>& compute_kernel_config = std::nullopt);

}  // namespace ttnn::operations::experimental
