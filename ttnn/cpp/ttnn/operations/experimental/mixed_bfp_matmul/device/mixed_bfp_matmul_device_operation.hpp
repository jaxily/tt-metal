// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <variant>

#include "ttnn/device_operation.hpp"
#include "mixed_bfp_matmul_device_operation_types.hpp"
#include "mixed_bfp_matmul_program_factory.hpp"

namespace ttnn::operations::experimental::mixed_bfp_matmul {

struct MixedBfpMatmulDeviceOperation {
    using operation_attributes_t = MixedBfpMatmulParams;
    using tensor_args_t = MixedBfpMatmulInputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<MixedBfpMatmulProgramFactory>;

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

}  // namespace ttnn::operations::experimental::mixed_bfp_matmul

namespace ttnn::prim {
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
    tt::tt_metal::MathFidelity math_fidelity);
}  // namespace ttnn::prim
