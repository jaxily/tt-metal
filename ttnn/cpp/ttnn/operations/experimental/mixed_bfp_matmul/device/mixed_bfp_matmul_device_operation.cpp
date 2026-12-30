// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "mixed_bfp_matmul_device_operation.hpp"

#include "ttnn/device_operation.hpp"
#include "ttnn/tensor/tensor_ops.hpp"

namespace ttnn::operations::experimental::mixed_bfp_matmul {

using tt::tt_metal::Layout;
using tt::tt_metal::StorageType;

void MixedBfpMatmulDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& attrs, const tensor_args_t& in) {
    TT_FATAL(in.activation.storage_type() == StorageType::DEVICE, "mixed_bfp_matmul: activation must be on device");
    TT_FATAL(in.activation.dtype() == DataType::BFLOAT16, "mixed_bfp_matmul: activation must be BFLOAT16");
    TT_FATAL(in.activation.layout() == Layout::TILE, "mixed_bfp_matmul: activation must be TILE layout");
    TT_FATAL(
        in.activation.is_sharded() && in.activation.shard_spec().has_value(),
        "mixed_bfp_matmul: activation must be sharded in L1");
    TT_FATAL(in.weights.dtype() == DataType::UINT8, "mixed_bfp_matmul: packed weights must be UINT8");
    TT_FATAL(in.metadata.dtype() == DataType::UINT8, "mixed_bfp_matmul: metadata must be UINT8");
    TT_FATAL(in.scratch.is_sharded(), "mixed_bfp_matmul: scratch must be L1 sharded");
    TT_FATAL(in.in1_cb.is_sharded(), "mixed_bfp_matmul: in1_cb must be L1 sharded");
    TT_FATAL(
        attrs.subblock_k > 0 && attrs.subblock_k % 2 == 0,
        "mixed_bfp_matmul: subblock_k must be a positive even number");
    const uint32_t kt = in.activation.logical_shape()[-1] / tt::constants::TILE_WIDTH;
    TT_FATAL(
        kt % attrs.subblock_k == 0,
        "mixed_bfp_matmul: K tiles ({}) must be divisible by subblock_k ({})",
        kt,
        attrs.subblock_k);
    TT_FATAL(
        (kt / attrs.subblock_k) % attrs.split == 0,
        "mixed_bfp_matmul: split ({}) must divide the number of K subblocks",
        attrs.split);
    TT_FATAL(attrs.count >= 1, "mixed_bfp_matmul: count must be >= 1");
    if (in.output.has_value()) {
        TT_FATAL(in.output->dtype() == DataType::BFLOAT16, "mixed_bfp_matmul: output must be BFLOAT16");
        TT_FATAL(
            in.output->is_sharded() && in.output->shard_spec().has_value(),
            "mixed_bfp_matmul: output must be L1 width sharded");
    }
}

MixedBfpMatmulDeviceOperation::spec_return_value_t MixedBfpMatmulDeviceOperation::compute_output_specs(
    const operation_attributes_t&, const tensor_args_t& in) {
    TT_FATAL(
        in.output.has_value(),
        "mixed_bfp_matmul: pass a preallocated L1 width-sharded output tensor ([1, N * split], BFLOAT16 TILE)");
    return in.output->tensor_spec();
}

MixedBfpMatmulDeviceOperation::tensor_return_value_t MixedBfpMatmulDeviceOperation::create_output_tensors(
    const operation_attributes_t&, const tensor_args_t& in) {
    return in.output.value();
}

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
    tt::tt_metal::MathFidelity math_fidelity) {
    using OperationType = ttnn::operations::experimental::mixed_bfp_matmul::MixedBfpMatmulDeviceOperation;
    auto attrs = OperationType::operation_attributes_t{
        .subblock_k = subblock_k,
        .split = split,
        .cores_per_bank = cores_per_bank,
        .first = first,
        .count = count,
        .fp32_dest_acc = fp32_dest_acc,
        .math_fidelity = math_fidelity,
    };
    auto inputs = OperationType::tensor_args_t{activation, weights, metadata, in1_cb, scratch, output};
    return ttnn::device_operation::launch<OperationType>(attrs, inputs);
}
}  // namespace ttnn::prim
