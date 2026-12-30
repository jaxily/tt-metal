// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "mixed_bfp_matmul_device_operation_types.hpp"
#include <tt-metalium/workload/legacy/program_descriptors.hpp>

namespace ttnn::operations::experimental::mixed_bfp_matmul {

struct MixedBfpMatmulProgramFactory {
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const MixedBfpMatmulParams& attrs, const MixedBfpMatmulInputs& inputs, Tensor& output);
};

}  // namespace ttnn::operations::experimental::mixed_bfp_matmul
