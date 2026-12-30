// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "mixed_bfp_matmul_nanobind.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>

#include "ttnn-nanobind/bind_function.hpp"
#include "ttnn/operations/experimental/mixed_bfp_matmul/mixed_bfp_matmul.hpp"

namespace ttnn::operations::experimental::mixed_bfp_matmul::detail {

void bind_mixed_bfp_matmul(nb::module_& mod) {
    ttnn::bind_function<"mixed_bfp_matmul", "ttnn.experimental.">(
        mod,
        R"doc(
        Blackhole decode matmul (M = 1) of a BF16 activation row by weights stored as mixed BFP8/BFP4/BFP2 tiles,
        streamed from DRAM. Each 32x32 weight tile carries its own format, so sensitive tiles can stay at BFP8
        while others drop to BFP4 or BFP2. This is the kernel TinyTens used to fit Llama-3.3-70B on one P150a.

        Weights of several matrices with the same [K, N] shape can share one DRAM buffer; ``first`` and ``count``
        select a run of them, and the per-matrix metadata (DRAM offset, subblock byte sizes, per-tile formats)
        is read from DRAM, so a whole model can stay resident.

        Args:
            activation (ttnn.Tensor): [num_cores, K] BFLOAT16 TILE, height sharded in L1 (tile 1x32), the row
                replicated on every compute core.
            weights (ttnn.Tensor): packed mixed-BFP weights, UINT8 ROW_MAJOR, width sharded across DRAM banks.
            metadata (ttnn.Tensor): per-matrix metadata blocks, UINT8 ROW_MAJOR, width sharded across DRAM banks.
            in1_cb (ttnn.Tensor): L1 backing for the weight circular buffer, width sharded on the compute grid.
            scratch (ttnn.Tensor): L1 scratch holding one metadata block per core, height sharded.

        Keyword Args:
            output (ttnn.Tensor): required preallocated [1, N * split] BFLOAT16 TILE, width sharded in L1.
                With split > 1 the output holds ``split`` partial sums per output tile column.
            subblock_k (int): K tiles per streamed subblock (default 32, must be even).
            split (int): split-K factor (default 1).
            cores_per_bank (int): compute cores sharing each DRAM bank (default 4).
            first (int): index of the first matrix in the stack (default 0).
            count (int): number of consecutive matrices to multiply in one launch (default 1). With count > 1
                only the last result stays in ``output``.
            fp32_dest_acc (bool): FP32 destination accumulation (default True).
            math_fidelity: default HiFi4. The compressed custom-MM LLK computes at LoFi.

        Returns:
            ttnn.Tensor: ``output``.
        )doc",
        &ttnn::operations::experimental::mixed_bfp_matmul,
        nb::arg("activation").noconvert(),
        nb::arg("weights").noconvert(),
        nb::arg("metadata").noconvert(),
        nb::arg("in1_cb").noconvert(),
        nb::arg("scratch").noconvert(),
        nb::kw_only(),
        nb::arg("output") = nb::none(),
        nb::arg("subblock_k") = 32,
        nb::arg("split") = 1,
        nb::arg("cores_per_bank") = 4,
        nb::arg("first") = 0,
        nb::arg("count") = 1,
        nb::arg("fp32_dest_acc") = true,
        nb::arg("math_fidelity") = tt::tt_metal::MathFidelity::HiFi4);
}

}  // namespace ttnn::operations::experimental::mixed_bfp_matmul::detail
