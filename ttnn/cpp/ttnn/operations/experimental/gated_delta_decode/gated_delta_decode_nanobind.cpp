// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "gated_delta_decode_nanobind.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/vector.h>

#include "ttnn-nanobind/bind_function.hpp"
#include "ttnn/operations/experimental/gated_delta_decode/gated_delta_decode.hpp"

namespace ttnn::operations::experimental::gated_delta_decode::detail {

void bind_gated_delta_rule_decode(nb::module_& mod) {
    ttnn::bind_function<"gated_delta_rule_decode", "ttnn.experimental.">(
        mod,
        R"doc(
        One decode step of the gated delta rule (Gated DeltaNet recurrence), evaluated as batched tile
        matrix multiplies on the Tensix matrix unit instead of scalar code on the data-movement RISCs.

        For each head h with state S[h] of shape [Dk, Dv]:

            S = S * decay[h]
            delta = (v[h] - k[h] @ S) * beta[h]
            S = S + k[h]^T @ delta
            o[h] = q[h] @ S

        q, k and v must already be normalized/scaled by the caller (for Qwen-style models:
        L2-normalized q and k, q scaled by Dk ** -0.5), and decay/beta must already be the
        per-head gate values. The causal convolution and the gated RMSNorm are not part of this op.

        Args:
            state (ttnn.Tensor): [1, H, Dk, Dv] FLOAT32 TILE recurrent state.
            q (ttnn.Tensor): [1, H, 32, Dk] FLOAT32 TILE, query in row 0 of each tile row.
            k (ttnn.Tensor): [1, H, 32, Dk] FLOAT32 TILE, key in row 0.
            v (ttnn.Tensor): [1, H, 32, Dv] FLOAT32 TILE, value in row 0.
            decay (ttnn.Tensor): [1, H, 1, 1] FLOAT32 TILE per-head decay (multiplicative).
            beta (ttnn.Tensor): [1, H, 1, 1] FLOAT32 TILE per-head write strength.

        Keyword Args:
            in_place (bool): update state in place (default True). When False the state is not modified.
            compute_kernel_config (ttnn.DeviceComputeKernelConfig, optional): defaults to HiFi4 with
                FP32 destination accumulation.

        Returns:
            List[ttnn.Tensor]: [output, updated_state]. output is [1, H, 32, Dv] FLOAT32 TILE with
            the result in row 0. updated_state is state itself when in_place is True.
        )doc",
        &ttnn::operations::experimental::gated_delta_rule_decode,
        nb::arg("state").noconvert(),
        nb::arg("q").noconvert(),
        nb::arg("k").noconvert(),
        nb::arg("v").noconvert(),
        nb::arg("decay").noconvert(),
        nb::arg("beta").noconvert(),
        nb::kw_only(),
        nb::arg("in_place") = true,
        nb::arg("compute_kernel_config") = nb::none());
}

}  // namespace ttnn::operations::experimental::gated_delta_decode::detail
