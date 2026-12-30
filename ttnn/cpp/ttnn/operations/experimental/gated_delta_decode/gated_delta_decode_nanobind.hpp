// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn-nanobind/nanobind_fwd.hpp"

namespace ttnn::operations::experimental::gated_delta_decode::detail {
namespace nb = nanobind;
void bind_gated_delta_rule_decode(nb::module_& mod);
}  // namespace ttnn::operations::experimental::gated_delta_decode::detail
