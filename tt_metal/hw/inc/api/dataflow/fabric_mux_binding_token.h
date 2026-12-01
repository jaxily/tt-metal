// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

// Codegen-emitted handles for a Metal 2.0 kernel's fabric mux bindings (KernelAdvancedOptions::FabricMuxBinding).
// The user never constructs these types. The generated token is in fabric_mux::v1 or fabric_mux::v2, after the version
// of the bound FabricMuxSpec, and takes the place of the mux client's runtime args:
//   auto mux = tt::tt_fabric::build_connection_to_program_local_fabric_mux(fabric_mux::v1::to_receiver);
//   tt::tt_fabric::fabric_client_connect(mux);
//   ...
//   tt::tt_fabric::fabric_client_disconnect(mux);
//   tt::tt_fabric::fabric_endpoint_terminate(fabric_mux::v1::to_receiver);
//
//   auto mux = tt::tt_fabric::FabricMuxV2Sender<>::build_from_binding(fabric_mux::v2::to_receiver);
//   mux.open();
//   ...
//   mux.close();
// A kernel source that is used with and without the binding gets a pointer to the token, or nullptr:
//   if (const auto* token = fabric_mux::v1::get_token_if_present<"to_receiver">()) { ... }

// The binding of a client kernel to a V1 fabric mux.
class FabricMuxV1BindingToken {
public:
    explicit constexpr FabricMuxV1BindingToken(uint32_t rta_word) noexcept : rta_word_(rta_word) {}

    // The index of the binding's first word in the kernel's runtime args.
    constexpr uint32_t rta_word() const noexcept { return rta_word_; }

private:
    uint32_t rta_word_;
};

// The binding of a client kernel to a V2 fabric mux.
class FabricMuxV2BindingToken {
public:
    explicit constexpr FabricMuxV2BindingToken(uint32_t rta_word) noexcept : rta_word_(rta_word) {}

    // The index of the binding's first word in the kernel's runtime args.
    constexpr uint32_t rta_word() const noexcept { return rta_word_; }

private:
    uint32_t rta_word_;
};
