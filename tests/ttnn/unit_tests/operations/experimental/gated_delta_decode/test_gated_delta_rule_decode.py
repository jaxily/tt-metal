# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for ttnn.experimental.gated_delta_rule_decode against a torch reference.

Run (needs one free Blackhole or Wormhole device):
    pytest tests/ttnn/unit_tests/operations/experimental/gated_delta_decode/test_gated_delta_rule_decode.py
"""

import pytest
import torch

import ttnn


def torch_gated_delta_step(state, q, k, v, decay, beta):
    """Reference for one gated delta rule step.

    state: [H, Dk, Dv], q/k: [H, Dk], v: [H, Dv], decay/beta: [H].
    S = S * decay; delta = (v - k @ S) * beta; S = S + k^T @ delta; o = q @ S
    """
    s = state * decay[:, None, None]
    mem = torch.einsum("hk,hkv->hv", k, s)
    delta = (v - mem) * beta[:, None]
    s = s + torch.einsum("hk,hv->hkv", k, delta)
    o = torch.einsum("hk,hkv->hv", q, s)
    return o, s


def comp_pcc(a, b, threshold):
    a = a.float().reshape(-1)
    b = b.float().reshape(-1)
    if torch.all(a == b):
        return True, 1.0
    pcc = torch.corrcoef(torch.stack([a, b]))[0, 1].item()
    return pcc >= threshold, pcc


def rel_l2(a, b):
    a = a.float().reshape(-1)
    b = b.float().reshape(-1)
    return (torch.linalg.norm(a - b) / torch.linalg.norm(b).clamp_min(1e-12)).item()


def to_row_tile(x, heads, dim):
    """[H, D] -> [1, H, 32, D] with the vector in row 0."""
    t = torch.zeros(1, heads, 32, dim, dtype=torch.float32)
    t[0, :, 0, :] = x
    return t


def upload(t, device):
    return ttnn.from_torch(
        t.contiguous(),
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


# (heads, Dk, Dv): Qwen3.8-27B uses 48 value heads of 128x128; the others check non-square and small shapes.
SHAPES = [(48, 128, 128), (16, 128, 128), (4, 64, 128), (8, 128, 64), (1, 32, 32)]


@pytest.mark.parametrize("heads, dk, dv", SHAPES)
@pytest.mark.parametrize("steps", [1, 8])
def test_gated_delta_rule_decode_vs_torch(device, heads, dk, dv, steps):
    torch.manual_seed(heads * 1000 + dk * 10 + dv + steps)
    state = torch.randn(heads, dk, dv) * 0.1
    state_ref = state.clone()
    state_dev = upload(state.unsqueeze(0), device)

    for _ in range(steps):
        q = torch.nn.functional.normalize(torch.randn(heads, dk), dim=-1) * dk**-0.5
        k = torch.nn.functional.normalize(torch.randn(heads, dk), dim=-1)
        v = torch.randn(heads, dv)
        decay = torch.rand(heads) * 0.5 + 0.5  # (0.5, 1.0]
        beta = torch.rand(heads)

        o_ref, state_ref = torch_gated_delta_step(state_ref, q, k, v, decay, beta)

        out_dev, state_out = ttnn.experimental.gated_delta_rule_decode(
            state_dev,
            upload(to_row_tile(q, heads, dk), device),
            upload(to_row_tile(k, heads, dk), device),
            upload(to_row_tile(v, heads, dv), device),
            upload(decay.reshape(1, heads, 1, 1), device),
            upload(beta.reshape(1, heads, 1, 1), device),
        )
        o = ttnn.to_torch(out_dev).float()[0, :, 0, :]
        s = ttnn.to_torch(state_out).float()[0]

        ok_o, pcc_o = comp_pcc(o_ref, o, 0.999)
        ok_s, pcc_s = comp_pcc(state_ref, s, 0.999)
        assert ok_o, f"output PCC {pcc_o}"
        assert ok_s, f"state PCC {pcc_s}"
        assert rel_l2(o, o_ref) < 0.01, f"output rel L2 {rel_l2(o, o_ref)}"
        assert rel_l2(s, state_ref) < 0.01, f"state rel L2 {rel_l2(s, state_ref)}"

    # In-place update must have landed in the caller's state tensor.
    s_inplace = ttnn.to_torch(state_dev).float()[0]
    assert rel_l2(s_inplace, state_ref) < 0.01


def test_gated_delta_rule_decode_not_in_place_keeps_state(device):
    torch.manual_seed(7)
    heads, dk, dv = 4, 128, 128
    state = torch.randn(heads, dk, dv) * 0.1
    state_dev = upload(state.unsqueeze(0), device)
    q = torch.randn(heads, dk)
    k = torch.randn(heads, dk)
    v = torch.randn(heads, dv)
    decay = torch.rand(heads)
    beta = torch.rand(heads)
    _, s_ref = torch_gated_delta_step(state, q, k, v, decay, beta)
    _, s_new = ttnn.experimental.gated_delta_rule_decode(
        state_dev,
        upload(to_row_tile(q, heads, dk), device),
        upload(to_row_tile(k, heads, dk), device),
        upload(to_row_tile(v, heads, dv), device),
        upload(decay.reshape(1, heads, 1, 1), device),
        upload(beta.reshape(1, heads, 1, 1), device),
        in_place=False,
    )
    assert rel_l2(ttnn.to_torch(state_dev).float()[0], state) < 1e-6
    assert rel_l2(ttnn.to_torch(s_new).float()[0], s_ref) < 0.01
