# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for ttnn.experimental.mixed_bfp_matmul against a torch reference.

The reference multiplies the activation by the weights after a quantize/dequantize round trip through the
same per-tile BFP formats, so the error measured here is the kernel's, not the quantization's.

Run (needs one free Blackhole device):
    pytest tests/ttnn/unit_tests/operations/experimental/mixed_bfp_matmul/test_mixed_bfp_matmul.py
"""

import numpy as np
import pytest
import torch

import ttnn

TILE_BYTES = np.array([1088, 576, 320, 0], dtype=np.int64)  # bfp8, bfp4, bfp2, bfp0
DATA_FMT = np.array([6, 7, 15, 15], dtype=np.uint32)


def align(n, a=64):
    return (n + a - 1) // a * a


def pcc(a, b):
    a = np.asarray(a, np.float64).reshape(-1)
    b = np.asarray(b, np.float64).reshape(-1)
    return float(np.corrcoef(a, b)[0, 1])


def rel_l2(a, b):
    a = np.asarray(a, np.float64).reshape(-1)
    b = np.asarray(b, np.float64).reshape(-1)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-12))


def bank_order(a2d, banks):
    kt, nt = a2d.shape
    return a2d.reshape(kt, banks, nt // banks).transpose(1, 2, 0).reshape(banks, -1)


def assign_formats(kt, nt, bfp8_fraction, rng):
    """Per-tile format index: 0 = BFP8, 1 = BFP4."""
    a = np.ones((kt, nt), dtype=np.int64)
    a[rng.random((kt, nt)) < bfp8_fraction] = 0
    return a


def quantize_tiles(w, a2d):
    """Quantize/dequantize each 32x32 tile of w [K, N] with its assigned format."""
    b = ttnn._ttnn.bfp_utils
    pack = {0: b.pack_bfp8, 1: b.pack_bfp4}
    unpack = {0: b.unpack_bfp8, 1: b.unpack_bfp4}
    K, N = w.shape
    out = w.copy()
    for i in range(K // 32):
        for j in range(N // 32):
            f = int(a2d[i, j])
            t = np.ascontiguousarray(w[i * 32 : (i + 1) * 32, j * 32 : (j + 1) * 32])
            out[i * 32 : (i + 1) * 32, j * 32 : (j + 1) * 32] = np.asarray(
                unpack[f](np.asarray(pack[f](t.ravel())))
            ).reshape(32, 32)
    return out


def pack_matrix(w, a2d, banks):
    b = ttnn._ttnn.bfp_utils
    pack = {0: b.pack_bfp8, 1: b.pack_bfp4, 2: b.pack_bfp2}
    K, N = w.shape
    kt, nt = K // 32, N // 32
    tiles = w.reshape(kt, 32, banks, nt // banks, 32).transpose(2, 3, 0, 1, 4).reshape(banks, -1, 1024)
    order = bank_order(a2d, banks)
    out = []
    for bk in range(banks):
        f = order[bk]
        sizes = TILE_BYTES[f]
        offs = np.concatenate([[0], np.cumsum(sizes)[:-1]])
        buf = np.zeros(int(sizes.sum()), np.uint8)
        for fi, fn in pack.items():
            idx = np.nonzero(f == fi)[0]
            if not idx.size:
                continue
            sz = int(TILE_BYTES[fi])
            packed = np.asarray(fn(np.ascontiguousarray(tiles[bk, idx]).ravel(), row_major_input=True)).view(np.uint8)
            buf[(offs[idx][:, None] + np.arange(sz)).ravel()] = packed.reshape(idx.size, sz).ravel()
        out.append(buf)
    return out


def dram_buffer(dev, per_bank):
    banks, n = per_bank.shape
    dg = dev.dram_grid_size()
    dgrid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(dg.x - 1, dg.y - 1))])
    mc = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.DRAM,
        ttnn.ShardSpec(dgrid, [1, n], ttnn.ShardOrientation.ROW_MAJOR),
    )
    t = torch.from_numpy(np.ascontiguousarray(per_bank).reshape(1, banks * n))
    return ttnn.from_torch(t, dtype=ttnn.uint8, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=mc)


class Geometry:
    """Compute grid, shard layout and metadata layout for one [K, N] shape (mirrors TinyTens stack_matmul)."""

    def __init__(self, dev, K, N, cpb=4, sbk=32, split=1):
        self.dev, self.K, self.N, self.cpb, self.sbk, self.split = dev, K, N, cpb, sbk, split
        self.prim = ttnn.device.get_optimal_dram_bank_to_logical_worker_assignment(dev, ttnn.NOC.NOC_0)
        self.banks = len(self.prim)
        self.cores = [ttnn.CoreCoord(c.x + o, c.y) for c in self.prim for o in range(cpb)]
        self.grid = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in self.cores])
        self.kt = K // 32
        assert self.kt % sbk == 0 and sbk % 2 == 0
        self.nsb = self.kt // sbk
        assert self.nsb % split == 0
        nc = len(self.cores)
        assert N % (32 * nc) == 0, f"N={N} must be a multiple of {32 * nc}"
        self.per_n = N // 32 // nc
        self.nit = self.per_n * self.nsb
        self.fmt_off = align(64 + 4 * self.nit)
        self.meta_bytes = align(self.fmt_off + 4 * self.per_n * self.kt)
        tile = ttnn.Tile([1, 32])
        amc = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(self.grid, [1, K], ttnn.ShardOrientation.ROW_MAJOR),
        )
        self.a = ttnn.from_torch(
            torch.zeros(nc, K), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=amc, tile=tile
        )
        self.amc, self.tile = amc, tile
        ow = N * split
        omc = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(self.grid, [1, ow // nc], ttnn.ShardOrientation.ROW_MAJOR),
        )
        self.o = ttnn.from_torch(
            torch.zeros(1, ow), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=omc, tile=tile
        )
        cbw = sbk * 3 * 32
        cmc = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(self.grid, [32, cbw], ttnn.ShardOrientation.ROW_MAJOR),
        )
        self.cb1 = ttnn.from_torch(
            torch.zeros(1, 1, 32, cbw * nc),
            dtype=ttnn.bfloat8_b,
            layout=ttnn.TILE_LAYOUT,
            device=dev,
            memory_config=cmc,
            tile=ttnn.Tile([32, 32]),
        )
        smc = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(self.grid, [1, self.meta_bytes], ttnn.ShardOrientation.ROW_MAJOR),
        )
        self.scratch = ttnn.from_torch(
            torch.zeros(nc, self.meta_bytes, dtype=torch.uint8),
            dtype=ttnn.uint8,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=dev,
            memory_config=smc,
        )

    def set_input(self, x):
        host = ttnn.from_torch(
            x.float().repeat(len(self.cores), 1),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            memory_config=self.amc,
            tile=self.tile,
        )
        ttnn.copy_host_to_device_tensor(host, self.a)

    def output(self):
        y = ttnn.to_torch(self.o).float().reshape(self.N // 32, self.split, 32)
        return y.sum(1).reshape(1, self.N).numpy()

    def metadata(self, a2d, base_off):
        order = bank_order(a2d, self.banks)
        per = self.per_n * self.kt
        out = np.zeros((self.banks, self.cpb * self.meta_bytes), np.uint8)
        for bk in range(self.banks):
            sizes = TILE_BYTES[order[bk]]
            start = np.concatenate([[0], np.cumsum(sizes)])
            for c in range(self.cpb):
                f = order[bk, c * per : (c + 1) * per]
                s = sizes[c * per : (c + 1) * per].reshape(self.nit, self.sbk)
                blk = np.zeros(self.meta_bytes // 4, np.uint32)
                blk[0] = base_off + int(start[c * per])
                blk[16 : 16 + self.nit] = s.sum(1)
                rel = (np.cumsum(s, 1) - s) >> 4
                fmt = (rel.astype(np.uint32) << 8) | DATA_FMT[f.reshape(self.nit, self.sbk)]
                o = self.fmt_off // 4
                blk[o : o + per] = fmt.ravel()
                out[bk, c * self.meta_bytes : (c + 1) * self.meta_bytes] = blk.view(np.uint8)
        return out

    def upload_stack(self, mats):
        """mats: list of (w [K, N] float32, assignment [kt, nt]). Returns (weights, metadata, count)."""
        packed = [pack_matrix(w, a, self.banks) for w, a in mats]
        sizes = [align(int(TILE_BYTES[bank_order(a, self.banks)].sum(1).max())) for _, a in mats]
        offsets = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int64)
        buf = np.zeros((self.banks, int(sum(sizes))), np.uint8)
        for off, parts in zip(offsets, packed):
            for bk, p in enumerate(parts):
                buf[bk, off : off + p.size] = p
        weights = dram_buffer(self.dev, buf)
        meta = np.concatenate([self.metadata(a, int(o)) for (_, a), o in zip(mats, offsets)], 1)
        return weights, dram_buffer(self.dev, meta), len(mats)


# (K, N, bfp8 fraction). Llama-3.3-70B shapes: q/o 8192x8192, kv 8192x1024, gate/up 8192x28672, down 28672x8192.
SHAPES = [
    (1024, 1024, 0.0),
    (1024, 1024, 1.0),
    (8192, 8192, 0.25),
    (8192, 1024, 0.5),
    (8192, 28672, 0.1),
    (28672, 8192, 0.1),
]


@pytest.mark.parametrize("fp32_dest_acc", [True, False])
@pytest.mark.parametrize("K, N, frac", SHAPES)
def test_mixed_bfp_matmul_vs_torch(device, K, N, frac, fp32_dest_acc):
    if not ttnn.device.is_blackhole(device):
        pytest.skip("mixed_bfp_matmul uses the Blackhole compressed custom-MM LLK")
    rng = np.random.default_rng(K + N)
    w = rng.standard_normal((K, N)).astype(np.float32) * 0.05
    a2d = assign_formats(K // 32, N // 32, frac, rng)
    wq = quantize_tiles(w, a2d)
    x = rng.standard_normal((1, K)).astype(np.float32)
    gold = x @ wq

    geo = Geometry(device, K, N)
    weights, meta, _ = geo.upload_stack([(w, a2d)])
    geo.set_input(torch.from_numpy(x))
    ttnn.experimental.mixed_bfp_matmul(
        geo.a, weights, meta, geo.cb1, geo.scratch, output=geo.o, fp32_dest_acc=fp32_dest_acc
    )
    y = geo.output()
    p, r = pcc(y, gold), rel_l2(y, gold)
    print(f"K={K} N={N} bfp8_frac={frac} fp32={fp32_dest_acc} pcc={p:.6f} rel_l2={r:.5f}")
    assert p > 0.999, f"PCC {p}"
    # TinyTens measured rel L2 0.0144 on a Qwen3.8 projection with FP32 accumulation; 16-bit accumulation
    # was far worse on long-K products (10.1% on 8B down_proj), so only check the bound for fp32.
    if fp32_dest_acc:
        assert r < 0.03, f"rel L2 {r}"


def test_mixed_bfp_matmul_stacked_matrices(device):
    """Three matrices of one shape in one DRAM buffer, selected with first/count."""
    if not ttnn.device.is_blackhole(device):
        pytest.skip("mixed_bfp_matmul uses the Blackhole compressed custom-MM LLK")
    K, N = 8192, 2048
    rng = np.random.default_rng(3)
    mats, golds = [], []
    x = rng.standard_normal((1, K)).astype(np.float32)
    for i in range(3):
        w = rng.standard_normal((K, N)).astype(np.float32) * 0.05
        a2d = assign_formats(K // 32, N // 32, 0.2 * i, rng)
        mats.append((w, a2d))
        golds.append(x @ quantize_tiles(w, a2d))
    geo = Geometry(device, K, N)
    weights, meta, _ = geo.upload_stack(mats)
    geo.set_input(torch.from_numpy(x))
    for i in range(3):
        ttnn.experimental.mixed_bfp_matmul(geo.a, weights, meta, geo.cb1, geo.scratch, output=geo.o, first=i, count=1)
        y = geo.output()
        assert pcc(y, golds[i]) > 0.999, f"matrix {i}: PCC {pcc(y, golds[i])}"
        assert rel_l2(y, golds[i]) < 0.03
