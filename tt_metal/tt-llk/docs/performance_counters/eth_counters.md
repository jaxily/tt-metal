# Ethernet link counters

Reference for the counters of an ethernet core and for `TT_METAL_PROFILE_ETH_COUNTERS`, the tt-metal runtime option that turns them into measured link traffic per slow-dispatch program and per device lifetime. The Tensix counters ([hardware_reference.md](hardware_reference.md)), the RISC-V monitor ([riscv_pmc.md](riscv_pmc.md)), the NoC interface counters ([noc_counters.md](noc_counters.md)) and the DRAM tile counters ([dram_counters.md](dram_counters.md)) cover other blocks. These belong to the ethernet core: the TX and RX queue controllers in front of the MAC, and values the base firmware keeps in the L1 of the core. The host reads them over PCIe or the NoC.

## 1. Support matrix

| Architecture | Queue registers | Firmware link counters in L1 | Captured |
|---|---|---|---|
| Blackhole | 3 TX and 3 RX queues; packets, words, transfers, resends, drops, payload bytes; one TX or RX word is 96 B | frames, bytes, bad FCS, dropped, corrected and uncorrected codewords, retrain, flap, TX resend and RX drop copies; ethernet firmware 1.5.0 or newer | yes |
| Wormhole | 2 TX and 2 RX queues; packets, words, transfers, resends, drops; one word is 16 B | retrain count, CRC errors, corrected and uncorrected codewords; ethernet firmware 6.14.0 or newer | yes |
| Quasar | register map not known | not validated | no, the tables are empty and the option logs a warning |

Not captured, on any architecture:

- The MAC statistics block: reads can clear counters the base firmware relies on, so the runtime does not touch it.
- Back-pressure and flow-control durations, which only that block has.
- Per-lane SerDes error counters.

Wormhole `RXQ_PKT_START_CNT` (`0x24`) is taken from the Blackhole table; the Wormhole ISA RX table does not list it and it has not been confirmed on a Wormhole board.

## 2. Where the definitions live

Headers in `tools/include/perf_counters/`, namespace `llk::perf::eth`, self-contained:

| Header | Holds |
|---|---|
| `eth_counters_types.h` | `EthCounter` (names, append only), `Arch`, `QueueEntry` = `{counter, offset in the queue register space}`, `L1Entry` = `{counter, queue, words, word order, L1 address}`, `Layout`, and the file names, CSV headers and flag bits of the capture |
| `eth_counters_blackhole.h`, `eth_counters_wormhole.h`, `eth_counters_quasar.h` | `layout` (TX and RX queue base, queue stride, queue counts, word bytes, link rate) and the tables `tx_queue_counters`, `rx_queue_counters`, `l1_counters` |
| `eth_counters_inventory.h` | `tables_for(arch)` (both queue tables, the L1 table and the layout), `tx_queue_address(arch, queue, offset)`, `rx_queue_address(...)`; the host picks the architecture at run time, so there is no `ARCH_*` switch |

### Queue registers

Every queue register is a free-running 32-bit counter; reading it has no side effect and the host reads them without involving the ERISC. Deltas use wrapping subtraction. Queue `q` of a kind is at `base + q * 0x1000`:

| | Blackhole | Wormhole |
|---|---|---|
| TX queues | `0xFFB90000`, 3 queues | `0xFFB90000`, 2 queues |
| RX queues | `0xFFB94000`, 3 queues | `0xFFB92000`, 2 queues |

| Counter | Offset | Meaning |
|---|---|---|
| `TXQ_TRANSFER_CNT` | 0x30 | transfers (commands) the ERISC issued to the queue |
| `TXQ_PKT_START_CNT` | 0x34 | packets started |
| `TXQ_PKT_END_CNT` | 0x3C | packets sent |
| `TXQ_WORD_CNT` | 0x40 | words sent to the MAC, headers and padding included |
| `TXQ_RESEND_CNT` | 0x68 | resend start events: a drop notification from the receiver or an ack timeout while packets were unacknowledged; defined in `tt_eth_ss_regs.h`, not in the ISA table |
| `RXQ_WORD_CNT` | 0x14 | words received, frame overhead included |
| `RXQ_PKT_START_CNT` | 0x24 | frames started |
| `RXQ_PKT_END_CNT` | 0x28 | frames ended |
| `RXQ_PKT_DROP_CNT` | 0x4C | packets dropped: a sequence number mismatch or a full receive buffer |
| `RXQ_BYTE_CNT` | 0x04 | Blackhole only: bytes the RX queue wrote to L1 |

The word size is the width of the MAC data path: 96 B on Blackhole, where a keepalive is one TX word and a packet of up to 64 B of payload is one word, and 16 B on Wormhole. A resend is the retransmission signal of the reliable packet mode: `TXQ_RESEND_CNT` on the sender and `RXQ_PKT_DROP_CNT` on the receiver of the same link move together. The queues count what a program sends and also keepalives and sequence number updates, so an idle link moves them too.

Time a register needs to go round once at the nominal link rate, taking one count per word (per byte for `RXQ_BYTE_CNT`, as the ISA describes it):

| Counter | Blackhole (50 GB/s) | Wormhole (12.5 GB/s) |
|---|---|---|
| words, packets, transfers | 8.2 s | 5.5 s |
| `RXQ_BYTE_CNT` | 86 ms | not present |

A window longer than the shortest of these can hold a whole extra period that the wrapped difference cannot see, so the capture sets `FLAG_WRAP_RISK` on it and its counts are lower bounds. The link rates are nominal, not measured.

### Values the base firmware keeps in L1

On Blackhole the base firmware refreshes a live status block, `boot_results_t::eth_live_status` at `0x7CE00`, about once a second, and the capture reads it as one block per core. Its 64-bit counters are cumulative and stored low word first. The queue counts in it are 64-bit copies of the queue registers. The firmware rewrites the block while the host reads it, so the host reads it until two reads agree. `FW_LINK_POLL_ALIVE_COUNT` moves each time the firmware polls; a delta of 0 over a window means the block of that core was not refreshed, and the runtime drops that core's `FW_` rows and sets `FLAG_STALE` instead of reporting zeros. Other cores keep their rows. `FW_` values are exact over windows of several seconds, not per program.

On Wormhole the base firmware keeps four values: `FW_RETRAIN_COUNT` (`0x1EDC`), `FW_CRC_ERR` (`0x1F7C`), `FW_CORR_CW` (`0x1F90`) and `FW_UNCORR_CW` (`0x1F98`), the 64-bit ones as high word, then low word. There is no poll counter, so staleness cannot be detected and their rows carry `FLAG_FW_UNCHECKED`.

The addresses are checked against the firmware headers in `test_perf_eth_counters.py` when run from a metal checkout.

The LLK perf harness is not a consumer of this family: the ethernet counters are read by the host, and the harness runs no ethernet traffic, so there is nothing for it to capture.

## 3. Capture

`TT_METAL_PROFILE_ETH_COUNTERS=1` makes the runtime read every queue register and the L1 values of every active ethernet core of a device through host reads and write the differences. `raw` does the same without the idle measurement. The option does not need the device profiler, nothing is compiled into firmware, and with the option unset no code of the feature runs. Active ethernet cores are the ones of `get_active_ethernet_cores`: cores whose link is connected to another chip. Ethernet firmware older than the first one with the L1 values keeps only the queue registers, with a warning; one firmware version is assumed for the whole cluster, as device discovery requires.

Two kinds of window:

- Per program (slow dispatch): right before the go signal and where the host observes the cores idle. Meaningful for programs that use ethernet: CCL and fabric kernels, ethernet kernels of the unit tests. A program nobody waited for is closed when its device closes and flagged `FLAG_NOT_FINISHED`.
- Per run: one snapshot when a device is opened and one when it is closed, plus one per program under slow dispatch. This works under fast dispatch, where per-program windows do not exist.

Limits:

- Under fast dispatch no host call runs per program, so a run has only the open and close snapshots and the run total is exact only if no register went round more than once in between, see the periods in section 2. A run longer than that on a busy link is flagged `FLAG_WRAP_RISK` and its totals are lower bounds. The 64-bit `FW_BYTES_TXD` and `FW_BYTES_RXD` do not wrap and give a byte count to compare with on Blackhole when the firmware block is live. Slow dispatch runs are not affected, every program adds a snapshot.
- Other traffic in the window lands in the number, including links that carry a second program of another process or traffic of other chips that cross this chip.
- Receive counters on the far chip of a link are read when that chip's own program ends, so a transfer is complete on both sides only in the run totals, or when both chips' programs end together.
- No settle loop is used, unlike the DRAM capture: the receiving side of a link is on another chip and keeps moving.
- Each snapshot reads one L1 block and, per queue, five TX and four or five RX registers for every active core: tens of milliseconds on a 16-link chip, more over a remote chip. The reads are plain NoC or PCIe reads that do not involve the ERISC; they have not been checked with the ethernet firmware owners against running fabric routers.
- `FW_` rows are exact over seconds, so per-program rows of short programs on Blackhole are usually flagged stale; they are kept for long windows, such as the run totals and CCL or fabric tests that run for seconds.

### Idle rate

Keepalives, sequence number updates and fabric heartbeats move the queue registers with no program running, about 1e5 counts per second per queue on a cabled Blackhole link. With option value `1` the runtime measures that rate once per device when the device opens (three snapshot pairs 50 ms apart, median per register) and writes `eth_idle.csv`; the decoder subtracts `rate * elapsed` from each queue register of each program and of each run, clamped at zero. `FW_` values are not corrected. Use `1`, not `raw`, for per-program numbers on a quiet link. A link that carries traffic of another agent is not idle: pass `raw` and subtract your own baseline.

### Firmware-side capture

A snapshot taken by the ERISC around its kernel is not built: the queue registers are reachable from the host and a firmware hook would change the ERISC image with the option off.

## 4. Output

All files are written to the profiler log directory (`TT_METAL_PROFILER_DIR` or `generated/profiler/.logs`), recreated by the first write of a process.

`eth_traffic.csv`, one row per program launch, ethernet core and counter with a nonzero delta (a `NONE` row when nothing moved):

| Column | Meaning |
|---|---|
| `device_id`, `program_id` | chip and the program runtime id, the id the device profiler logs as the op identifier |
| `launch_seq` | counter of launches in this process, shared by every device |
| `flags` | see below |
| `elapsed_ns` | host time from the start snapshot to the final snapshot |
| `eth_x`, `eth_y`, `channel` | translated coordinates and ethernet channel of the core |
| `counter`, `queue`, `delta` | `EthCounter` name, the queue (`-1` when the value has none), its wrapped difference |

`eth_run.csv`: `device_id, run_id, flags, elapsed_ns, eth_x, eth_y, channel, counter, queue, delta`, one set of rows per device open and close. `eth_idle.csv`: `device_id, eth_x, eth_y, channel, counter, queue, counts_per_second`.

Flag bits, defined in `eth_counters_types.h`:

| Bit | Name | Meaning |
|---|---|---|
| 0 | `FLAG_OVERLAPPED` | another program was in flight on the device |
| 1 | `FLAG_RESET` | a 64-bit counter went down in the window (a link reset), its row is dropped |
| 2 | `FLAG_STALE` | the firmware poll counter did not move, no `FW_` row of that core is written |
| 3 | `FLAG_NOT_FINISHED` | nobody waited for the program, closed when the device closed |
| 4 | `FLAG_WRAP_RISK` | a 32-bit register can have gone round more than once, counts are lower bounds |
| 5 | `FLAG_FW_UNCHECKED` | the arch has no poll counter, `FW_` rows may be stale |

## 5. Python decode

`tt_llk_perf.eth_counters` (stdlib only) reads the files:

```python
from tt_llk_perf import eth_counters
rows = eth_counters.read_traffic("generated/profiler/.logs/eth_traffic.csv")
idle = eth_counters.read_idle("generated/profiler/.logs/eth_idle.csv")
for p in eth_counters.per_program(rows, "blackhole", idle):
    print(p.program, p.tx_wire_bytes, p.rx_wire_bytes, p.resends, p.drops)
runs = eth_counters.read_run("generated/profiler/.logs/eth_run.csv")
for r in eth_counters.per_run(runs, "blackhole", idle):
    print(r.device, r.tx_wire_bytes, r.cores[(25, 25)].get("FW_UNCORR_CW"))
```

`per_program` and `per_run` return per launch or run: TX and RX wire bytes (queue words times the word size, summed over queues, headers and padding included, so link occupancy and not payload) per ethernet core and in total, GB/s over `elapsed_ns`, resend and drop totals, every counter per core and per queue, and the flags. `python -m tt_llk_perf.eth_counters <log dir> --arch blackhole` prints both tables. Join with the op table on `program_id`.

## 6. Checks on hardware

`tools/eth_counters_probe/README.md` lists the scripts. A single-card Blackhole p100a has no active links, so only the multi-chip systems can run these:

1. `eth_idle_drift.py` on a connected system: queue registers readable (never `0xFFFFFFFF`) and monotonic, the idle rate, and the refresh of the firmware block.
2. `eth_validate.py --arch blackhole|wormhole --binary <unit_tests_eth>` under slow dispatch: option off writes no `eth_*.csv`; option on shows at least four programs with sender bytes, receiver bytes of the same order, no drops, no reset flag, and per-device run totals at least the sum of that device's program rows.
3. A fabric or CCL run with known bytes under fast dispatch: the run totals summed over the ring match the expected transfer within the idle and start-up traffic, and carry no `FLAG_WRAP_RISK`.
