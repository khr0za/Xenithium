# 8x Intel Arc Pro B70 + Dual AMD EPYC 7R13 LLM Inference Engineering Playbook

**Platform:** `8x Intel Arc Pro B70` (`BMG-G31`) + Dual `AMD EPYC 7R13` + `ASRock Rack ROME2D32GM-2T` + `1.0 TiB` DDR4-2933
**Engine:** Blueshift (named Dec 23, 2026, merge `2b5e92bc` in `prod-8xb70-unified`). The build program is `build/blueshift-server`. The repository stays `khr0za/Xenithium`. `XEN_...` settings, `libxenithium_...` libraries and old paths keep their names, and `build/xenithium-*` are links (copy them with `cp -L`)
**Repository history:** `origin/v6-pass1` through `origin/v6-pass28-*` hold the DeepSeek work. The newest tested DeepSeek build of those is `6500f3eb` (Wave 8). Sections that name `529753fe` or `e459a226` describe the state before Wave 2c
**Snapshot date:** Dec 23, 2026, 8:03 AM EST (`2026-12-23T13:03:00Z`). Sections 5.7 to 5.10 have the results of the three smaller models, training, long context and the API service. The Wave 8 items in 7.1 stay open
**Audience:** Any human or agent building or optimizing an LLM inference engine on this hardware stack, including `Qwen4-35B-A3B` and `Ember 1.1` / `Muse-Glimmer-1.5`

**Measurement tags used across this document:**
- `seen`: measured on real hardware, logged in a real server or test run, or observed in an actual crash or hardware dump.
- `modeled`: computed from formulas, byte counts, hardware specs, host simulations, or uncompiled code.
- Section 5.7 uses the words `measured` (the same as `seen`) and `calculated` (the same as `modeled`).
- `dead end`: tested and reverted, permanently retired, rejected on hardware, or proven impossible by physics or hardware limits.

---

## 1. Executive Reference Card

Use this page as the hard floor before designing any kernel, parallelism layout, or benchmark harness on `asrock-gpu`.

### 1.1 Hardware Specs and Real Measured Ceilings

| Subsystem | Hardware Specification | Real Measured Ceiling or Limit | Tag |
|---|---|---|---|
| GPUs | `8x Intel Arc Pro B70` (`BMG-G31`, PCI ID `0x8086:0xe223`, `32` Xe2 cores / `256` EUs per card) | `2,048` thread slots/card at `128` GRF (`32` threads/Xe2 core under `-doubleGRF`) | `seen` |
| GPU engines | `1` compute engine (`ccs0`, `ccs1..3` fused off) + `1` copy queue group (`copy_qgrp=1`, `bcs0`) | Two SYCL compute queues time-slice on `ccs0` (`hide = -0.001` on shader ring) | `seen` |
| GPU VRAM | `32 GiB` GDDR6/card (`256 GiB` physical, `31.89 GiB` kernel BAR2) | `31.25–31.30 GiB` runtime usable/card = `250.0–250.4 GiB` total | `seen` |
| GPU VRAM BW | `608 GB/s` spec/card (`4,864 GB/s` 8-card) | Plain read `605.7 GB/s` best / `604.9 GB/s` median (`read floor 604 GB/s`). 8-GPU Triad `4,252.8 GB/s` at `2,800 MHz` (`1,075.6 W`) or `4,236.2 GB/s` at `1,800 MHz` (`797.4 W`, `-278 W`) | `seen` |
| GPU XMX peak | `BMG-G31` systolic array (`2,800 MHz` boost / `rp0`) | `183.5 TFLOPS` FP16/card (`1,468 TFLOPS` 8-card), `2,936 TOPS` INT8 8-card | `modeled` |
| Host CPUs | Dual `AMD EPYC 7R13` (Milan, `96` physical cores / `192` threads, `12` CCDs, `384 MiB` L3) | `AVX2 + FMA + F16C + VAES` only. Zero `AVX-512` instructions | `seen` |
| Host NUMA | BIOS requests `NPS4` (`CbsDfCmnDramNpsNPS4`) | Milan AGESA falls back to `2` NUMA nodes (`node0`, `node1`, distances `10`/`32`) because `6` CCDs do not divide into `4` quadrants | `seen` |
| Host DDR4 | `1.0 TiB` (`32 x 32 GiB` DDR4-2933 RDIMMs, `16` channels, `995 GiB` usable, `~375 GB/s` spec) | Pure AVX2 read `288.42 GB/s` at `200 W/CPU` (`287.70 GB/s` at `150 W/CPU`, `-0.25%`). NT-Triad `284.08 GB/s`. AVX2 FP64 FMA `4,268.9 GFLOP/s` | `seen` |
| PCIe links | `8` bifurcated `x8x8` root ports via `SXTAIGOOD` MCIO risers (`ACS` off, `iommu=pt`) | All `8` upstream switch ports (`8086:e2ff`) train at PCIe Gen4 `16.0 GT/s x8` | `seen` |
| PCIe P2P BW | `56/56` direct L0 P2P pairs active | Pairwise L0 P2P `14.06–14.30 GB/s` (`S0->S0`, `S1->S1`, `S0->S1`), `9.86–10.22 GB/s` (`S1->S0`). `4`-card RingRS `7.5 GB/s` (`7.7–7.8 GB/s` RingAR). `8`-card RingAR `7.2 GB/s` | `seen` |
| Shader P2P BW | Intra-socket ESIMD `kUc` BAR writes (`card ^ 1`, `card ^ 2`) | `6.10–7.02 GB/s/card` (`6.55 GB/s` fast vs `4.28 GB/s` slow bimodal state, `3.85` vs `5.80 us/tok`) | `seen` |
| CPU-to-CPU link (xGMI) | HSMP message `0x0C` sets the link width | Hop 3 of the `8`-card ring: `2.14 us/tok` before the x16 lock, `0.34 us/tok` after it. See 4.3 | `seen` |
| Host H2D / D2H | `8x B70` PCIe 4.0 x8 | Pinned single-GPU H2D `14.37–14.44 GB/s`, D2H `7.35–8.09 GB/s` (`node0`) vs `2.10–2.30 GB/s` (`node1`). Aggregate pageable H2D `115.15 GB/s`, D2H `55.90 GB/s` | `seen` |
| Wall power | Two `1300 W` ATX Titanium PSUs on one `15 A / 1,800 W` wall circuit | Persistent `8x 150 W` PL1 / `165 W` PL2 GPU + `2x 200 W` CPU caps. Live serving `1,191–1,480 W` GPU+CPU DC (`~1,400–1,650 W` AC `modeled`). Full synthetic stress `1,612.7 W` DC (`~1,945–2,050 W` AC `modeled`) | `seen` / `modeled` |
| Toolchain | Ubuntu `26.04.1 LTS`, kernel `7.0.0-48-generic`, `xe 1.1.0` | `icpx 2026.2.1-990`, `ocloc 26.44.40734.8`, `libze1 1.34.0`, GuC `70.58.0` | `seen` |

### 1.2 Top 10 Non-Negotiable Engineering Rules

1. **Never send direct cross-socket GPU P2P shader writes (`card ^ 4`).** Cross-socket uncached BAR writes trigger instant AMD Milan sync-flood reboots (`PCI SERR`, `seen`). Always stage cross-socket Hop 3 transfers through pinned host RAM using UR-managed `q.memcpy`.
2. **Never enable folded prefill `bcs` copy-engine RS+AG (`kEnablePrefillCeRsAg = false`).** Hardware stress on `45f26964` and `a027eea6` proved `bcs` RS+AG is `+18%` slower than the shader ring (`6.41–7.26` vs `3.83–5.89 us/tok`, `seen`). It also triggers `PCI SERR` reboots at unfused `fold 8` with `0` preceding AER errors (`dead end`).
3. **Cap every `-doubleGRF` (`libxenithium_kernels_xl.so`) barrier work-group at `<= 32` items.** Each B70 Xe2 core holds only `32` threads in `256`-GRF mode (`seen`). Any `48`-item or `64`-item barrier work-group silently hangs GPU pre-warm at `703 W` with `0` dmesg faults (`46a82179`, `dead end`).
4. **Keep every kernel outside `libxenithium_kernels_xl.so` at `<= 128` GRFs with `0` new IGC spills.** Never rely on `grf_size<256>` on ESIMD AOT because `ocloc` ignores it (`seen`). Always diff build spill logs and check `ldd` `.so` SHA-256 against `$BUILD/libxenithium_kernels_xl.so`.
5. **Never split cooperative-barrier kernels into concurrent full-device sets without occupancy proof.** Splitting `33–64`-row `mHC` into two concurrent `32`-WG sets (`bde14cc7`) hung `4/4` `--mtp` startups with zero timeout (`dead end`).
6. **Do not build two-queue compute-wire overlap on a shader ring.** Each B70 card exposes only `1` compute engine (`ccs0`, `seen`). Spinning wire kernels on `wire_q` starve `q` and hide `0%` of wire time (`hide = -0.001`, `seen`).
7. **Pick parallelism geometry to match the workload and dual-socket topology.** Use `PP2 x TP4` (`split=21`) for `B=16` decode. It cuts `80` cross-socket hops to `1` (Wave 2c, d2: `532.0` against `452.1 tok/s`, `seen`). Use `TP8` for `16K` cold prefill (`5,313 tok/s`, Wave 7, `seen`). Keep TP groups power-of-two (`2`, `4`, `8`).
8. **Enforce strict hardware quality gates before tuning speed.** `UD-IQ1_S` (`KLD 0.457`) degrades real coding accuracy (`dead end`). Ship `UD-IQ3_XXS` (`KLD 0.0625`, `100%` VRAM) for speed, `UD-Q4_K_XL` (`KLD 0.0090`) for `< 0.025` KLD quality, and `MXFP8` Engram (`0.0000` RMSE, `2x` NUMA DDR4, `seen`).
9. **Measure `B=16` throughput with `windowed_steady_tok_s`, never `overlap_decode_tps`.** Staggered starts inflate `overlap_decode_tps` by up to `+42%` (`525.25` vs honest `209.7` / `369.13` on `771d5208`, `seen`). Always run `sync_b16_probe_v2.py` with `512`-token distinct prompts and `1 Hz` CPU+GPU watt logging.
10. **Pin LLM workloads to dedicated CCDs and enforce power caps before every run.** Pin LLM jobs to CPUs `0-23,48-71,96-119,144-167` with `8x 150 W` GPU and `2x 200 W` CPU caps active. Wrap multi-card Level Zero commands in `timeout --foreground` (`seen`).

---

## 2. Hardware, BIOS, Power, Networking, and Multi-GPU Bring-Up Playbook

### 2.1 ASRock Rack `ROME2D32GM-2T` Platform and BMC Recovery (`culvert` 64 MiB Flash)

The host motherboard is an ASRock Rack `ROME2D32GM-2T` (Dual Socket SP3, `32` DDR4 RDIMM slots, `19` SlimSAS `8i` ports, `2x 10GbE` Intel X550-AT2, `ASPEED AST2500` BMC on `192.168.1.45`, BIOS `L3.62`, `seen`). The OS runs Ubuntu `26.04.1 LTS` on a `4 TB Fanxiang S880` NVMe in `M2_1` with GRUB cmdline `console=tty0 console=ttyS0,115200n8 iommu=pt transparent_hugepage=always` (`seen`).

**Dead BMC failure mode (`01.26.00`, `seen`):**
- Firmware `01.26.00` answered ICMP ping and TCP `22`, while IPMI (`623/udp`), HTTPS (`443/tcp`), and KVM (`5900/tcp`) stayed dead across AC cycles.
- SSH rejected all logins because PAM depended on the dead IPMI daemon.
- The board has no BMC recovery jumper and no BMC debug UART header.
- ASRock's `socflash.zip` ships only a DOS binary (`dead end` on Linux).

**Working `culvert` recovery procedure (`01.26.00 -> 01.41.00`, `seen`):**
Static audit showed `SCU2C` unlocked and `ILPC_RO = 0`, leaving AST2500 `p2a` flash access open (`Winbond W25Q512JV`, JEDEC `ef.40.20`, `64 MiB` = `67,108,864` bytes, silkscreen `BMC_ROM`).

1. Unplug discrete GPUs and MCIO adapters so onboard AST2500 VGA initializes cleanly for `p2a` BAR access.
2. Boot a plain GPT + FAT32 UEFI Ubuntu `26.04.1` live USB carrying `culvert` built from source.
3. Read a full `64 MiB` backup (`49 s`, SHA-256 `358e4fd591ab757c086ebd427ce0f24cd86d00d19dbf049a48b745837a33b6e0`, archived on `core4:/srv/data/bmcflash/backup/`):
   ```bash
   /cdrom/bmcflash/culvert.sh read --type=firmware via p2a > /tmp/rome2d32gm-bmc-backup-20261220.bin
   ```
4. Strip the `264`-byte AMI RSA trailer from `ROME2D32GM-2T_1.41.00.ima` by taking the exact first `67,108,864` bytes (`bmc-1.41.00-64MiB.bin`, SHA-256 `92155adfff6502db3ac8a91c3222475f188cad27e02ad0a6191bb3d4a0fe8173`).
5. Flash and auto-reset (`10m 58s`, `01:01:53–01:12:51 UTC`, `seen`):
   ```bash
   /cdrom/bmcflash/culvert.sh write --type=firmware via p2a < /tmp/bmc-1.41.00-64MiB.bin
   ```
6. Load `ipmi_si` (`options ipmi_si type=kcs ports=0xca2` in `/etc/modprobe.d/ipmi-kcs.conf`) and check IPMI `1.41` + Redfish `#ServiceRoot.v1_5_2` on `192.168.1.45`.

**Post-flash gotchas (`seen`):**
- BMC defaults reset the admin password. Change it from the vault right after flash.
- Avoid `ipmitool mc reset cold` because it risked a `bond0` `IPv4Disabled` drop on `192.168.1.45` (fix in-band via `PUT /api/settings/network/1` over USB BMC `169.254.0.17`).

### 2.2 `0 V` CR2032 CMOS Battery, BIOS Auto-Restore, and POST Codes

**CMOS failure and physical fix (`seen`):**
- IPMI `VOLT_BAT` read `0 V` (`< 2.70 V` critical). Every AC cut wiped BIOS to `CHIPSET000=Auto` and `SLIM1/2/6/7=x16`, hiding all four `_2` GPUs (`07`, `29`, `87`, `a7:00.0`).
- `BAT1` is a vertical (standing-on-edge) CR2032 holder beside `M2_1` near rear I/O. Seat the flat `+` side LEFT toward the blue jumpers and the spring contact RIGHT toward `CLRMOS1`.
- Replacing the battery on Dec 21, 3:42 AM EST restored `VOLT_BAT = 3.24 Volts (ok)` (`seen`).

**Boot-time BIOS check and Redfish `/Bios/SD` traps (`seen`):**
- AMI USB Host Interface (`046b:ffb0`, udev `99-ami-usb-bmc.rules` setting `bConfigurationValue=1`) creates RNDIS NIC `enxeaccc6c5a341` (`169.254.0.18/16`, BMC `169.254.0.17`).
- **Trap 1 (`dead end`):** Never call in-band `GET https://169.254.0.17/redfish/v1/Systems/Self/Bios/SD`. AMI treats host `GET /Bios/SD` as BIOS consuming `future.json` and wipes pending changes. Keep `/usr/local/sbin/asrock-bios-restore.sh` read-only (`AUTO_REBOOT = False`, `GET /Bios` only) and send `PATCH /Bios/SD` over external LAN `https://192.168.1.45/redfish/v1/Systems/Self/Bios/SD`.
- **Trap 2 (`seen`):** When `/Bios/SD` returns `HTTP 404`, BMC `SyncAgent` wipes any `PATCH` within `2 s`. Enter BIOS Setup once via H5Viewer and choose Save & Exit so `/Bios/SD` returns `HTTP 200` (`881–882` attributes), then send `PATCH /Bios/SD` with `If-Match` and check persistence at `T+6s`.

**All 17 required Redfish BIOS attributes (`asrock-bios-restore.sh`, `seen`):**

| Redfish Attribute | Required Value | Engineering Purpose |
|---|---|---|
| `ACHIPSETPCIEWIDTH10` | `ACHIPSETPCIEWIDTH10x8x8` | Bifurcate CPU1 `SLIM1_1/1_2` to `x8/x8` |
| `ACHIPSETPCIEWIDTH11` | `ACHIPSETPCIEWIDTH11x8x8` | Bifurcate CPU1 `SLIM2_1/2_2` to `x8/x8` |
| `ACHIPSETPCIEWIDTH18` | `ACHIPSETPCIEWIDTH18x8x8` | Bifurcate CPU2 `SLIM6_1/6_2` to `x8/x8` |
| `ACHIPSETPCIEWIDTH19` | `ACHIPSETPCIEWIDTH19x8x8` | Bifurcate CPU2 `SLIM7_1/7_2` to `x8/x8` |
| `CHIPSET000` | `CHIPSET000Onboard` | Keep AST2500 onboard VGA active |
| `CbsPresenceDetectSelectmode` | `CbsPresenceDetectSelectmodeOR` | Enable OR presence detect for MCIO risers |
| `CbsDbgGnbDbgACSEnable` | `CbsDbgGnbDbgACSEnableDisabled` | Turn off root-port ACS (`+45.0%` `G4->G3` P2P: `9.86 -> 14.30 GB/s`, `seen`) |
| `CbsCmnPPTCtl` / `CbsCmnPPTLimit` | `Manual` / `200` | Lock `200 W` PPT cap per EPYC socket |
| `CbsCmncTDPCtl` / `CbsCmncTDPLimit` | `Manual` / `200` | Lock `200 W` cTDP cap per EPYC socket |
| `CbsCmnGnbSMUHsmpSupport` | `Enabled` | Unlock Linux `amd_hsmp` `/dev/hsmp` live power cap |
| `CbsDfCmnDramNps` | `CbsDfCmnDramNpsNPS4` | Request `NPS4` (falls back to `2` NUMA nodes on `6`-CCD 7R13) |
| `CbsCmnGnbPowerSupplyIdleCtrl` | `TypicalCurrentIdle` | Stop low-current voltage droop MCE on ATX PSUs |
| `CbsCmnCpuGlobalCstateCtrl` | `Disabled` | Turn off CPU C-states (`cpuidle driver=none`) |
| `CbsCmnGnbSMUDfCstates` | `Disabled` | Turn off Data Fabric C-states |
| `CbsCmnApbdis` | `CbsCmnApbdis1` | Lock Data Fabric P-state (`APBDIS=1`) |

**Dr. Debug / POST code catalog (`seen`):**

| Code | Meaning | Root Cause Observed | Exact Fix |
|---|---|---|---|
| `b4` | AMI USB Hot Plug | Hung during USB enumeration with stuck BMC and MCIO GPU attached | Unplug discrete GPU/MCIO adapter, plug keyboard + monitor, move USB port |
| `Ab` | AMI Setup Input Wait | BIOS paused on `0 V` CMOS reset prompt | Send keypress via keyboard or H5Viewer. Replace CR2032 permanently |
| `AE` | Legacy Boot Event | Handed off to legacy bootloader (USB) instead of UEFI (`AA`) | Check UEFI GPT FAT32 boot order so normal OS handoff ends at `AA` |
| `0xB3` | AMD ABL/PEI Reset | Hung (`len=222`, `ts=121 s`) after `22`-min AC cut with `0 V` CMOS and `8` GPUs | Read via `GET /api/logs/postcode`, run `ipmitool chassis power reset` (`200 s` boot) |
| `AA` | ACPI OS Handoff | Normal UEFI Linux boot complete | None required |

### 2.3 Dual-PSU Power Sequence, Persistent Power Caps, MCE Fix, and CCD Pinning

**Dual-PSU ATX 24-pin jumper safety sequence (`seen`):**
The rig uses two `1300 W`-class ATX Titanium PSUs. PSU #1 drives the motherboard and `5` GPUs. PSU #2 (ASRock `TC-1300T`) drives `3` GPUs via the `ASRock Detection Tool` shorting `PS_ON#` pin `16` to ground. Neither PSU exposes PMBus watts to BMC (`PWR_PSU1/2 = ns`).

1. Keep PSU #2 rocker switch OFF (`O`) when attaching the 24-pin cable and `ASRock Detection Tool`.
2. Power each GPU and its PCIe riser from the same PSU. Never split one GPU and its riser across PSU #1 and PSU #2.
3. Never plug or unplug power or SlimSAS cables while either PSU is ON.
4. **Power-ON order:** Switch PSU #2 ON (`I`) first, wait `3–5 s`, then switch PSU #1 ON (`I`) and boot the motherboard.
5. **Power-OFF order:** Run clean `poweroff` in Ubuntu, wait until Redfish shows `PowerState: Off` on PSU #1, then switch PSU #2 OFF (`O`).

**Persistent power caps and clock behavior (`seen`):**
- **GPUs (`8x 150 W` PL1 / `165 W` PL2 / `2,800 MHz`):** `/usr/local/sbin/asrock-gpu-power-limit.sh` (`asrock-gpu-power-limit.service`) scans `/sys/bus/pci/devices/*` for `0x8086:0xe223`. It writes `150000000` uW to `power1_cap` (default `275 W`) and `165000000` uW to `power1_crit` (default `550 W`), then checks readback. `xpu-smi` `2.4.1` checks discovery and health (`8/8` normal).
- **Power cap A/B proof (`v6p16`, `seen`):** At `150 W`, `16K` cold prefill hit `2,647.3 tok/s` (`1,156–1,173 W`). Raising to `160 W` gave only `+0.6%` (`2,664 tok/s`, and later regressed prefill on `v6p20`, `dead end`) while crowding the `1,800 W` wall breaker. Locking `gt0` to `1,800 MHz` saved `34%` power (`738–764 W`, `0%` PL2) at `-14.5%` to `-18.9%` speed, while on `Qwen3.8-Flash-Next` (`B=16`) locking `gt0=2,100 MHz` beat raw `150 W / 2,800 MHz` PL1 throttling by `+31%` speed at `-137 W` (`753.2` vs `575.5 tok/s`, `seen`).
- **CPUs (`2x 200 W` cTDP/PPT + live `amd_hsmp`):** `intel-rapl` allows read-only telemetry on Milan, and `ryzenadj` does not exist on this host. BIOS locks `200 W` cTDP/PPT, and kernel module `amd_hsmp` (`/etc/modules-load.d/amd_hsmp.conf`) exposes `amd_hsmp_hwmon` `power1_cap` (`200000000` uW default, `280000000` uW max) for reboot-free switching to `150 W` (`-0.25%` DDR4 BW, `-40` to `-102 W` DC, `seen`).
- **Wall circuit budget (`15 A / 1,800 W`):** Live `v6-pass22` serving drew `1,190.85 W` avg to `1,480.06 W` peak GPU+CPU DC (`326.4 W` CPU max, `1,233.5 W` GPU max, `seen`, `~1,400–1,650 W` AC `modeled`). Full synthetic `96`-core + `8`-GPU + `256 GiB` RAM stress (`Stage D2`) hit `1,612.7 W` DC (`~1,945–2,050 W` AC at `90–92%` PSU efficiency `modeled`), which exceeds a single `15 A / 1,800 W` circuit if sustained. Stop a test run at `>= 85.0 °C` pkg/VRAM (`GPU4` `0000:83:00.0` runs zero-RPM idle up to `~59–61 °C`, then ramps to `1,213–2,000 RPM`, `seen`).

**Heat with long context (Dec 23, `seen`):** With `16` streams at `400K` tokens and `150 W`, the hottest sensor reads `82` to `86 °C`. We do not know Intel's limit for the memory. Such a run can cross the `85 °C` test rule.

**`96`-thread AVX2 + `8`-GPU MCE / voltage droop fix (`seen`):**
- Driving all `96` EPYC cores at `100%` AVX2 alongside `8` active GPUs (`-ngl 35 -t 96`, Dec 20 `16:38 UTC`) caused a hard reboot. Dual-socket **AMD Milan Bank 27 MCE (`faa000000002080b`)** fired on CPU `0` and CPU `48`.
- **Immediate software workaround:** Cap hybrid CPU offload threads at `-t <= 48` (`<= 24` physical cores/socket).
- **Permanent BIOS fix:** Apply `PPT=200 W` + `cTDP=200 W` + `TypicalCurrentIdle` + `GlobalCstateCtrl=Disabled` + `DfCstates=Disabled` + `APBDIS=1`. This passed `60 s` of full `96`-core + `8`-GPU + `256 GiB` RAM stress with `0` MCEs (`seen`).

**Zero-L3-overlap CCD pinning and 8-GPU NUMA table (`seen`):**
- **LLM workload CCDs (Node 0 CCDs `0–2` + Node 1 CCDs `6–8`):** Pin with `taskset -c 0-23,48-71,96-119,144-167`. This reserves `48` physical cores (`96` threads), `~620 GiB` RAM, and exclusive access to all `8` B70 GPUs.
- **Shared host VMs and `core5` tasks (Node 0 CCDs `3–5` + Node 1 CCDs `9–11`):** Restrict `system-coordinatortasks.slice` and `machine.slice` to `AllowedCPUs=24-47,72-95,120-143,168-191`, `MemoryMax=384G`, and zero `/dev/dri` access (`seen`).

| Logical GPU | PCI BDF | Root Port -> Upstream (`8086:e2ff`) | Socket / NUMA | Link | SlimSAS Port Group |
|---|---|---|---|---|---|
| `GPU0` | `0000:03:00.0` | `00:01.1` -> `01:00.0` | Socket 0 (`node0`) | `16 GT/s x8` | CPU1 `SLIM1/2` (`_1`) |
| `GPU1` | `0000:07:00.0` | `00:01.3` -> `05:00.0` | Socket 0 (`node0`) | `16 GT/s x8` | CPU1 `SLIM1/2` (`_2`, needs `x8x8`) |
| `GPU2` | `0000:25:00.0` | `20:03.1` -> `23:00.0` | Socket 0 (`node0`) | `16 GT/s x8` | CPU1 `SLIM1/2` (`_1`) |
| `GPU3` | `0000:29:00.0` | `20:03.3` -> `27:00.0` | Socket 0 (`node0`) | `16 GT/s x8` | CPU1 `SLIM1/2` (`_2`, needs `x8x8`) |
| `GPU4` | `0000:83:00.0` | `80:01.1` -> `81:00.0` | Socket 1 (`node1`) | `16 GT/s x8` | CPU2 `SLIM6_1` |
| `GPU5` | `0000:87:00.0` | `80:01.3` -> `85:00.0` | Socket 1 (`node1`) | `16 GT/s x8` | CPU2 `SLIM6_2` |
| `GPU6` | `0000:a3:00.0` | `a0:03.1` -> `a1:00.0` | Socket 1 (`node1`) | `16 GT/s x8` | CPU2 `SLIM7_1` |
| `GPU7` | `0000:a7:00.0` | `a0:03.3` -> `a5:00.0` | Socket 1 (`node1`) | `16 GT/s x8` | CPU2 `SLIM7_2` |

**PCIe inspection gotchas (`seen`):**
- Always match GPUs by PCI BDF or `ZE_AFFINITY_MASK` because DRM `cardN` minor numbers shift across boots.
- Always check link speed on the upstream switch port (`01:00.0`, `05:00.0`, ...), not the endpoint (`03:00.0`, which shows `2.5 GT/s x1` at idle).
- Raising `MaxReadReq` from `512 B` to `4096 B` gave `~0%` P2P/H2D/D2H gain (`dead end`).

### 2.4 PCIe Risers, SlimSAS Cabling, Networking, and `cloudflared` QUIC Trap

**SlimSAS 8i vs SlimSAS LP 8i fitment trap (`seen`):**
- **8 Standard Right-Angle SlimSAS 8i (`SFF-8654 8i`, white-topped front edge):** `SLIM1_1/1_2`, `SLIM2_1/2_2` (CPU1) and `SLIM6_1/6_2`, `SLIM7_1/7_2` (CPU2). These accept standard `10Gtek` `85`-ohm PCIe 4.0 `0.75–0.8 m` `SFF-8654 8i -> MCIO 8i` cables.
- **11 Vertical Low-Profile SlimSAS LP 8i (`SFF-8654 LP`, upright silver):** `SLIM3_1/3_2`, `SLIM4_1/4_2`, `SLIM5_1` (CPU1) and `SLIM8_1/8_2`, `SLIM9_1/9_2`, `SLIM10_1/10_2` (CPU2). These cages are narrower. Standard `10Gtek` plugs and standard adapters do NOT fit (`dead end`). Never force them. Use true `85`-ohm PCIe 4.0 `SlimSAS LP 8i -> MCIO 8i` cables with `REFCLK`/`PERST#` sideband (for example Micro SATA Cables `MCIO-2353-LP8I`, Vszerda `50 cm`, or C-Payne `SFF-8654LP`).

**`SXTAIGOOD` MCIO 8i risers (`seen`):**
- Connect external `6`-pin `12 V` power to every riser because SlimSAS carries no `12 V` rail.
- Always plug a single `x8` cable into the **front (primary, Lanes `0–7`) MCIO port**. Plugging into the back port (Lanes `8–15`) returned `0` GPUs across all `30` BIOS combinations (`dead end`).

**Wired MTU switch debugging and persistent USB Wi-Fi (`seen`):**
- On `enp34s0f0` (`Intel X550`, `192.168.1.48/24`), LAN `1472`-byte pings to `core4` passed (`0%` loss), while the switch uplink to `192.168.1.1` dropped packets `>= 160–170` bytes.
- Workaround unit `asrock-default-route-mtu.service` checks `/sys/class/net/enp34s0f0/carrier == 1` and sets `ip route replace default via 192.168.1.1 dev enp34s0f0 proto static metric 200 mtu lock 180` (keeping LAN MTU `1500` while unblocking WAN `apt`/HTTPS).
- From `core4`, bind SSH/rsync/curl explicitly to wired `enp1s0` (`ssh -B enp1s0`, `curl --interface enp1s0`) because `core4` prefers `wlp3s0` (`metric 50` vs `100`).
- USB Wi-Fi backup uses a `TP-Link AC600 Archer T2U Nano` (`2357:011e`, Realtek `RTL8811AU`, in-kernel `rtw88_8821au`, interface `wlx58d81235040e`, `192.168.1.51/24`, `5 GHz`, `433.3 MBit/s`, full `1500`-byte MTU). Persist in `/etc/netplan/60-wifi.yaml` (`chmod 600`, `route-metric: 700`, `optional: true`) and always run `netplan apply` under `umask 022` so `systemd-network` can read generated `/run/systemd/network/10-netplan-*.network` files.

**Infrastructure gotcha: `cloudflared` QUIC stalling over `CloudflareWARP` (`seen`):**
- Inside `core2`'s isolated `web-vm` (`10.124.0.2`), `/srv/deepseek-progress/server.py` answered localhost in `0.9–1.4 ms`, yet public `GET` probes on `https://deepsek-progress.khromem.com/api/live` (`605,922 B`) timed out `1/15` to `2/15` times.
- Every timeout stalled at **exactly `523,744` bytes** (`512 KiB` QUIC stream window minus headers) on `connIndex=3` because `khromem-site-tunnel.service` ran `cloudflared` over QUIC (UDP) inside `CloudflareWARP` (`mtu 1300`).
- **Fix (applied Dec 22, 2:26 AM EST, `seen`):**
  1. Add `--protocol http2` to `ExecStart`: `/usr/bin/cloudflared --no-autoupdate tunnel --protocol http2 run --token-file /run/khromem-site-tunnel/token`.
  2. Add pre-computed level-6 `gzip` in `SnapshotStore.reload()` for `/`, `/api/live`, `/api/history`, and `/health` (keep SSE `/api/stream` uncompressed, send `Vary: Accept-Encoding`).
- **Measured outcome (`seen`):** `/api/live` shrank `8.56x` (`611,139 B -> 71,361 B`, `41–117 ms`), and `120/120` public GET probes passed with `0` timeouts (`15/15` plain and compressed across both hostnames). Note: `web-vm` tunnels through WARP also hit `"already connected"` on the 4th HA slot because WARP funnels to one exit colo (`seen`).

---

## 3. Intel Xe2 (`BMG-G31`) + `icpx 2026.2` + IGC + Level Zero Hard Rules and Crash Catalog

### 3.1 `-doubleGRF` (`libxenithium_kernels_xl.so`) `<= 32` Threads/WG Hard Limit (`46a82179` -> `5b571069`)

Any ESIMD file built inside `libxenithium_kernels_xl.so` (`-device bmg -options -doubleGRF`, `src/kernels/CMakeLists.txt:23,76` — currently `moe_iq_rows.cpp`, `csa_pf_attn.cpp`, and `gdn_core16.cpp`) runs in `256`-GRF mode. In `256`-GRF mode, a B70 Xe2 core has only `32` hardware threads (`seen`).

- **Hard rule (`seen`):** Every barrier work-group in an XL kernel must use `<= 32` work-items (`inline constexpr int kMaxXlGroup = 32` added in `bfa74a6e`).
- **Broken commit (`dead end`):** `46a82179` (`origin/v6-pass19-moe256-q4-cold`) widened `kInt8HotBlkRows` from `128` to `256` and started work-groups of `48` items (gate/up) and `64` items (down) containing `esimd::barrier()` on every prompt pass `>= 65` tokens.
- **Exact failure signature (`seen`):** Silent GPU hardware hang during `prewarm_step_graphs()` with `0` runtime dmesg faults. With `XEN_STEP_GRAPHS=0`, `32`-row startup warm-ups passed `/health`, then the first `512`-token prompt hung for `6m 16s` (`376 s`) burning `703.10 W` GPU spin (`1,029.61 W` total). `XEN_STEP_WAIT_MS` did not fire because it bounds mailbox waits only. Stage 0 missed it because `xenithium-test-moe-iq-ds` exited `0` after printing `[SKIP]` without `XEN_DS_IQ_DATA`.
- **Fix (`seen`):** `5b571069` (`origin/v6-pass21-fix-prewarm-hang`, merged into `771d5208`) reverted `46a82179`. Pre-warm finished in `1.26 s` with `0` GPU faults.

### 3.2 `<= 128` GRF Zero-Spill Discipline, Spill Audits, and the `ldd` `.so` Match Trap

- **Hard rule (`seen`):** Keep every ESIMD kernel outside `libxenithium_kernels_xl.so` in `128`-GRF mode with `0/0 B` new IGC spills.
- **Dead-end attribute (`dead end`):** Never annotate ESIMD kernels with `grf_size<256>` under `-fsycl-targets=spir64_gen -device bmg` AOT. `sycl-post-link` splits the module, yet `ocloc` does not pass `-doubleGRF` to `-vc-codegen` ESIMD images, so those `48` `Oct*` kernels still compiled at `128` GRFs and spilled `1,408 B` (`seen`).
- **Major spill fixes proven on hardware (`seen`):**
  - `684aa459` (`v6-pass7-real-gold-zero-spill`): Streamed IQ3/Q3_K/MXFP4 blocks keeping only addresses in GRFs, cutting Real Gold spills `134 -> 0` (eliminating `64,768 B` MXFP4 and `33,088 B` Q3_K spills) and server total `432 -> 326`.
  - `9cfbf29c` (`v6-pass8-p8b-polish`): Split `4`-row MXFP4 gate tiles into two `8`-col passes to remove a `3,712 B` spill.
  - `ede20a9a` (`v6-pass9-wire-zero-spill`): Streamed `PairReduceI8K<1024>` in `G=32` strips (`~172 -> ~46` GRFs, `2,816 B -> 0 B`).
  - `fc34d103` (`v6-pass10-fix-wire-combine-spills`): Halved `combine_terms` `kBatch = COLS <= 64 ? 8 : 4` (cutting `pv[]` from `64` to `32` GRFs), clearing `56` spills (`48` `wire_hop3` + `8` `MoeCombineK`, server `353 -> 298`).
  - `d29016db` (`v6-pass12-fix-csa-rb2-spill`): Turned off `kv_hold` register retention on `RB=2`, removing the final `1,024 B` `DsPfCsaAttnOnlineK<2>` spill (`8/8` audit groups `0/0`, server `297`).
- **Spill diff check (`seen`):** Log full `cmake --build` output to `build_<sha>.log` and compare unique `Spill memory used` lines against baseline. Checked baselines: `1,300` total lines (`297` server kernels) on `529753fe`. `706` lines on `xenithium-test-moe-iq-ds` across `deb9fad7`, `1ec32de7`, and `3148b7b9`. `85` kernels (`0` wire or mHC spills) on `xenithium-test-wire`. Limits since Wave 4: `382` server kernels, `85` for the XL library and the wire test, `353` for `xenithium-test-moe-iq-ds`. `e5221ba6` gave `386` server kernels (`+4`), so Wave 6a rejected it (`seen`).
- **The `ldd` `.so` match trap (`seen`):** `xenithium-server` links `$BUILD/libxenithium_kernels_xl.so` dynamically via rpath. Copying a sealed binary (for example `xenithium-server.v6p22-clean`) and then compiling another branch in `$BUILD` silently swaps the XL `.so` under the sealed binary! Always run this exact guard before benchmarking:
  ```bash
  LDD_SO_LINE="$(ldd "$SERVER" | grep "libxenithium_kernels_xl.so" || true)"
  SO_PATH="$(echo "$LDD_SO_LINE" | awk '{print $3}')"
  [ -n "$SO_PATH" ] && [ -f "$SO_PATH" ] || exit 4
  SO_SHA="$(sha256sum "$SO_PATH" | awk '{print $1}')"
  BUILD_SO_SHA="$(sha256sum "$BUILD/libxenithium_kernels_xl.so" | awk '{print $1}')"
  [ "$SO_SHA" = "$BUILD_SO_SHA" ] || { echo "[FATAL] ldd .so != built .so" >&2; exit 4; }
  ```

### 3.3 `mHC` `33–64`-Row 2-Set Cooperative-Barrier `--mtp` Startup Hang (`bde14cc7` -> `3437cd25`)

- **Broken commit (`dead end`):** `bde14cc7` (`origin/v6-pass21-engram-mhc-turbo`, `mhc_esimd.hpp:529,715`) split `33–64`-row `mHC` into two concurrent `32`-WG cooperative sets (`64` WGs total). Each set called `coop_arrive_wait` with zero timeout (`max_cycles = 0`, `seen`).
- **Mechanism and symptoms (`seen`):** When partial WGs from both sets fill a core resource, neither set reaches `32` resident WGs and both deadlock. This hung `4/4` `--mtp --slots 16` startups (`PP2 d2/d3`, `TP8 d2/d3`) during `64`-row warm-up request `1` before `/health` (`240 s` timeout). Non-`--mtp` `32`-row startups and idle single-card `xenithium-test-mhc` passed and hid the bug.
- **Fix and value verdict (`seen`):** `3437cd25` (merged into `529753fe`) reverted ONLY `bde14cc7`, keeping `kWideRsMaxTokens=64` and `Plan::dec_ce()` intact (making child commit `d0215c09` unnecessary). All `4/4` `--mtp` servers started cleanly (`2.60–2.72 s` pre-warm). Value audit `d0464a41` showed splitting saved at most `0.06 ms` at TP8 `48` rows and `0 ms` on PP2 (`seen`), permanently retiring `v6-pass21-engram-mhc-turbo` (`dead end`).

### 3.4 `icpx 2026.2`, ESIMD, and Level Zero Hard Rules Catalog

| # | Compiler or Runtime Rule | Exact Failure and Required Fix | Tag |
|---|---|---|---|
| 1 | Ban `(lo >> 16) \| (hi << 16)` packing | LLVM lowers shift-16 packing to `llvm.fshl`, crashing `ocloc VLD` with `-11`. Use `.bit_cast_view<uint16_t>().select<N, 1>(1).bit_cast_view<uint32_t>()` (`a53ba765`, `4daec2ef`). | `seen` |
| 2 | Ban `static constexpr` in local structs | Fails ESIMD and `icpx` C++20 compilation (`69855ca9`, `2422dce7`). Move constants to namespace scope or use `enum`. | `seen` |
| 3 | Keep `.select<>()` and `.bit_cast_view<>()` receivers non-`const` | `es::simd::select()` requires non-`const` `&` or `&&` (`dspark_gpu_markov.hpp:1055`). Drop `const` on the vector. | `seen` |
| 4 | Annotate lambdas inside ESIMD kernels | Unannotated lambdas fail with missing `sycl_explicit_simd` attribute (`dspark_gpu.cpp:182`). Add `SYCL_ESIMD_FUNCTION` or inline. | `seen` |
| 5 | Write explicit lambda returns and scalar casts | Write explicit `-> float` on lambdas and `static_cast<float>(...)` on `block_load<float, 1>(...)[0]` and `simd[i]` elements. | `seen` |
| 6 | Pass `simd`, not `simd_view`, to `xmx::dpas` | Append `.read()` to `bit_cast_view<bf16>()` before `xmx::dpas`. | `seen` |
| 7 | Ban `#pragma unroll 1` over `simd[4]` arrays | Triggers BMG IGC floating-point exception (`csa.cpp`, `001ff8b`). Use `#pragma unroll`. | `seen` |
| 8 | Fix IGC `undefined value` loop warnings | `for (int d = 3; d >= 0; --d)` triggered `16` IGC decomposition warnings (`OctReduceScatterK`). Use `for (int d = 3;; --d)` with explicit break (`b71c4444`). | `seen` |
| 9 | Use `size_t` byte offsets and zero 64-bit GPU atomics | Widen all weight/KV byte offsets to `size_t`. Never pass uninitialized `simd` arrays by reference, never emit 64-bit GPU atomics, and check `0` `-Wreturn-stack-address` warnings. | `seen` |
| 10 | Guard against `-fp-model=fast` and FMA drift | Default `-fp-model=fast` broke `16` bit-exact checks. Pin explicit FP32 rounding (`fma(ls, d + d, d)` in `40d9c763`, `3865ae4e`, and canonicalized `(m_hi, s_hi)` in `e67c157a`). Note `oneAPI 2026.2` removed `sub_group::load`. | `seen` |
| 11 | Pass `timeout --foreground` for multi-card Level Zero | Plain GNU `timeout` hangs multi-card `xe` processes (`seen`). Always use `timeout --foreground`. | `seen` |
| 12 | Set `XEN_STEP_WAIT_MS=5000` on TP8 (`8b58baad`/`d14deb37`) | Unset `500 ms` assumed `1.2 GHz` (`600M` ticks = only `214.3 ms` at `2.8 GHz`), causing false `wire error bits 1` during `1.3–1.57 s` first-use Layer 0 load. `5000 ms` gives `2,142.9 ms` at `2.8 GHz`. | `seen` |
| 13 | Distinguish teardown noise from runtime GPU faults | `kill -KILL` of active queues triggers `xe_vm_close` `bcs`/`ccs` `FaultLevel: 4` `-ENOENT` (`-EINVAL` on older Turin) in dmesg. That is teardown noise, not a runtime fault. | `seen` |
| 14 | Guard `xe` `dma-buf` host-RAM sink and NEO pool reuse | Multi-card IPC `dma-buf` exports can silently drain host GTT (`64.9 -> 0.2 GiB` in vLLM `#53822`). Use `EnableDeferBacking=0` or `ZE_AFFINITY_MASK`. NEO `UsmMemAllocPool` recycles `<= 1 MiB` IDs, so cache only `>= 16 MiB` `DenseStore` blocks (`ba5778e8`). | `seen` |
| 15 | Compute mailbox slot numbers on the host | Do not divide by a run-time value in a wire kernel. On `3cdce511`, `8`-card `pair_reduce_mhc_post_pre` at `rows=9` lost the device, with page faults on all `8` cards (12:23 PM EST). The upper half of the fault address was wrong by `0x300`. `cb14847a` (slots from the host) and `24198a9c` (no division for the first token) removed the fault. The Wave 7 wire test passed `540/0`, with rows `9`, `52` and `64`. An IGC 64-bit error is the suspected cause, not a proven one. | `seen` |

### 3.5 Single Compute Engine (`ccs0`), `StepGraph` Pre-Warm, and `engram` `"slow gather"`

- **Why two-queue compute-wire overlap failed (`40364063` -> `26490560` -> `4ffd561c`, `dead end`):** Each B70 card has only `1` compute engine (`ccs0`, `rt/card.hpp:12-14`, `seen`). On the shader ring, `wire_q` sends via EU stores and spins on mailbox flags on `ccs0`, starving `q`. `26490560` fixed a `[PFLAYER]` accounting bug that had falsely booked one wire half to MoE (`hide = 0.25–0.55`, `dead end`). Real `16K` data on `771d5208` fit `gpu = 40.6 ms + 1.00 * wire_busy` (`hide = -0.001` on `e25546f9`, `seen` — `0%` hidden). `2825fa66` (merged, `kWireLeavesComputeEngine = false`) runs the TP8 prompt group on one queue per card. One queue is `3.2%` faster than two (Wave 3c, `seen`).
- **`StepGraph` multi-bound capture and PP2 batched pre-warm (`1d1da7ef`, `seen`):** Disabling `StepGraph` (`XEN_STEP_GRAPHS=0`) slows `B=1` decode `15x` (`103.76 -> 6.91 tok/s`, `seen`). Before `1d1da7ef`, `serve.cpp:540` excluded `PP2` from batched pre-warm (`0 batched in 0 ms`), causing `39` (`d2`) and `22` (`d3`) mid-benchmark TP4 graph captures at CSA bound `4096`. `1d1da7ef` (`prewarm_pp2_graphs`, `kPp2BudgetMs=3000.0`) pre-warms `8..1` streams/half on both lanes at bound `4096` (`16 batched in 1,653 ms` on `529753fe`, `seen`), cutting post-serving captures from `39 -> 6–7` (`d2`) and `22 -> 4` (`d3`, `seen`/`modeled`).
- **`engram` `"slow gather"` warm-up trap (`seen`):** `EngramTable::start()` records `t0_ns_` (`engram_table.cpp:1157`) before Layer 0 submission, and `finish()` measures `now_ns() - t0_ns_` (`engram_table.cpp:1200`) after Layer 0 submission ends. Logged `slow gather` lines (`93.4 ms`, `313.8 ms`, `1,399.1 ms`, `1,569.5 ms`, all `0 from the drive`) include first-use SYCL/L0 kernel load and `StepGraph` recording time, not DDR4 stall. Steady-state RAM gathers stay below the `20 ms` log threshold (`seen`).

---

## 4. Multi-GPU Dual-Socket Communication Laws (`PCI SERR` Forensics and Safe Wire Design)

### 4.1 Rule 1: Never Send Direct Cross-Socket GPU P2P Shader Writes (`PCI SERR` Sync-Flood)

Direct cross-socket uncached ESIMD BAR writes (`card ^ 4`) and raw imported cross-socket `bcs` command lists (`hop3::copy_queue`) hard reboot the host (`dead end`). Both trigger instant AMD Milan NBIO `0000:20` Data Fabric Sync Floods (`reset reason [0x08000800]`, `PCI SERR`, `seen`). Always stage cross-socket Hop 3 transfers through pinned host RAM via UR-managed `q.memcpy` on `fab.compute(c)` (`1252c3f1`, `12.89 GB/s` `S0->S1` / `8.90 GB/s` `S1->S0`, `0` faults across `100+` runs, `seen`).

**Complete `PCI SERR` hardware crash forensics log on `asrock-gpu` (`seen`):**

| Timestamp (EST / UTC) | Branch / Commit | Triggering Path | BMC SEL & Root Ports |
|---|---|---|---|
| Dec 20, 12:01 PM EST (`17:01 UTC`) | Early `glm53`/`ds41` P2P | Direct cross-socket VRAM mailbox (`card ^ 4`) | SEL `004f/0050`, `a52200/a52201`, bus `0x22` `PCI SERR` |
| Dec 21 (`v6p18` Job `#7849`) | `v6-pass18` CE wire | Concurrent raw `bcs` cross-socket + compute | Root ports `20:03.1`, `20:03.3`, `80:01.1`, `0` Xe faults |
| Dec 21, 11:11:19 PM EST (`04:11:19 UTC`) | `47c93a4e` (`5b5d0464`) | First folded prefill prompt with `kEnablePrefillCeRsAg` enabled (`fold 8`) | `10x PCI SERR` SEL `#7c..#87`, all `4` S0 bridges + S1 `a58009`/`a5800b` |
| Dec 22, 1:25:54 AM EST (`06:25:54 UTC`) | `45f26964` (`folded-ce-fix`) | `--folded-ce-stress`: `copy-engine ring, fold 32, fused pair_reduce_mhc_post_pre` | `6x PCI SERR` SEL `b0..b5` (`STRESS_RC=255`) |
| Dec 22, 2:13:59 AM EST (`07:13:59 UTC`) | `a027eea6` (`prefill-ce-rocket`) | `--folded-ce-stress`: `LOOP_8 iter=14/15`, **unfused** `copy-engine ring, fold 8` | `2x PCI SERR` SEL `b6..b7`, **`0` prior PCIe AER errors across all `16` devices** |

### 4.2 Rule 2: Permanently Retire Same-Socket Folded `bcs` Copy-Engine RS+AG (`kEnablePrefillCeRsAg`)

Commit `0a1a2fde` (`v6-pass17-ce-wire-prefill`) added same-socket `bcs` copy-engine RS+AG to chase `14.3 GB/s` pair bandwidth (`modeled`). Commit `c4af4a90` gated it off (`kEnablePrefillCeRsAg = false`), `5b5d0464` re-enabled it (causing the `47c93a4e` reboot), and `e25546f9` restored the gate (`0` reboots across all `e25546f9` and `529753fe` runs, `seen`). Even after adding an explicit `last_rs_copy` barrier before Hop 3 `q.memcpy` (`1c355007` / `a027eea6`), `stress_a027eea6.txt` proved `bcs` RS+AG is a permanent `dead end`:

| Mode (`fold 8`, `84` calls, sum + mHC, `stress_a027eea6.txt`) | Min (`us/tok`) | Median (`us/tok`) | Max (`us/tok`) | Hardware Verdict (`seen`) |
|---|---:|---:|---:|---|
| Shader ring: `pair_reduce then mhc_post_pre` | `4.91` | **`5.65`** | `5.80` | Stable (`15/15` pass) |
| Shader ring: `pair_reduce_mhc_post_pre` | `5.81` | **`5.82`** | `5.88` | Stable (`15/15` pass) |
| Shader ring: `pair_reduce_mhc_post_pre + 7-row sums` | **`3.83`** | **`5.83`** | `5.89` | Stable (`15/15` pass, hit `3.83` at iter `13`) |
| Shader ring (`8-2q` two queues, `3` modes) | **`4.47`** | **`4.70`** | `4.89` | Stable, `18–23%` faster than `1q` shader |
| Copy-engine ring: `pair_reduce then mhc_post_pre` | `6.41` | **`6.85`** | `6.90` | **`+21%` slower + `PCI SERR` reboot at iter `14/15`** (`dead end`) |
| Copy-engine ring: `pair_reduce_mhc_post_pre` | `6.76` | **`6.85`** | `6.91` | **`+18%` slower** (`dead end`) |
| Copy-engine ring: `+ 7-row sums` | `6.73` | **`6.84`** | `6.91` | **`+17%` slower** (`dead end`) |
| Copy-engine ring (`8-2q` two queues, `3` modes) | `6.42` | **`6.95`** | `7.26` | **`+48%` slower than `8-2q` shader** (`dead end`) |

**Related `bcs` rule (`28fc7a8b`, `seen`):** Never submit unmapped peer reads on a raw immediate `bcs` copy list (`e806f8d1` triggered `bcs` CAT `[18]` faults). Route `csa_index_gather` through `q.memcpy` and call `zeContextMakeMemoryResident` on same-socket peer selection buffers once at `setup_group` init while queues are idle.

### 4.3 Rule 3: Safe Shader Ring, the `2-Speed` (`3.85` vs `5.80 us/tok`) Discovery, and `csa_index_gather` Barrier

- **Safe wire architecture (`seen`):** Run intra-socket Hops 1–2 (`card ^ 1`, `card ^ 2`) via ESIMD shader ring (`~2–5 us/hop` decode, `~15–20 us` full TP4 barrier). Stage cross-socket Hop 3 (`card ^ 4`) via pinned host RAM `q.memcpy` (`~62–80 us/hop`). `16K` prefill sends `25,600 B/tok` = `19.1 GB/card` (`15,360 B` FP32 RS + `7,680 B` BF16 AG + `2,560 B` Hop 3, `modeled`). On `529753fe`, wire took `4,308 ms` (`5.77 us/tok`, `73.8%` of `16K` wall time, `seen`).
- **PCIe 4.0 x8 floor vs `4`-card active contention (`seen` / `modeled`):** Single-pair `14.3 GB/s` gives a `1,337 ms` (`1.79 us/tok`) link floor. Under `4`-card active load, bandwidth drops to `7.4–7.9 GB/s` (`~3.1 us/tok` = `2,290 ms` floor for Hop 1 + AG).
- **The `2-Speed` (`3.85` vs `5.80 us/tok`) discovery (`seen`):** Across all `4` saved `16K` profiles and `stress_a027eea6.txt`, identical shader-ring kernels flip between two speeds. The fast state runs at `~3.85 us/tok` for `~100 ms` across layers `0–3` and resets near layers `20–22` (plus `3.83 us/tok` on stress iter `13`). The slow state flips to `~5.80 us/tok` between layers `3` and `4`, adding `+1.95 us/tok` = **`+1,433 ms`** across `16K` prefill (`seen`/`modeled`). GPU clocks and host submit lead are not the cause (`seen`). **The cause is the CPU-to-CPU link width, see the next item.** `517b0981` (merged) adds `[KPROF] [WIREHOP]` and `--shader-hop-profile`. They split the time into `hop1_rs`, `hop1_take`, `hop3_cross`, `add_ag_send`, `ag_take_mhc`, and `gap` across `mean`, `cards0-3`, `cards4-7`, and `least`.
- **Fix for the `2-Speed`: lock the xGMI link at x16 (`seen`):** Hop 3 ran at about `0.3`, `0.55` or `2.15 us/tok`. All `8` cards changed speed together (`7213a0d7`). The steps agree with x16, x8 and x2 link widths.
  - Send HSMP message `0x0C` with value `0x0202` to sockets `0` and `1` through `/dev/hsmp`. Value `0x0002` restores the automatic width.
  - Result: `hop3_cross` `2.14 -> 0.34 us/tok`. Check the lock again after each reboot.
  - `XEN_WIRE_XGMI_KEEPALIVE=1` (`ff876e27`, off by default) is the fallback for a host without this control.
- **Hop 1 message form (`1b0ae503`, `seen`):** The `4` cards of a socket share less bandwidth than one pair gets. Packed `512 B` messages from `80` items are the best measured form.

  | `4` cards send at the same time | GB/s per card | Time |
  |---|---:|---:|
  | Old form | `8.1` | — |
  | Packed `512 B`, `80` items | `9.6–9.9` | `56 ms` |
  | L1 streaming, `2,560` items | `11.3 / 11.0 / 6.4 / 6.4` | `83 ms` |

  With L1 streaming, cards `0` and `1` finish at `47 ms`. Cards `2` and `3` need `52 ms` for their first quarter and `83 ms` in total. One pair alone gets `14.2 GB/s`, and cards `0` and `1` without the other two get `12.8` each. The suspected cause is a shared PCIe root that serves two cards first. Do not use L1 streaming for the ring.
- **Ring time now (`seen`):** The median fell from `3.760` (Wave 6b) to `3.280 us/tok` (Wave 7), and the mean from `3.776` to `3.418`. The changes were `1b0ae503`, `cb14847a` and `24198a9c`.
- **TP4 decode sums use the copy path (`59c1d1ad`, in `6500f3eb`, `seen`):** From `12` rows, the MoE sum leaves the mailbox kernel. No new GPU kernel was necessary. The values are bench medians.

  | Rows | Mailbox kernel | Copy path | Commit |
  |---:|---:|---:|---|
  | `4` | `111.4 us` | `32.0 us` | `c3b86889` (`1–11` rows): bench of the path only. The commit is not compiled and not merged |
  | `16` | `188.3 us` | `83.3 us` | `59c1d1ad` |
  | `24` | `248.8 us` | `118.3 us` | `59c1d1ad` |
  | `32` | `303.2 us` | `153.5 us` | `59c1d1ad` |

  At `32` rows this is `2.69 ms` for the `18` sums of a stage (`modeled` from the bench).
- **`csa_index_gather` two-queue barrier hazard (`model_group.cpp:3839-3844` on `529753fe` / `:3851-3856` on `e459a226`, `seen`):** On these two builds `wire_q[c]` is active for resident TP8 prompts `> 4,096` rows. `drain_index()` waits only on compute queue `q`, and `before_batch` calls `join_tail(l - 1)` only at row `4,096`. Thus half-0 `csa_index_gather_stage(q)` / `csa_index_gather(q)` P2P copies on `q` overlap the previous layer's `wire_tail` on `wire_q` (commit `a027eea6` warns that `--folded-ce-stress 8-2q` waits on `side[c]` first and does not cover this overlap). `2825fa66` removes the overlap in the default mode, and `6500f3eb` also has this guard (`model_group.cpp:3976`):
  ```cpp
  if (pipeline) q.ext_oneapi_submit_barrier({bstate->wire_q[c]->ext_oneapi_submit_barrier()});
  ```

### 4.4 Rule 4: Lossless `BF16` `1,024`-Dim Attention Gather Before `w.ob` (`b3960e13` + `8c35af26`)

**Status: live since `fec594ec` (`seen`).** All `40` layers use it, for `605.3 MiB` per card. Before it, each card ran local `w.ob` (`1,024 -> 5,120`) and all-reduced `5,120` FP32 values (`25,600 B/tok`). Now the cards scatter `1,024` `BF16` attention outputs to socket row owners **before** `w.ob` (`b3960e13` + `8c35af26` + `b4860995`).

| Wave 4, `8da1ece7`, `16K` cold | Gather off | Gather on |
|---|---:|---:|
| Prefill, two runs (`tok/s`) | `3,834.8 / 3,831.1` | `4,678.7 / 4,689.5` |

The attention sum fell from `3.10` to `1.41 us/tok` (`seen`). Do not use two queues with the gather off: `fec594ec` hung `2` of `2` times, and the cause is not known. The estimates from before the test stay below for reference:

- **Wire savings (`modeled`):** Hop 1 drops `10x` (`15,360 -> 1,536 B/tok`), cutting attention wire **`-54%`** (`25,600 -> 11,776 B/tok`). Total `16K` wire drops **`19.1 -> 14.0 GB/card`**, cutting PCIe x8 floor from `1,337 ms` to `976 ms` (all `40` layers) or `1,023 ms` (layers `0–19`).
- **Why bit-exact (`seen` in code, `modeled` on GPU):** `w.ob` stores `int8` weights (`5.02 MiB/slice`). `b3960e13` (`CsaSet::copy_mate_ob`) copies `3` mates' slices via pinned host staging at load (`15.06 MiB/layer` = **`301.2 MiB/card`** for layers `0–19`, covering `87%` of `16K` row-layers, plus `4.5 MiB` scratch). W8A8 `pf_dense` computes per-`(row, 128-col)` scales and exact `int32` sums independently per row, so `4` quarter-row calls stay bit-exact. `8c35af26` (`socket_row_scatter` + `pair_reduce_row_owner`) adds `(own + own^1) + (own^2 + own^3)` in exact `take_stripe` FP32 order, rounds to BF16, and runs Hop 3 (`q.memcpy` BF16) + AG.
- **VRAM (`modeled` before the test):** The first estimate said that `16` slots with the drafter did not fit. Read the free VRAM in the server log before you add a buffer.
- **First estimate against the result:** The estimate was `~3,470 tok/s` for all `40` layers and `~4,470` with the fast ring (`modeled`). Wave 4 gave `4,689.5` (`seen`).

### 4.5 Rule 5: Parallelism Geometry on Dual-Socket 8-GPU Hardware

- **`PP2 x TP4` (`split=22`) beats `TP8` on `B=16` decode (`seen`):** `split=22` places layers `0–21` + Engram on Socket 0 (`28.69 GiB/card`). It puts layers `22–39` + LM head + DSpark on Socket 1 (`28.27 GiB/card`) with `0` cold experts (`e5244cfa`). It cuts `80` cross-socket allreduces/step down to `1` activation handoff, doubles MoE column width (`576` vs `288` cols), and overlaps Socket 1 DSpark with Socket 0 compute. Live `529753fe` (`seen`, `512` tokens): `PP2 x TP4 d2` hit **`506.78 tok/s`** steady. `TP8 d2` hit **`430.51 tok/s`** (**`+17.7%`** for `PP2`).
- **The live split is `21` for IQ3 and Q4 (`seen`):** `b48bdc27` resets the wire parity at the end of each step. Thus odd splits keep their step graphs. IQ3 then uses `27.30 / 29.67 GiB` per card with no overflow. `e4e1c235` also counts the DSpark time when no split fits (Q4). The planner selects the split. No setting for it exists.
- **`TP8` beats `PP2 x TP4` (`512`-row chunks) on `16K` cold prefill (`seen`, before Wave 2c):** `TP8` reached **`2,762.5 tok/s`** (`5.88 s`, `529753fe`) vs `PP2 x TP4` **`1,888.7 tok/s`** (`8.60 s`, `e25546f9`, `dead end` for cold prefill). `PromptSkipPlan` skips most work in layers `20–39`, leaving `93%` of `16K` prefill on Socket 0's `4` cards (`6,133 ms` S0 vs `1,119 ms` S1 tail, `seen`) while Socket 1 idles.
- **Why `12` or `14` GPUs (`6+6` or `7+7`) break TP divisibility (`modeled`, `dead end`):** DeepSeek-V4.1-Flash uses `d = 5120`, `64` heads, `2304` MoE inter, `40` layers, and `384` experts. `5120` divides evenly by `2`, `4`, `8`, and `16`, never by `6`, `7`, `12`, or `14`. Xenithium wire also requires power-of-two TP groups. Dual-socket `6+6` forces `PP3 x TP4` to split Stage 1 (`2+2`) across sockets (re-introducing per-token cross-socket wire). Dual-socket scaling aligns only at `16` GPUs (`8+8`), whereas single-socket EPYC SP5 DDR5 aligns at `8` (`x16`) or `12` (`PP3 x TP4` `x8`).
- **Why Expert Parallelism (`EP`) loses to `TP`/`PP` at `B=1..16` (`modeled`, `dead end`):**
  - `DP8 Attn + EP8 MoE`: `7.29 GiB` dense + `25.93 GiB` experts = `33.3 GiB/card`, overflowing `31.3 GiB` VRAM by `16.3 GiB` total plus `1.4–1.8x` Zipf skew.
  - `DP2(TP4 Attn) + EP2(TP4 MoE)`: `29.9 GiB/card`, adds `40` cross-socket MoE swaps/step (`4.9 MB/card` at `R=48`) and `1.08–1.15x` skew, cannot DP2 single-stream `16K` prefill, and trails `PP2 x TP4`.
  - `TP4 Attn + EP8 MoE`: adds `40` cross-socket host-staged All-to-All round-trips (`12–18 MB/card` at `R=48`) plus `1.4–1.7x` Zipf imbalance.
  - `TP4 + RAM` cold offload (`DP2 x TP4`): measured `5.1 tok/s` decode and `7 tok/s` prefill (`6.6–98x` slower, `seen`, `dead end`).

---

## 5. Complete Optimization Catalog (`v6-pass1` through `v6-pass28`)

The `ideas.json` ledger holds `154` cards across `v6-pass1` through `v6-pass22` (`68` `verified`, `58` `progress`, `13` `archived`, `6` `planned`, `5` `rejected`, `2` `testing`, `2` `done`, `seen`). Live `UD-IQ3_XXS` `B=16` steady decode rose from `269.73 tok/s` (`v6-pass8`) to **`506.78 tok/s`** (`529753fe`, `seen`). `16K` cold prefill rose from `896 tok/s` (`v6-pass8`) to **`2,762.5 tok/s`** (`529753fe`, peaking at `2,910.1 tok/s` in `v6-pass11` and `2,779.7 tok/s` in `v6-pass20`, `seen`). Waves 2c to 8 then gave **`685.7 tok/s`** decode and **`5,313 tok/s`** prefill on IQ3, and **`547.5 tok/s`** decode on Q4 (`seen`).

### 5.1 Milestone Throughput Progression (`seen`)

| Pass / Commit | Quant | `B=1` (`tok/s`) | `B=16` Decode (`tok/s`) | `16K` Cold Prefill | Warm CoW Prefill | Core Deliverable |
|---|---|---:|---:|---:|---:|---|
| `sycl-ref` | `IQ1_S` | `14.8` | `17.2` | `236.1` | — | `llama.cpp` SYCL baseline |
| `v4` (`ea5cea6c`) | `IQ1_S` | `127.7` (`PP2`) | `372.5` (`PP2`) | `1,172.0` | — | `PP2 x TP4` + Socket-1 DSpark |
| `v6p2b` (`b075a3be`) | `IQ1_S` | `92.41` bare | `568.8` bare (`PP2`) | `1,293.0` | — | Grouped IQ DPAS + continuous PP2 |
| `v6p4` (`979adef0`) | `IQ1_S` | `167.3` (`k=3`) | `524.0` (`PP2 k=2`) | `4,720.3` (`4x4K`) | `11,353.1` | Basalt 6-branch port + SAM + CoW |
| `v6p8` (Base) | `UD-IQ3_XXS` | `86.2` (`k=4+REST`) | `269.73` (`TP8` bare) | `1,636.4` | `6,154.3` | First `100%` VRAM Real Gold + E8M0 palette |
| `v6p9` (`6357f291`) | `UD-IQ3_XXS` | `92.7` warmup | `370.4` (`TP8` bare) | `2,229.6` | `2,228.9` *(bug)* | `2x` `MXFP8` Engram + `1024`-row prefill |
| `v6p11` (`482386b0`) | `UD-IQ3_XXS` | `95.8` (`PP2 k=3`) | `341.2` (`PP2` bare) | `2,910.1` | `2,901.7` *(bug)* | `PP2 22/18` split + `P11-A/B/C` (`fold=32`) |
| `v6p13` (`b4ec9451`) | `UD-IQ3_XXS` | **`96.8`** (`PP2 k=3`) | `366.1` (`TP8` bare) | `2,326.9` | **`8,994.5`** | Zero-bubble PP2 + CoW fix + `0/0` spills |
| `v6p16` (`33106391`) | `UD-Q4_K_XL` | `37.82` (`2K` bare) | — | `587.9` | — | First live Q4 (`81.7%` hot VRAM, `0` disk) |
| `v6p20` (`771d5208`) | `UD-IQ3_XXS` | `91.80` | `369.13` agg (`PP2 d2`) | **`2,779.7`** peak | — | `7/7` Opus 5.6 tracks + `2aaa05ab` + `5b571069` |
| `v6p22` base (`3437cd25`) | `UD-IQ3_XXS` | — | `360.40` steady (`PP2 d2`) | — | — | Honest `512`-tok v2 baseline (mHC reverted) |
| **`v6p22` (`529753fe`)** | **`UD-IQ3_XXS`** | **`97.83`** post-pf | **`506.78`** steady (`+40.6%` `PP2 d2`), **`430.51`** (`TP8 d2`) | **`2,762.5`** (`5.88 s`) | — | Decode MoE Rockets (`deb9fad7`/`1ec32de7`) + `799fc3fa` + `1d1da7ef` |

**Waves 2c to 8, all on Dec 22, 2026 (`seen`).** Decode is `windowed_steady_tok_s` at `B=16` with `512` tokens. `agg` is `agg_decode_tps`. Prefill is `16K` cold on IQ3 `TP8`, two runs.

| Wave / build | IQ3 prefill (`tok/s`) | IQ3 `PP2 d3` decode | Q4 decode | Main change |
|---|---:|---:|---:|---|
| 2c `65a0891f` | `2,777.0` (Wave 2A, `e459a226`) | `551.1` (`d2 532.0`, `d4 498.3`) | `TP8 d2 260.5` | `split=21`, decode MoE `down` |
| 3b `0a17d743` | `3,534.1` | `602.8` | `TP8 d2 312.7`, `PP2 d2 229.6` | Q4 hot ranks on all `40` layers |
| 4 `8da1ece7` | `4,678.7 / 4,689.5` | `626.6` (`160 W`: `640.7`) | `TP8 d2 309.0`, `d3 298.9` | BF16 gather, `d85e8869`, `f5963fca` |
| 5 `dc7a5b6a` | `5,054 / 4,974` | `645.8` (`661.2` agg) | `PP2 d2 465.3` (`485.0` agg), `d3 445.6` | Live expert exchange on `PP2` (`49061e6d`) |
| 6b `510267cd` | `5,098 / 5,016` | `655.4` (`666.4` agg) | `PP2 d2 547.5` (`550.5` agg) | Q4 `split=21`, two exchange threads, `--reserve 0.8` |
| 7 `1c8c54b8` | `5,313 / 5,198` | — | `PP2 d3 542.9` (`553.8` agg) | Packed Hop 1, wire fault fixed |
| 8 `6500f3eb` | TTFT `3.04 / 3.09 s` | **`685.7`** (`695.3` agg, `1,175 W`) | **pending** | TP4 sums on the copy path (`59c1d1ad`) |

- Wave 6b ran at a host load of `17–20` and Wave 7 at `5–12`. Part of the Wave 7 gain can come from the lower load.
- Wave 8 is a log result. Its JSON files and server logs are still on `core5`. The dashboard does not have them.
- A warm `16K` prompt with `8,192` cached tokens has a TTFT of `1.79 s` (Wave 5, `seen`).

### 5.2 Decode MoE Kernels (Transferable to Any Quantized MoE Engine on Xe2)

| Optimization | SHA (Branch / Unified) | Files & Functions | Bottleneck & Exact Trick | Measured Before -> After | Transferability |
|---|---|---|---|---|---|
| Multi-row IQ DPAS & binary-tree fold | `b075a3be` (`v6-pass2-moe`) | `moe_iq.cpp`, `iq_decode_pass.hpp` | `MR=1` fallback caused `+5.26 ms` PP2 cliff. Grouped `2/4/8` rows into signed XMX DPAS passes (`<= 4` rows/pass), folding `8` scale groups in bit-reversed order for `0 B` spill. | PP2 `B=16` bare `IQ1_S` `+57.4%` to `568.8 tok/s` (`seen`) | High (any 2–4-bit Xe2 MoE) |
| 12-format MoE + 32-weight MXFP4 down sharding | `87a84b0d` (`v6-pass6-iq3-moe`) | `moe_iq.hpp`, `moe_iq_dec.hpp`, `iq_expert_store.cpp` | Eliminated cross-card super-block overlap on `down` rows via `dn_byte_offset(card)`. | `-52.38 GiB` IQ3, `-69.84 GiB` Q4 VRAM (`modeled`) | High (any TP-sharded MoE) |
| Real Gold zero-spill block streaming | `684aa459` (`v6-pass7-real-gold-zero-spill`) | `moe_iq.cpp`, `moe_iq_dec.hpp` | Keeping `32` decodes live caused `134` spills (up to `64,768 B` MXFP4). Streamed block-by-block holding only addresses in GRFs. | `134 -> 0` Real Gold spills (`seen`) | Mandatory on Xe2 `128` GRF |
| Bit-exact `2`-bit E8M0 scale palette | `5b5e49a9`, `9cfbf29c` (`v6-pass8-e8m0-gpu-palette`) | `mxfp4_e8m0_palette.hpp`, `moe_iq_dec.hpp` | Packs per-panel E8M0 exponents into `2`-bit palettes with `kRaw` fallback bit `1u<<31` when `>= 5` scales exist. | Saved `2.812 GiB` live IQ3 (`seen`), `11.72–11.86 GiB` Q4 (`modeled`) | High (any MXFP4/FP4 model) |
| `IQ3_S` / `Q4_K` FP32 FMA parity pins | `40d9c763`, `3865ae4e` (`v6-pass12`, `v6-pass16`) | `moe_iq_dec.hpp` (`iq_mad`, `iq3s_scale`) | `icpx` FMA drift broke TP4 parity. Pinned `fma(ls, d + d, d)` matching `1,015,808` finite FP16 cases bit-for-bit. | `14/14` GPU parity (`76,633/76,633` checks, `seen`) | Mandatory on `icpx 2026.2` |
| Small-batch fused MoE (`R=2..8`) | `4da4c337`, `56aac06b` (`v6-pass15-small-batch-moe-fuse`) | `moe_small_fused.hpp`, `moe.cpp` | `R=1` (`11.73 ms`) jumped to `R=4` (`25.53 ms`). Quantized inputs inside route kernel and fused SwiGLU + K32 records. | `-80` kernel dispatches/step, `5.2x` less intermediate traffic (`modeled`) | High (`B=1` spec decode) |
| Paired shared+routed IQ & `decode_wide<64>` | `9ed2af95`, `de23b17c`, `3b54f92e` (`v6-pass18`, `v6-pass20`) | `moe.cpp` (`WideShared`, `decode_wide<64>`) | Paired shared+routed IQ through `R=32`, fused shared gate/up + quant at `R=33..64`, widened down WGs `256 -> 512` cols. | Enabled wide `B=16` steps in `771d5208` (`seen`) | High (shared-expert MoEs) |
| **Decode MoE dword panel gathers & 20-item gate WG** | **`deb9fad7`** (`0e5397de` in `529753fe`) | `moe.cpp`, `moe_iq.cpp`, `moe_iq_dec.hpp` (`kPairedGateItems=20`), `test_moe_iq_ds.cpp` | Cut DPAS gathers per K32 (`IQ3_XXS 7->3`, `Q3_K 35->5..7`, `IQ3_S 2`) and cut paired gate WG `40 -> 20` items (`64`-thr core). Added 1-card `--bench-decode-tp8`. | `R=48 U=98 zipf`: IQ3 `70.55 -> 62.44 ms` (`113.7 GB/s`), Q4 `104.52 -> 102.51 ms`, `13/13` bit-exact hashes (`seen`) | **Direct win for Qwen4/Ember** |
| **MXFP4 dword bit-math rocket (replace `iselect` LUT)** | **`1ec32de7`** (`6a4486f5` in `529753fe`) | `moe.cpp`, `moe_iq_dec.hpp` (`mx_code_values`, `mx_panel_weights`) | `iselect` LUT made MXFP4 experts take `19–24 us` vs `11–15 us` in IQ3 mix (`seen`). Replaced LUT with `64`-weight/SIMD16 dword bit-math (`0` added spills). | 1-card `R=48 U=98 zipf`: Q4 **`104.52 -> 37.60 ms` (`2.78x`, `234.4 GB/s`, peak `333.9 GB/s` / `55.3%` of `604`, `77/77` bit-exact)**. IQ3 **`70.55 -> 40.56 ms` (`1.74x`, `175.0 GB/s`)**. Live `PP2 d2` **`+40.6%`** (`360.4 -> 506.8 tok/s`, `seen`) | **Must-port for NVFP4/MXFP4** |
| **IQ3/Q3_K/IQ2 `256 B` cached gate/up + DP4A to 4 rows** | **`3148b7b9`** (`v6-pass23-moe-iq3-gateup-rocket`, merged in Wave 2c) | `moe.cpp`, `moe_iq_dec.hpp` (`iq_load`, `iq_sparse_gate`, `kDotGateRows=4`) | Unaligned `196 B`/`220 B` L2-bypassing loads caused `1.92x` (IQ3) and `1.82x` (Q3_K) DRAM double-reads (`modeled`), causing `28.83 ms` (`1`-row) / `43.24 ms` (`2`-row) `iq3_xxs` `gate_up` cliff (`seen`). Restricted L2 bypass to `P>=64`, read `256 B` L2-cached + `2`-col prefetch, moved `2–4`-row gate/up to DP4A. | Job `#8089` Part 1 (`seen`): `0` spills, `0` faults, Q4 `77/77` (`1`-row `15.97 -> 13.37 ms`, `2`-row `27.39 -> 25.82 ms`, `4`-row `24.34 -> 22.09 ms`), IQ3 `10/693 -> 8/693`. Modeled IQ3 `R=48 U=98`: `40.56 -> ~32 ms` | **Critical Xe2 L2 alignment rule** |
| Eight `down` rows at once in the `1`- and `2`-row passes | `d85e8869` (in `8da1ece7`) | `moe_iq_dec.hpp` | The `down` pass of sparse experts read one row at a time. | TP8 IQ3 `R=48 U=98`: `32.83 -> 31.31 ms`, equal hashes (`seen`) | High |

**Stop here for `gate_up` decode changes (Wave 6a, `seen`).** Three attempts gave no net gain, see 6.1. The remaining question is the VRAM bandwidth that decode MoE uses:
- The formula for independent routing gives `121` experts per layer at `24` rows, about `90%` of `608 GB/s` on Q4 stage 0 (`modeled`).
- The exchange log of Wave 6b shows `57.04` unique experts per slot and step. With that count the result is about `43%` (`modeled`).
- The log count possibly does not describe a full `24`-row step. The question is open. Do not use "MoE is at the memory limit" as a fact.

**Real `UD-IQ3_XXS` layer types, from the GGUF headers (`seen`).** Table `kIq3Layers` (`tests/test_moe_iq_ds.cpp:921`) is still wrong at `6500f3eb`.

| Layers | Gate and up | Down |
|---|---|---|
| `0–1` | `iq2_xs` | `mxfp4` |
| `2–4` | `iq2_xxs` | `mxfp4` |
| `5–9` | `iq2_s` | `mxfp4` |
| `10–14` | `iq2_s` | `q3_k` |
| `15–24` | `iq3_xxs` | `mxfp4` |
| `25–34` | `q3_k` | `mxfp4` |
| `35–37`, `39` | `iq3_xxs` | `iq3_s` |
| `38` | `q3_k` | `q3_k` |

### 5.3 Prefill MoE, CSA, Dense GEMM, mHC, and Engram Optimizations

| Optimization | SHA (Branch / Unified) | Files & Functions | Bottleneck & Exact Trick | Measured Before -> After | Transferability |
|---|---|---|---|---|---|
| Signed INT8 XMX DPAS IQ prefill | `53e0eaba`, `304dbd28` (`v6-pass4-basalt-moe-wire`) | `moe_iq_rows.cpp`, `moe_iq_rows_int8.hpp` | Used `2x` Xe2 INT8 XMX rate and skipped `43.75%` TP8 zero-column Down-K waste. Fixed `+8.9 ms` INT8 wire pileup. | `B=1 k=5` `33.22 -> 20.76 ms` (`seen`) | High (any Xe2 prefill) |
| `1,024`-row prefill slab + Prompt-Skip + `BR=32/64` mHC | `31c04755`, `3295e5df`, `77c23901` (`v6-pass4`, `v6-pass9`, `v6-pass14`) | `prompt_stream.hpp`, `model_group.cpp`, `mhc_esimd.hpp` | Reserved `1,024`-row CSA/Engram slab before wire folding, skipped interior prompt tokens in L21–39, preloaded `mHC` `fn` across `BR=32/64`. | `IQ1_S` `4,720.3 tok/s` (`4x4K`), `IQ3` `16K` `1,636 -> 2,230 tok/s` (`+36.2%`, `seen`) | High (prefill planner) |
| Prequantized K32 MoE prefill + `fold=32` wire + CSA union | `876a763e`, `039e9fe0`, `cdd1ab12` (`v6-pass11`) | `moe_rows.cpp`, `moe_iq_rows.cpp`, `wire_hop3.hpp`, `model_group.cpp` | Packed `36 B` down records (`-94.4%` quants `modeled`), shrank TP8 `wire_unit` `32.5 -> 22.5 MiB/fold` (`-222.5 MiB/card`), added `64`-thr ESIMD top-512 CSA union. | `IQ3` `16K` cold prefill `2,230 -> 2,910 tok/s` (`+30.5%`, `seen`) | High |
| Multi-chunk prefill MoE + IQ2 grid + `kMaxXlGroup=32` | `5dd1db37`, `bfa74a6e` (`v6-pass21-moe-rocket`) | `moe_iq_rows.cpp`, `moe.cpp` | Added multi-K32 loads, `64`-bit IQ2 grid lookups, and `<= 32` WG guard in XL. | `16K` `[PFPROF]` MoE halved `2,242 -> 1,158 ms` (`seen`) | High (XL prefill MoE) |
| **Prefill MXFP4 bit-math rocket** | **`799fc3fa`** (`v6-pass22-prefill-moe-mxfp4`, in `529753fe`) | `moe_iq_rows.cpp` (`iq_chunk_mx`), `moe_mxfp4_dec.hpp` | Replaced `iselect` LUT in prefill MoE with `15` int ops per `64` weights (`0/65,536` dword diffs in Python `modeled`). | `16K` `[PFPROF]` MoE dropped further `1,158 -> 1,002 ms` (`seen`) | **Must-port for NVFP4/MXFP4** |
| **7-part `[PFLAYER]` prefill MoE profiler** | **`04d1a770`** (`v6-pass23-prefill-moe-prof`, in `e459a226`) | `moe_rows.{hpp,cpp}` (`MoeRowsStage`), `model_group.cpp` | Splits `[PFLAYER]` `moe=` into `route`, `group_prequant`, `gate_up`, `down`, `combine`, `shared`, `other` to expose the `~560 ms` stall inside `1,002 ms` MoE (`modeled`). | In use since Wave 2A, see the table below (`seen`) | High (diagnostics) |
| `256`-GRF `csa_pf_attn` + SIMD32 union merge | `0630bf32` (`v6-pass21-csa-attn-xmx`, in `529753fe`) | `csa_pf_attn.{hpp,cpp}` (`XL`), `model_group.cpp` | `csa_attn` took `502 ms` of `16K` prefill (`seen`). Replaced with `16`-thr `256`-GRF kernel (`1.1 -> 0.4 MiB` SLM, `23 -> 8` barriers/64 keys `modeled`) + SIMD32 union. | `16K` `[PFPROF]` `csa_attn` dropped `223 -> 85 ms` (`seen`) | High (long-ctx attention) |
| `2x` NUMA-duplicated `MXFP8` Engram + `8x` row-split key proj | `622347fc`, `d6af0cd7`, **`ea49dff4`**, `28709cb8` (`v6-pass4/6/21`) | `engram_table.{hpp,cpp}`, `model_group.cpp` (`split_gate`) | `MPOL_BIND` duplicates `188.83 GiB` bit-exact `MXFP8` Engram (`0.0000` RMSE, `seen`) per socket (`0` disk reads, `0.37–1.10 s` warm prewarm). `ea49dff4` splits TP8 key proj `8x` by rows across cards (`25.6 ms` baseline `seen`), and `28709cb8` widens L0 overlap `16 -> 64` rows. | `16K` `[PFPROF]` `engram` dropped `51.2 -> 20.0 ms` (`seen`) | High (any large embedding table) |
| Multi-row mHC, `Woa`, `pf_dense` 4-tile, `csa_idx` | `9ae8f103`, `c7183bd0`, `5f88fd3a`, `443ae0bd`, `812987f7` | `mhc_esimd.hpp`, `csa_proj.cpp`, `pf_dense.cpp`, `csa_index.cpp` | `HGN_WG=2` CSA, hoisted `Woa` `KS=8`, `512 B` double-buffered streaming `dense`, `slm_pipe_a8<16,4>` `pf_dense` (`<= 104` GRFs), socket-local `csa_idx` mailboxes, separate mHC SLM reducing barriers `5 -> 3` (`POST`) / `4 -> 2`. | `R=16` mHC `5.04 -> 1.77 ms` (`2.85x`), `Woa` `1.69 -> 0.46 ms` (`3.67x`), `16K` `dense` `202 -> 114 ms` (`seen`) | High (core Xe2 primitives) |

**Prefill changes of Waves 3 to 8:**

| Change | SHA | Result |
|---|---|---|
| BF16 attention gather | `fec594ec` | About `+22%` prefill, see 4.4 (`seen`) |
| Block stores for prefill MoE tiles, joined `down` output | `f5963fca` | `down` per `mxfp4` layer: about `7.0 -> 3.6–3.8 ms` (Wave 4, `seen`) |
| Skip layers `20–39` under the last prefix snapshot | `e6724202` | The first chunk runs layers `0–19` only (`seen`) |
| Upload Engram rows while the wire is idle | `c5fa9e4e` | In Wave 5 and later. Its own gain was not measured |
| Prompt attention back on `1,024`-row batches | `7a209f1f` | Reverts the batch size of `007c0ca0`, which raised `dense` from `207.9` to `223.4 ms` (`seen`). The cause is not proven |

| `[PFLAYER]`, `16K` cold (`ms`, `seen`) | GPU total | Wire and wait | Gate/up | Down | Dense |
|---|---:|---:|---:|---:|---:|
| Wave 5 `dc7a5b6a` | `3,226.5` | `2,047.2` | `329.2` | `184.6` | `207.9` |
| Wave 7 `1c8c54b8` | `3,112.5` | `1,961.5` | `298.5` | `185.6` | `221.2` |

The wire is still `63%` of the GPU time, so it stays the first target.

### 5.4 `UD-Q4_K_XL` Cold Layers, Host Mirror, and Dual-EPYC NUMA CPU MoE

Because `UD-Q4_K_XL` (`277.4 GiB` backbone, `KLD 0.0090`) exceeds `250.4 GiB` VRAM by `~50–60 GiB` (`seen`), Blueshift splits experts across `8x B70` VRAM (`78.6–81.7%` hot, `12,076–12,551` experts `seen`) and `1.0 TiB` DDR4 (`288.42 GB/s` AVX2 `seen`):

- **Ranked hot placement (`--hot-rank`, `iq_ranked_hot` in `85a3bc9f`):** Ranks experts by `reads / (cards * blob_bytes[layer])` and stages hot experts in VRAM order. Fixes PP2 Stage-1 CPU MoE pinning to global Socket-1 cards `4..7` (`modeled` Q4 `B=16`: `-19.7 ms` NUMA pins, `-22.3 ms` hot placement).
- **Late cold layers and full host mirror (`35da0542`, wired in `b51b7da8` on `v6-pass19`, default OFF):**
  - `XEN_COLD_LAYER_MIN=21`: Keeps every expert in layers `< 21` `100%` VRAM-resident and pushes cold experts into late layers `>= 21` (which carry less `16K` prefill work under `PromptSkipPlan`).
  - `XEN_DIRECT_MIRROR=1`: Allocates a direct host slab for every expert (hot and cold) so live expert exchanges (`3f4c931d`) copy zero bytes back from VRAM.
- **NUMA-split `16`-channel AVX2 CPU MoE (`e3a5ad4f`, `cdc5fc28`, `9190f651`, `7fc8ca5c`, `3ef63799`, `1c26a9ba`, `a595046d`):** Binds MXFP4 slabs per socket (`MPOL_BIND` via `/sys/devices/system/node/node1`). Overlaps GPU hot experts with `96`-core AVX2+FMA cold work (`MoeCpuLink`). Lifts `kMoeCpuRows` to `64`, adds grouped cold prefill streaming (`max_ring_slots=64`), and prefetches cold experts into `384 MiB` EPYC L3 (`modeled` cut TP8 cold misses `18.49% -> 3.58%`). First live bare `UD-Q4_K_XL` (`v6p16` `33106391`, `seen`): `37.82 tok/s` (`2K`), `37.42 tok/s` (`16K`), `587.9 tok/s` cold prefill, `0` drive reads, `0` wire errors.

**Q4 recipe for `B=16` (`547.5 tok/s`, Wave 6b, `seen`):** `XEN_DS41_PP2_TP4=1`, depth `2`, `--hot-rank ds-dec-P234-frozen.xrc`, `XEN_COLD_LAYER_MIN=0`, `XEN_DIRECT_MIRROR=1`, `--moe-cpu-threads 6`, `--reserve 0.8`. There is no `--pp2` flag. For decode this replaces `XEN_COLD_LAYER_MIN=21`, which put all cold experts into `19` layers (`TP8 d2`: `260.5 -> 312.7 tok/s`, together with the ranks and `6` threads).

| Q4 `PP2 d2` | Split | VRAM hit | Stage 0 / 1 (`ms`) | Cycle (`ms`) | Steady `tok/s` |
|---|---:|---:|---:|---:|---:|
| Wave 3b `0a17d743` | `20` | `88.2%` | `50.30 / 78.59` | — | `229.6` |
| Wave 5 `dc7a5b6a` | `20` | `98.0%` | `30.76 / 38.98` | `45.06` | `465.3` |
| Wave 6b `510267cd`, `--reserve 0.8` | `21` | `99.2%` | `34.07 / 32.37` | `38.28` | `547.5` |

- `49061e6d` started the live expert exchange on both `PP2` stages. This is the main cause of the step to `465.3`.
- `e4e1c235` moves one layer to stage 0, because stage 1 also runs DSpark. `e04d31e2` uses two threads for an exchange batch (`64–68 -> 30.5–34.3 ms`).
- With `--reserve 2.0` the same build gave `526.4 tok/s`. Overflow at `0.8` is `5.24 / 3.26 GiB` per card.
- Depth `3` gives no gain on Q4: `542.9 tok/s` with a cycle of `46.48 ms` (Wave 7).

### 5.5 `DSpark`, `lm2` Screen, CoW `KvPages`, `U(R)` NNLS, and Runtime Scheduling

- **Socket-1 TP4 + EP2 `DSpark` (`ea5cea6c`, `64b3d697`, `77c23901`, `3f403c5f`, `f632bf19`):** Runs `DSpark` on Socket-1 TP4 in PP2 (`0.11 ms` handoff). Uses EP2 x TP4 across `8` cards in TP8 (`77c23901`). EP2 reclaims `1.09–2.14 GiB/card` to clear the `0.73 GiB` `VRAM_PG_CLAMP` (`modeled`). `f632bf19` sizes multi-slot drafting to `48` rows (`16` streams x depth `3`). `05a9c3df` fixed Beam-16 starvation (marginal `step_prob >= 0.02`, Beam-0 spine protection), lifting TP8 `16K` Beam-8 `topk64` `+80%` to `94.69 tok/s` (`seen`).
- **2-bit `lm2` screened LM head (`0a236d91`/`c9a61409`, `6f5588f2`):** Reuses `Head`'s `2`-bit `lm2` screen (`44.38 MiB/card` on Socket 1 only) before INT8 rescoring. This cuts TP4 LM-head reads `2.5x–4x` (`165.5 -> ~40 MB/card`) and EP2 PCIe logits `29.7x` (`modeled`, bit-exact `seen`). `6f5588f2` runs `17–64`-row `lm2` screens in `1` weight pass instead of `2–4`.
- **CoW `KvPages` + `prefix_anchor` + dual-order SAM (`82e20c03`, `d683cbf8`):** Shared Copy-on-Write KV pool (`<= 256` pinned host snapshots) + `0.40 us` 3+8-gram `SuffixDrafter` (`seen`). Warm `16K` prefix hit `11,353.1 tok/s` (`IQ1_S`, `3.87x` cold) and `8,994.5 tok/s` (`UD-IQ3_XXS`, `3.86x` cold, after `d683cbf8` fixed `PromptSkipPlan` skipping intermediate snapshots, `seen`).
- **`2aaa05ab` `DSparkMerge` head-pick hang fix (`origin/v6-pass21-fix-dspark-head-pick`, in `771d5208`):** `DSparkMerge` returned early when all local slots fell below confidence `0.02` (common on `chat`). That skipped both `PickWire` hops and parity advance, hanging peers on cards `4–7` (`seen`). The fix makes every card run both hops and advance parity (zero-build workaround: `XEN_DRAFT_CONF_CUT=0`).
- **3-param `U(R)` NNLS scheduler and zero-pad `BatchWindow` (`eba58688`, `2cb8d7b7`, `78f7cf44`):** Exact active-set KKT NNLS fits `c(R) = c_0 + c_1*R + c_u*U(R)` where `U(R) = E*(1 - (1 - k_e/E)^R)` (`E=384, k_e=6`) models unique active MoE experts (`seen`). `BatchWindow` skips graph-recording steps (`batch_engine.cpp:1750`) and drops `> 3x` outliers. Note: `U(R)` water-filling is inactive on `PP2` with `>= 4` streams (`seen`).
- **PP2 prewarm (`1d1da7ef`), `prefill_begin_many` (`8109f8be`), PP2 timers (`343598f9`), and NUMA runtime (`30ef9c2d`, `dc76060b`):**
  - `30ef9c2d`: Pinned 8-card L0 graph replay workers to local NUMA nodes (`0.110 us` median skew over `10,000` releases, `seen`). `dc76060b` added `memory_order_seq_cst` to stop futex lost wakeups.
  - `1d1da7ef`: Batched PP2 pre-warm (`39 -> 6–7` post-serving graph records, `seen`/`modeled`).
  - `8109f8be` (merged in Wave 2c): Pipelined `PromptMany` for up to `16` short PP2 cached tails (`<= 256` resident / `<= 512` cold). Targets the `4.27 s` TTFT lag (`seen`, modeled spread `2.0–2.2 s`, `+15%` agg at `256` tok).
  - `343598f9` (in `e459a226`): Under `XEN_DEPTH_TRACE=1`, prints `64`-cycle mean `stage0_ms`, `stage1_ms`, `accept_ms`, `dspark_ms`, `cycle_ms`, `s0_idle_ms`, `s1_wait_ms`, `start_ms`, `gap_ms`, and `split`.

### 5.6 Basalt Trick Audit (`6/52` -> Ported Set, Session `d60fa227`)

Comparing `jesdga95/basalt` against Blueshift (session `d60fa227`, `ideas.json` #30, `seen`) cataloged **`52` portable techniques**: `6` already copied, `24` partial, and `22` missing. Six `v6-pass4-basalt-*` branches merged into `979adef0` ported the lossless high-value set:
1. Signed INT8 XMX DPAS IQ prefill + folded Hop-3 RS+AG (`304dbd28`).
2. `1,024`-row CSA/Engram slab, `BR=32/64` mHC, Layer-20 Prompt-Skip, `2`-bit LM-head screen (`31c04755`).
3. Dual-order `3+8`-gram SAM drafter + CoW `KvPages` + `prefix_anchor` (`82e20c03`).
4. `R=64` `uint64_t tree_mask[64]` native tree CSA + cross-row KV tile reuse (`953f56de`).
5. `512 B` double-buffered `moe_shared` + `2x` `MPOL_BIND` NUMA Engram (`622347fc`).
6. Tau-Hunter `argmin -> argmax` fix + `M=4` Markov beam Tree-16 + Plackett-Luce rejection + `DraftCostNNLS` (`eba58688`).

Rejected Basalt items (`dead end`): running `basalt` directly (CUDA-only), `FP8`/`FP4` KV during prefill (halved `16K` prefill throughput `seen`), and `MARKOV_TOPK=16/32` (dropped `tau` `3.10 -> 1.69–2.02` `seen`, floored to `64` tiles in `979adef0`).

### 5.7 Qwen4-35B-A3B, Muse-Glimmer-1.5 and Qwen3.8-27B (Dec 22 and 23, 2026)

All numbers in 5.7 to 5.9 are `measured` at `150 W` for each card, unless a line says `calculated`. These are the values of the public page.

**`2` cards, `BF16` KV (total `tok/s`):**

| Model and weights | `1` / `4` / `8` / `16` streams | `16K` prompt | KLD against `BF16` | Context through the API |
|---|---|---:|---:|---:|
| Qwen4-35B-A3B, `FP8` experts, `int8` other layers, DFlash2 | `261` / `529` / `608` / `690` | `8,850` | `0.0185` | `479,232` |
| Muse-Glimmer-1.5-30B, `W8` (`int8` group `32`), `NVFP4` DFlash2 | `56` / `183` / `259` / `399` | `2,295` | `0.0024` | `474,112` |
| Qwen3.8-27B, `W8` (`int8` group `32`), `INT4` DSpine-b16 | `99` / `269` / `340` / `455` | `2,249` | `0.0044` | `252,928` |

- KLD is the mean over prose, code and math. Prose alone is higher: `0.035` to `0.039` for Qwen4 with `FP8` or `INT8` weights and `BF16` KV.
- Qwen4 owner rows: `16K` prompt `7,628` to `8,859 tok/s` (`+16.1%`, build `596b2bf3`), KLD `0.000000` against the same `FP8` build.
- Abliterated Qwen4 `INT4`: `16` streams `1,085` (normal) and `1,089 tok/s`, and the reading speed is the same. `1` stream is `7%` slower (`368` against `341`), because the drafter was made for the normal model.
- API tests: Qwen4 found both facts in a `479,359`-token prompt, first token after `89.3 s`. Muse did so at `474,003` tokens after `645 s` (before the faster prompt build).

**`8` cards, four servers of `2` cards, `BF16` KV, short prompts, builds from before the merge:**

| Model and weights | `4` / `8` / `16` / `32` streams | Four `16K` prompts | GPU power at `16` streams |
|---|---|---:|---:|
| Qwen4-35B-A3B, `FP8` | `1,034` / `1,502` / `1,956` / `2,502` | `31,842` | `1,199 W` |
| Qwen3.8-27B, `W8` `int8` | `408` / `664` / `1,040` / `1,382` | `8,271` | `1,197 W` |
| Muse-Glimmer-1.5-30B, `W8` `int8` | `233` / `429` / `762` / `1,007` | `8,708` | `1,193 W` |

Repeats at `4`, `8` and `16` streams agree within about `1%`. Qwen4 at `16` streams repeated at `1,976`, so it is probably `3` to `4%` below the older build `64565346` (`2,033`).

**`INT8` KV against `BF16` KV (`2` cards, `W8` weights, short prompts):**

| Model, KV | `1` / `4` / `8` / `16` streams | `16K` prompt |
|---|---|---:|
| Qwen3.8-27B, `BF16` | `99` / `262` / `339` / `447` | `2,189` |
| Qwen3.8-27B, `INT8` | `93` / `260` / `336` / `443` | `2,239` |
| Muse-Glimmer-1.5-30B, `BF16` | `56` / `187` / `249` / `394` | `2,232` |
| Muse-Glimmer-1.5-30B, `INT8` | `58` / `187` / `256` / `392` | `2,236` |

**Stock upstream Xenithium `9ffd2773` against our fork `596b2bf3`** (Qwen4 `FP8`, `BF16` KV, `2` cards, KLD the same within the noise):

| Engine | `1` / `4` / `8` / `16` streams | Prompt |
|---|---|---:|
| Upstream | `262` / `599` / `715` / `802` | `6,927` |
| Ours, with owner rows | `254` / `520` / `606` / `684` | `8,812` |

Upstream writes up to `18%` faster and we read `27%` faster. **Open:** a port is in work. Do not say that our engine is faster than Xenithium.

**Muse prompt work:**

- Time shares of a `16K` prompt before the fix: weight matrix math `60%`, card sums `28%`, attention `7%`.
- Fix: split the card sums, so that each card norms its own rows (`ecbb5909`, in the merge): `1,368` to `1,616 tok/s` (`+18.1%`), `1,659` with `1,024`-row steps.
- Matrix bench, `1` card: production body `53 TFLOPS`, best `BF16` body with equal bits `65`, `INT8` body `81` without the activation quantize time. **Open:** not in the engine.
- `W8A8` activation scale: `group` passes (KLD `0.0024` or less). `row` fails (see 6.1).
- Build `596b2bf3` was `7` to `8%` slower than `64565346` at `8` and `16` streams. Suspect: `b6cf5410` reads the MLP weights two times above `16` rows. The fix `d57cc713` is in the merge. **Open:** its effect is not measured alone.

**Idle power, one card (card `2`):** `41.6 W` to `5.8 W` (the card's own counter, one run). Do the steps in this order:

1. Set `power/control=on`, so that the card is awake.
2. Set ASPM L1 on at both ends of the card's three links, upstream port first (`setpci ... CAP_EXP+10.w=0002:0003`). Keep L1.1 and L1.2 off.
3. Open and close debugfs `forcewake_all` one time.

A sleeping port loses the L1 write when it wakes, so wake the card first. An unload of a model alone saves only `1` to `3 W` for each card. The speed check passed (Qwen4 `FP8`, `2` cards): `1` stream `+1.2%`, `16` streams `-0.6%`, `16K` prompt `-0.3%`.

**The low state does not hold.** After `3` of `3` unloads, both cards went back to `41` to `44 W`. The fix for this held for `20 s` in only `2` of `6` cases. So the setting is not installed, and idle cards do not use about `6 W` today. See `tools/slot_manager/IDLE_POWER.md`.

### 5.8 Training on 8 Cards

**Qwen3.8-27B, full-weight fine-tune, `8` cards** (random tokens, a speed test). `BF16` weights and gradients are on the cards. `FP32` master weights and AdamW state are in system RAM.

| Tokens per step | Microbatches `m` of `4,096` | Step time | `tok/s` | Time for `1B` tokens (`calculated`) |
|---:|---:|---:|---:|---:|
| `128K` | `32` | `94.3 s` (optimizer `9.3 s`) | `1,390` | `8.3` days |
| `64K` | `16` | `57.0 s` | `1,150` | `10.1` days |

- Step time is `19.6 s + 2.33 s x m` (`calculated` from the two runs). `19.6 s` is the fixed part. As `m` grows, the speed limit is about `1,750 tok/s` (`calculated`).
- Layer split over the cards: `6,9,9,9,9,8,8,6`. All `851` weight tensors changed. No GPU fault. Average power `104` to `130 W` for each card.
- Memory: peak `28.7 GiB` of `31.89 GiB` on a card at `m=32`. `m=64` was not run. Set the recompute level of each card by its free VRAM.
- System RAM limit: about `38B` parameters with full `FP32` AdamW (`calculated`). The real Qwen4-35B-A3B has `56.83B` (`36.35B` plus a `20.48B` n-gram table).

**Qwen4-35B-A3B, full-weight training** (complete model with the hyper-connection). `BF16` weights and gradients are on the cards. The optimizer is in system RAM. Each step has `128K` random tokens, at `150 W` for each card.

| Run | `tok/s` | Status |
|---|---:|---|
| Half of the layers on `4` cards, n-gram table frozen | `1,474` | `measured` |
| Half of the layers on `4` cards, n-gram table trained (only the used rows) | `1,485` | `measured` |
| Complete model on `8` cards | about `1,350` | `calculated` from the `4`-card run |

- The `8`-card value is about `8.6` days for `1B` tokens (`calculated`). The measurement is at 3:00 AM EST on Dec 24.
- `5` layers on each card. Peak memory `29.2 GiB` on a card. No GPU fault. Training of the table costs no measurable speed.
- A `4`-card value has only half of the model. Do not compare it with the `8`-card value of the 27B.

- Part of the model only (`1` card): Qwen3.8 `8` of `64` layers `1,561` to `1,936 tok/s`. Qwen4 `5` of `40` layers `2,414 tok/s` with experts in groups (the standard expert loop: `323` on `6` layers).
- `BF16` matmul reaches `80` to `83 TFLOPS` at about `1,250 MHz` (data sheet `183.5`). CPU AdamW does `2.42` and `1.55` billion parameters per second on the two sockets. Card to RAM `8.2 GB/s`, RAM to card `14.4 GB/s`.
- PyTorch SYCL extension (`icpx 2026.2`, `torch 2.15+xpu`): use `C++20`, give each kernel a name, and set `-fsycl-range-rounding=disable`.

### 5.9 Long Context on 2 Cards

The **KV limit** is the KV that fits while all experts stay on the cards. The server log prints it (`KV limit N tokens`). Prompts have `400K` tokens, or `250K` where the row says so. **Fast streams** are separate long prompts at full speed. For Muse it is the number that fits in the KV pool.

| Model, weights | KV | KV limit (tokens) | KLD | Reads the prompt | `1` stream | Fast streams | Total `tok/s` |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen4 `FP8` | `BF16` | `836,800` | `0.0185` | `53.4 s` | `238` | `2` | `352` |
| Qwen4 `FP8` | `int8` | `1,745,088` | `0.0219` (over `0.02`) | `53.7 s` | `241` | `4` | `440` |
| Qwen4 `FP8` | `int8` keys, `int4` values | `2,285,312` | `0.0213` (over) | `53.4 s` | `251` | `5` | `475` |
| Qwen4 `INT8` | `BF16` | `826,624` | `0.0172` | `74.5 s` | `238` | `2` | `317` |
| Qwen4 `INT4` | `BF16` | `1,697,280` | `0.0394` (over) | `50.3 s` | `297` | `4` | `562` |
| Qwen4 `INT4` | `int8` keys, `int4` values | `3,957,120` | `0.0410` (over) | `50.4 s` | `269` | `8` | `698` |
| Muse `W8` | `BF16` | fits `4` prompts | `0.0024` | `381.7 s` | `54` | `4` | not measured |
| Muse `W8` | `int8` | fits `8` prompts | not measured against `BF16` weights | `378.0 s` | `49` | `8` | not measured |
| Qwen3.8 `W8`, `250K` | `BF16` | `276,288` | `0.0044` | `232.8 s` | `60` | `1` | `60` |
| Qwen3.8 `W8` | `int8` | `552,576` | `0.0036` | `399.9 s` | `49` | `1` | `49` |
| Qwen3.8 abliterated `INT4` (GPTQ) | `int8` | `616,128` | `0.0496` (over) | `345.2 s` | `68` | `2` | not measured |

- **Above the KV limit (Qwen4):** the streams take back the pool pages lent to the experts. Then experts come from system RAM. `FP8` with `BF16` KV writes `45 tok/s` at `5` streams, against `475` with `int8` keys and `int4` values. `INT4` with `BF16` KV writes `69` at `6` streams.
- `--kv-pool-tokens 819200` makes the extra streams wait: `315 tok/s` in one run with one document. Grep the log for `lent experts given back` first.
- `INT4` weights fail the limit of `0.02` in all measured cases: Qwen4 normal `0.0394`, Qwen4 abliterated `0.0437`, Qwen3.8 abliterated `0.0501` (worst of the three measurements).
- With `16` streams on one shared prompt: Muse `140` (`BF16` KV) and `145 tok/s` (`int8`), Qwen3.8 `94` (`BF16`), `95` (`int8`) and `105` (abliterated).
- Muse `int8` KV differs from `BF16` KV by a KLD of `0.0021` or less, with the same weights.
- Qwen3.8 is trained for `262,144` tokens. Above that length, only two hidden facts were checked, and all answers had both. The abliterated KLD is against the `BF16` weights of the same abliterated model.
- **`8` cards:** Qwen4 `FP8`, `int8` keys and `int4` values, `16` different `400K` prompts: `1,788 tok/s` total (`112` for each stream), all read in `224 s` (`28,576 tok/s`), facts `16/16`, KLD `0.0213`.

### 5.10 The API Service on `core5`

- Unit `asrock-llm.service` (slice `inference.slice`): an OpenAI-compatible API on port `8000`, tailnet `100.120.145.28:8000`, LAN `192.168.1.51:8000`, and loopback. Calls: `tools/slot_manager/API.md`.
- Models: `qwen4-35b` (`fp8-bf16` default, `fp8-int8`, `fp8-int8-v4`), `muse-1.5` (`w8-bf16`, `w8-int8`), `qwen38-27b` (`w8-bf16`, `w8-int8`, `w8-int8-v4`), `deepseek-v4.1-flash`.
- It now serves one model at a time on cards `0` and `1`. A load waits while another program holds those cards. An idle model unloads after `15` minutes.
- **Key:** `core5:/home/agents/.config/asrock-llm/api.key` (mode `600`). Every call except `GET /health` needs it. Never write the key into a file, a chat or a browser.
- Do not replace or restart the service without its owner (session `core4/1d4da84a`). It runs `build/xenithium-merge/xenithium-server`, a build from before the rename.

---

## 6. Proven Dead Ends, Quality Gates, and Measurement Traps

Read this section before starting any new model or engine port. Every item below cost hours or hard reboots to learn.

### 6.1 Proven Dead Ends (Do Not Re-Try Without New Silicon)

| Dead End | Commit / Session | Exact Measured Result or Proof | Tag |
|---|---|---|---|
| **Lossless Shannon entropy compression of `UD-Q4_K_XL` `MXFP4`** | Session `8466fc03` (`ideas.json` #52) | Measured `H(nib) = 3.889–3.896 / 4.0 b` and `H(E8M0) = 0.815–1.000 / 8.0 b` on `268.95 GiB`. Theoretical ANS floor saves only **`7.60–7.87%`** (`247.8–248.5 GiB`) and **`10.36–10.60%`** with `-0 -> +0` (`240.4–241.1 GiB`). Cannot fit `<= 234 GiB` VRAM. Keep only the `2`-bit E8M0 palette (`5b5e49a9`, `-11.86 GiB` `modeled`, `-2.812 GiB` IQ3 `seen`). | `dead end` (`seen`) |
| **Folded prefill `bcs` copy-engine RS+AG** | `45f26964`, `a027eea6` (`kEnablePrefillCeRsAg`) | `+18%` slower than shader ring (`6.41–7.26` vs `3.83–5.89 us/tok` at `fold 8`) AND triggers instant `PCI SERR` reboots on both fold-32 fused and fold-8 unfused (`iter 14/15`) with `0` prior PCIe AER errors. Permanently retired. | `dead end` (`seen`) |
| **Direct cross-socket GPU P2P shader writes** | Early `glm53`/`ds41` P2P (`card ^ 4`) | Instant AMD Milan NBIO sync-flood hard reboot (`PCI SERR`, `reset reason [0x08000800]`). | `dead end` (`seen`) |
| **`mHC` `33–64`-row 2-set cooperative barrier** | `bde14cc7` (reverted `3437cd25`) | Hung `4/4` `--mtp --slots 16` startups during `64`-row pre-warm. Saved `<= 0.06 ms` TP8-48 / `0 ms` PP2. | `dead end` (`seen`) |
| **`256`-row `> 32`-thread `-doubleGRF` MoE** | `46a82179` (reverted `5b571069`) | `48`/`64`-item barrier WGs exceed `32` threads/Xe2 core under `-doubleGRF`. Silent `703 W` hang with `0` dmesg faults. | `dead end` (`seen`) |
| **Two-queue `wire_q` overlap on shader ring** | `40364063` (exposed `26490560`) | B70 has `1` `ccs` engine. Real overlap is `0%` (`hide = -0.001`, `gpu = 40.6 + 1.00 * wire_busy`). | `dead end` (`seen`) |
| **`PP2 x TP4` `512`-row `16K` cold prefill** | `e25546f9` live Check 1 | `1,888.7 tok/s` (`8.60 s`) vs `TP8` `2,762.5 tok/s` (`5.88 s`). `PromptSkipPlan` leaves `93%` of work on Socket 0. | `dead end` (`seen`) |
| **`XEN_WIRE_HOP1_BF16=1` / `HOP3_INT8=1` default** | `78c03ad8`, `5b5d0464`, `4ffd561c` | Non-lossless rounding, only `-35%` wire bytes, lost all `8` cards at `9` INT8 rows (`85106e70`, capped `<= 8`), and regressed `16K` prefill `-7.6%` (`2,459.5` vs `2,662.5`). Keep `=0` default. | `dead end` (`seen`) |
| **Host DSpark (`XEN_DS_DSPARK_HOST=1`)** | `v6-pass8` (`ideas.json` #71) | `0.7–0.8 tok/s` (`3,640 ms/step`) and spilled `424–701` cold experts on PP2. Permanently retired. | `dead end` (`seen`) |
| **Alternative engines / non-power-of-two GPU swaps** | `ideas.json` #18–20 | `basalt` (CUDA-only), `vLLM-XPU` (`oneCCL` crashes + `dma-buf` GTT sink), `llama.cpp` SYCL (`14.8 tok/s`, `6–8x` slower), `RTX PRO 5000` swap (`1,180` vs `2,136 GB/s` 4x B70), `TP4 + RAM` (`5.1 tok/s`). | `dead end` (`seen` / `modeled`) |
| **`160 W` GPU cap on prefill / `FP8` KV prefill / `MaxReadReq=4096B` / back MCIO port** | `v6p16`, `v6p4`, `task784` | `160 W` regressed prefill (`2,488` vs `2,780` at `150 W`) near wall limit. On IQ3 decode it gave only `+2.3%` (Wave 4). `FP8`/`FP4` KV halved `16K` prefill. `MaxReadReq` gave `0%` delta. Back MCIO port found `0` GPUs across `30` BIOS combos. | `dead end` (`seen`) |
| **More `gate_up` decode variants** | `e5221ba6`, `81b02979`, `0e2865b2`, `bcd4760b`, `9165da0f` | `e5221ba6`: `+4` spill kernels. `81b02979`: `361` against the limit of `353`. `0e2865b2` and `bcd4760b`: `15–43%` slower and too many spills. `9165da0f`: equal hashes, IQ3 `0.6–1.5%` faster, but Q4 `1.5–1.6%` slower. None is in `6500f3eb`. | `dead end` (`seen`) |
| **`55b2852c` prefill change** | Wave 5 | No gain (`4,620` against `4,611 tok/s`). | `dead end` (`seen`) |
| **Hop 1 partials of the next slice in this slice's take** | `39ba18fb` (reverted `99dc7672`) | Slower in all `3` pairs of runs: `3.78` against `3.59 us/tok`. | `dead end` (`seen`) |
| **L1 streaming stores in the `4`-card ring** | `0644bb6a` probe | Two of four cards starve: `83 ms` against `56 ms` for packed `512 B` messages. See 4.3. | `dead end` (`seen`) |
| **`--qsa-prefill-rows 256` (Qwen4, `FP8` weights, `BF16` KV, `2` cards)** | Dec 22 | Adds only `0.9%` to prefill. Not used. | `dead end` (`seen`) |
| **`W8A8` `row` activation scale (Muse-Glimmer)** | Dec 22 | KLD `0.021` to `0.026`, above the `0.02` gate. `group` passes (`0.0024` or less). | `dead end` (`seen`) |
| **Runtime suspend to save idle power** | Dec 22 | A suspended card draws `41 W`. Use ASPM L1 (5.7). | `dead end` (`seen`) |
| **`--prefill-wire fp32` as a test of the card-sum cost** | Dec 22 | It changes only the attention sums, not the MLP sums. The test showed `6%` and hid the real `28%`. | `dead end` (`seen`) |
| **Stage 0 and 1 differ in `moe_and_sum`** | `XEN_PROFILE_STEP=64` | Not a defect: `4.19 ms` for `3` layers on stage 0, `1.33 ms` for `1` layer on stage 1. The time per layer is equal. | `dead end` (`seen`) |

### 6.2 Quality Gates and Quantization Reference Table (`seen`)

Published `1017` evaluations (`unsloth/DeepSeek-V4.1-Flash-1214-GGUF`, `wiki1100` | `long17k`) plus Engram sidecar RMSE:

| Quantization | Total Size | Backbone | `8x B70` VRAM Fit (`250.4 GiB`) | `wiki1100` KLD / Top-1 | `long17k` KLD / Top-1 | Verdict / Tag |
|---|---:|---:|---|---:|---:|---|
| `UD-IQ1_S` | `232.98 GB` | `114.0 GiB` | Fits (`~113 GiB` free) | `0.457` / `82.8%` | `0.364` / `85.1%` | `dead end` (DeepSWE `65.8%` vs `77.0%`, archived) |
| `UD-IQ1_M` | `250.40 GB` | `130.2 GiB` | Fits | `0.314` / `87.1%` | `0.241` / `88.2%` | `seen` (Below quality bar) |
| `UD-IQ2_XXS` | `300.48 GB` | `154.0 GiB` | Fits | `0.203` / `90.5%` | `0.142` / `91.2%` | `seen` (Below quality bar) |
| `UD-Q2_K_XL` | `334.79 GB` | `185.9 GiB` | Fits | `0.138` / `91.5%` | `0.0879` / `93.3%` | `seen` |
| **`UD-IQ3_XXS`** | **`394.74 GB`** | **`217.5 GiB`** | **Fits `100%` (`~9.5 GiB` margin w/ INT8 dense)** | **`0.0625` / `94.6%`** | **`0.043` / `95.1%`** | **`seen` (Real Gold Speed Product)** |
| `UD-IQ3_S` | `423.63 GB` | `244.3 GiB` | Spills `~20–30 GiB` | `0.0316` / `96.0%` | `0.0195` / `96.8%` | `seen` |
| `UD-Q3_K_XL` | `491.21 GB` | `262.9 GiB` | Spills `~36–46 GiB` | `0.0204` / `96.5%` | `0.0114` / `97.4%` | `seen` |
| **`UD-Q4_K_XL`** | **`506.85 GB`** | **`277.4 GiB`** | **Spills `~50–60 GiB` (Native `MXFP4` + `Q8_0` dense)** | **`0.0090` / `98.2%`** | **`0.00446` / `98.5%`** | **`seen` (Real Gold Quality Product, `< 0.025` gate)** |
| `Q8_0` / `UD-Q8_K_XL` | `514.5` / `508.4 GB` | `284.6 GiB` | Spills | `0.00476` / `98.5%` | `0.00281` / `98.7%` | `seen` (Reference, `87.68%` 6-task avg) |

- **Engram sidecar RMSE (`seen`):** `IQ4_NL` (`110.6 GB`, RMSE `0.0762`), `Q5_K` (`135.2 GB`, `0.0356`), `Q6_K` (`161.3 GB`, `0.0172`), `Q8_0` (`208.9 GB`, `0.0055`), **`MXFP8`** (`202.8 GB` / `188.83 GiB`, **`0.0000` RMSE**, `100%` lossless).
- **Opt-in Stage 2 KLD controls (`43601641`, `b9013d0c`, `6488c3df`):** `XEN_MOE_SPEC_BUDGET`, `XEN_MOE_ASET_TOPP`, `XEN_MOE_HOBBIT`, and `XEN_MOE_HOBBIT_THRESH` stay strictly default `0`. `eval_kld.py` enforces mean decode KLD `< 0.025` nats. Upcoming `Qwen4-35B` and `Ember 1.1` blueprints enforce `< 0.020` KLD from native (`modeled`).

### 6.3 Measurement Traps Catalog (Read Before Trusting Any Benchmark Number!)

1. **`overlap_decode_tps` stagger inflation (`sync_b16_probe_v2.py`, `seen`):**
   - `overlap_decode_tps = sum(comp_i - 1) / (max(t_end) - max(t_first))` sums ALL tokens from all `16` streams (including tokens emitted before the last stream started). Its denominator then shrinks to only the narrow overlap window.
   - On `771d5208` `PP2 d2` (`spread = 11.763 s`, overlap `1.83 s`), `overlap_decode_tps` read **`525.25 tok/s`**, while `agg_decode_tps` was `369.13` and honest `all_tokens / (last_end - first_ttft)` was **`209.7 tok/s`** (`seen`). On `529753fe` `PP2 d2` `256`-tok (`spread = 4.266 s`), `overlap_decode_tps` read `626.05` vs `515.05` `agg_decode_tps` (`seen`).
   - **Rule:** Run `sync_b16_probe_v2.py` with `run_paired_prewarm` (`16/16` prefix hit), `--distinct-prompts`, and `--max-tokens 512`. Report **`windowed_steady_tok_s`** (exact SSE events inside `[max(t_first), min(t_end)]`), **`agg_decode_tps`**, **`avg_ttft_s`**, **`t_first_spread_s`**, and **`1 Hz` CPU + GPU total watts**.
2. **`csa_idx` `10 ms` `[KPROF]` artifact and `[KPROF]` distortions (`seen`):**
   - `[KPROF]` jumped `csa_idx` from `0.53 ms` (`R=7`) to **`10.41 ms`** (`R=8`), while real `StepGraph` `graph_wall` rose linearly by only `+2.06 ms` (`26.57 -> 28.63 ms`, `seen`).
   - Cause: `[KPROF]` turns off `StepGraph` replay (`model.cpp:2004,2132`), submits cards `0..7` serially, and times only card `0`. Card `0`'s `csa_index` `take` then spins waiting on cards `1..3` (`~10 ms` shifted out of `host_other`).
   - `[KPROF]` also turns off `PairedIqK` and shared-quant MoE fusion (`moe.cpp:4652-4655`), and at `R >= 16` `e.combine`/`e.reduce` time only the final `ce_ag_take_slice` (`2.1–7.9 ms`), dumping `~85 ms` of wire into `moe` and `~85 ms` into `host_other` (`seen`).
3. **`10/693` pre-existing IQ3 1-row vs grouped int8 rounding diffs (`seen`):**
   - `xenithium-test-moe-iq-ds --bench-decode-tp8 iq3` fails `10/693` checks (`NMSE 2.35e-9..8.96e-9`, `max_abs_err 0.178–0.221` at `R >= 24`, dropping to `8/693` on `3148b7b9`) identically across `630e713c`, `deb9fad7`, and `1ec32de7`, with **`13/13` identical output hashes** (`seen`). The reference is the `1`-row int8 path, not FP32, and isolated int8 activation tie-rounding causes quantized `1x`/`2x`/`3x` diffs. Capture exit code explicitly so `set -e` scripts do not abort falsely.
4. **Bare `TP8` `B=16` FP non-determinism (`seen`):**
   - Running identical `e25546f9` twice with the same seed matched only `1/16` full greedy strings (`char0_diffs = 0`, diverging at chars `88–491` from FP reduction order, `seen`). Never use full-string greedy diff across runs as a lossless gate. Check token-1 parity (`771d5208`: `64/64 = 100%`, `seen`) and bit-exact unit hashes (`13/13` `seen`).
5. **Dashboard `server.py` `version_key()` sort bug and parser traps (`seen`):**
   - `/srv/data/asrock-llm/dashboard/server.py:165-169` returns `(7, ...)` for early folders `task789-deepseek-iq3-p1` and `task789-deepseek-q4-native` while `v6p6..v6p22` return `(6, ...)`, sorting old bring-up folders AFTER `v6p22`. Unapplied 5-line patch at `/srv/data/asrock-llm/results/task789-deepseek-v6p20/stage0/patch_server_version_sort.diff` changes `(7, ...)` to `(6, "0-" + ...)`.
   - Three additional `server.py` bugs (`seen`):
     - `idea_counts` omits `archived` (`13`) and `done` (`2`), summing `139` vs `"all": 154`.
     - `parse_benchmark_json()` reads `steady_decode_tps` (`overlap_decode_tps`) instead of `windowed_steady_tok_s`.
     - `scan_local_results()` double-ingests `fasttrack/raw/` and `live/raw/`, while `find_log_records_for_version()` misses nested `fasttrack/logs/` and `live/logs/`.
   - Also fix `run_wave2a_v6p23.sh:707`, which prints `d.get('steady_window_tps')` instead of `windowed_steady_tok_s` (`seen`).
6. **Additional quick traps (`seen`):**
   - Use `--max-tokens 64` for coherence checks (`16` or `32` triggers `too_short` false fails).
   - Never pass `XEN_IQ_ROWS=dp4a` (throws at `moe_iq.cpp:1093`).
   - Always match exact batch/spec settings when comparing spilled CPU MoE overhead (`+8.21 ms` bare vs `+69.09 ms` DSpark K3, not mixed `+90 ms`).
   - Account for cold NVMe `188.83 GiB` Engram prewarm (`148.41 s` cold vs `1.08 s` page-cache warm, `seen`) by setting server startup timeouts to `>= 360 s`.
7. **Traps of Waves 3 to 8 (`seen`):**
   - **Greedy text is not a lossless check.** Two cold runs of the same prompt split at token `27`. The largest logprob change was `0.46` for the first token and `1.88` in the top `5`. Use unit hashes. A small error in the warm path is not excluded.
   - **Clock restart in the step profile:** A card's clock count can restart. Then the profile shows parts of `0.00 ms` and clocks near `1e10 GHz`. `2` of `7` IQ3 lines and `2` of `8` Q4 lines of Wave 6b are not usable. `5e753e4f` fixes the profile.
   - **Q4 hit rate:** Read the "all requests" value, not the "in this window" value.
   - **`prefill_tok_s` counts cached tokens.** A warm run printed `9,051`. Use the TTFT for warm prompts.
   - **Fault filters gave false stops.** Old devcoredump lines, OOM kills and crashes of other sessions matched the filter. Match the test's own PID and start time.
8. **Operation traps (Dec 22, `seen`):**
   - A Level Zero process opens all `8` cards without `ZE_AFFINITY_MASK`. Headless Chrome also does this.
   - A GPU server that you start inside a session turn stops when the turn ends. Then the card reports memory faults. Start it as a detached job.
   - Count faults with `journalctl -k`, not `dmesg`. Old lines fall out of `dmesg`.

---

## 7. Living Appendix: Open Work, Readiness and Update Template

### 7.1 Open Work (Dec 22, 2026, 3:45 PM EST)

`core5` stopped its answers at 2:23:50 PM EST, during the IQ3 `PP2 d3` profile run of Wave 8. The cause is not known. Its wired port `enp34s0f0` lost its carrier earlier, at 1:27 PM EST.

**When `core5` is back:**
1. Start no GPU test before Benchmark reports that its records are safe.
2. Copy the Wave 8 JSON files and server logs to `core4`.
3. Check the `8x 150 W` and `2x 200 W` caps, and set the xGMI x16 lock again.
4. Restore the source folder from `6500f3eb` (detached HEAD) to `e459a226`.

| Open item | State | Next step |
|---|---|---|
| Q4 on `6500f3eb` (Wave 8, Part 4) | Not started | Run `PP2 d2` with the recipe of 5.4 |
| IQ3 step profile and health checks of Wave 8 | Stopped by the outage | Run them again |
| `c3b86889` (`origin/v6-pass28-tp4-lowrows`) | Static review passed. Not compiled, not in `6500f3eb` | Compile it, then run the wire test and `B=1` decode |
| `7a209f1f` | In `6500f3eb`. Its profile is still on `core5` | Compare `dense` with `207.9 ms` |
| Hang with two queues and the gather off (`fec594ec`) | `2` of `2`, cause not known | Keep one queue |
| VRAM bandwidth share of decode MoE | Two estimates, `43%` and `90%` (`modeled`) | Log the unique experts of full steps |
| `kIq3Layers` in the MoE bench | Wrong layer types | Use the table in 5.2 |
| Muse MLP double read fix (`d57cc713`) | In the merge, not measured alone | Measure `8` and `16` streams |
| Faster `BF16` / `INT8` matmul body | Bench only | Put it in the engine, then check KLD |
| Idle power with ASPM L1 | Speed check passed. The low state does not hold, so it is not installed | Find why the cards wake after an unload |
| Training, Qwen4-35B-A3B | The `8`-card value is `calculated` | Measure it at 3:00 AM EST on Dec 24 |

### 7.2 Handoff Notes for Upcoming `Qwen4-35B-A3B` and `Ember 1.1` Sessions

- **Staged weights on `asrock-gpu:/home/agents/asrock-llm/models/` (`~206 GB`, `8/8 PASS`, `seen`):**
  - `Qwen4-35B-A3B`: `INT4` (`Qwen4-35B-A3B-model-rtn-INT4`, `42–44 GB`, not `NVFP4`), `FP8` (`57 GB`), `DFlash2` (`0.8 GB`). Desktop baselines: `140.2 tok/s` int4 bare / `201.1 tok/s` with `DFlash2` (`seen`).
  - `Qwen3.8-27B`: `NVFP4` (`21 GB`), `FP8` (`29 GB`), `dspine` (`3.8 GB`).
  - `Muse-Glimmer-1.5-30B`: `NVFP4` (`17 GB`), `FP8` (`33 GB`). Note: literal `Ember 1.1` weights were not present on `desktop` (`seen`).
- Both models now run on `core5`. See 5.7 to 5.10.

- **Immediate reuse checklist for Tasks `884` (`Qwen4-35B`) and `885` (`Ember 1.1`):**
  1. Fit the full model on one socket (`DP2 x TP4`, `DP4 x TP2`, or `DP8`) whenever `125 GiB`/socket allows it. That drops cross-socket Hop 3 traffic to `0` (`0` `PCI SERR` risk, `~15–20 us` TP4 barriers, `seen`).
  2. Reuse the MXFP4/NVFP4 dword bit-math (`1ec32de7`, `799fc3fa`), `256 B` L2-cached gate loads (`3148b7b9`), and `20`-item paired gate WGs (`deb9fad7`). Also enforce the `<= 32` XL WG rule (`5b571069`), `0` new `128`-GRF spills, and `sync_b16_probe_v2.py` `windowed_steady_tok_s` from day one.
  3. Enforce the strict `< 0.02` KLD quality gate against native weights before tuning throughput.

### 7.3 How Future Sessions Update This Playbook

When a future session proves a new optimization, hardware rule, bug fix, or dead end on `8x B70 + Dual-EPYC`, update BOTH copies identically. Edit `docs/8xb70-dual-epyc-playbook.md` and `/srv/data/asrock-llm/PLAYBOOK_8xB70_DUAL_EPYC.md` using this template:

```markdown
### [Date EST] [Short Title] — [Branch / Exact 8-char SHA]
- **Category:** [Hardware | Xe2/icpx Rule | Wire Law | Kernel Opt | Scheduler | Measurement Trap | Dead End]
- **Problem / Bottleneck:** [One sentence with baseline metric tagged `seen` or `modeled`.]
- **Change / Mechanism:** [Exact file, function, env flag, or hardware command.]
- **Measured Outcome:** [Exact before -> after numbers, watts, GPU/wire fault counts, and spill delta tagged `seen`, `modeled`, or `dead end`.]
- **Transferability:** [Applies to all Xe2 / dual-socket Milan engines, or model-specific.]
```

**Update rules:**
1. Keep prose in STE-flavored ASD-STE100 style: active voice, zero semicolons, sentences `<= 25` words, consistent verbs (`check`, `remove`, `start`, `stop`, `show`, `use`, `fix`, `send`, `get`, `change`).
2. Tag every number as `seen`, `modeled`, or `dead end`. Never promote a `modeled` target to `seen`.
3. Run `/srv/coordinator/data/skills/.claude/skills/asd-ste100/scripts/ste-lint.py docs/8xb70-dual-epyc-playbook.md` and fix all hard violations before committing.
4. Keep `docs/8xb70-dual-epyc-playbook.md` and `/srv/data/asrock-llm/PLAYBOOK_8xB70_DUAL_EPYC.md` byte-for-byte identical (`sha256sum` match).
