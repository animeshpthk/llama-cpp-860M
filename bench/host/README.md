# Host configuration for reproducible benchmarking

Benchmark rows are only comparable if the machine is in the same power state.
This directory holds the host-side configuration (TuneD profile) that the
published numbers assume, so it can be reproduced instead of remembered.

## gpu-first: 65 W package, CPU capped so the GPU keeps the headroom

On this APU the CPU and GPU share one package power budget. Measured
2026-12-13 (details in `../docs/HARDWARE-gfx1152.md`):

| config | GPU clock under 8 CPU spinners | package | `pp2048@16K` | `tg128@16K` |
|---|---:|---:|---:|---:|
| `balanced` (30 W) | 600 MHz | 30 W | 258.5 | 15.95 |
| `performance` (65 W) | 2.33 GHz | 62 W | 278.0 | 15.82 |
| `performance` + CPU 2.0 GHz | 2.64 GHz | 38 W | 281.8 | 15.70 |
| **`gpu-first`: 65 W + CPU 3.5 GHz** | **2.71 GHz** | **50 W** | **283.3 / 281.8** | **15.7** |

The 3.5 GHz cap is the chosen point: it keeps the GPU at 2.71 GHz under a fully
loaded CPU (boost-off was 2.64 GHz) while leaving the package at 50 W of the
65 W ceiling, and it gives the CPU back its boost for non-GPU work. Decode sits
at 15.7 t/s against 15.95 on `balanced`; that 1.6 % is inside the session noise
(three runs: 15.68, 15.71, 15.47) and is not worth tuning until decode speed
itself is the goal.

The profile keeps the ceiling at `performance` (65 W), allows CPU boost up to
3.5 GHz and uses `powersave` + `balance_power` so an idle CPU does not hold
power the GPU could use.

### Install (root)

Custom profiles live in `/etc/tuned/profiles/<name>/` (TuneD's `consts.py`; a
copy into `/etc/tuned/` is not scanned and `tuned-adm profile` says "doesn't
exist").

```bash
run0 mkdir -p /etc/tuned/profiles
# run from repo root
run0 cp -r bench/host/gpu-first /etc/tuned/profiles/
run0 chmod -R a+rX /etc/tuned/profiles/gpu-first
run0 sed -i 's/^balanced=balanced$/balanced=gpu-first/' /etc/tuned/ppd.conf
run0 tuned-adm profile gpu-first    # direct; then reload the daemon for PPD
run0 systemctl restart tuned-ppd
```

`/etc/tuned/ppd.conf` maps the three PPD profiles onto TuneD profiles; replacing
only the `balanced` line keeps `power-saver` and `performance` as they were.

Verified 2026-12-13: with PPD on `balanced`, `tuned-adm active` reports
`gpu-first`, `platform_profile` is `performance`, `boost=1`, every policy is
`epp=balance_power`, `gov=powersave`, `max=3500000`. tuned-ppd caches
`ppd.conf` at start, so a restart is required after editing the mapping.
PPD itself has exactly three profiles, so a fourth one is not exposed - this is
why `balanced` becomes the GPU-first profile rather than a new entry.

Verify with `cat /sys/firmware/acpi/platform_profile` (`performance`),
`cat /sys/devices/system/cpu/cpufreq/boost` (`1`) and
`cat /sys/devices/system/cpu/cpufreq/policy0/scaling_max_freq` (`3500000`).

### Uninstall

```bash
run0 sed -i 's/^balanced=gpu-first$/balanced=balanced/' /etc/tuned/ppd.conf
run0 rm -rf /etc/tuned/profiles/gpu-first
run0 tuned-adm profile balanced   # or your previous profile
```

### Without TuneD

`../tools/gpu_first.py` applies and reverts the same settings by hand
(`--cpu-max 3.5`), which is what a benchmark run should use when the daemon is
not in a known state:

```bash
run0 ./bench/tools/gpu_first.py --cpu-max 3.5
run0 ./bench/tools/gpu_first.py --revert
```
