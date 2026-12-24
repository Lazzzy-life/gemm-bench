# FP16 GEMM benchmark (cuBLAS via PyTorch). Used for nv-uefi-unlocker A/B.
# The unlock targets the FP16/BF16/TF32 tensor path with FP32 accumulation,
# so the primary number is FP16 with allow_fp16_reduced_precision_reduction=False.
# The reduced-precision (FP16 accumulation) path is recorded as a control.
#
# Clocks and power are sampled with NVML while the timed iterations run.
# A time-based warmup (default 2 s) lets the GPU settle at its boost clock and
# power limit before timing, so short inter-boot runs are comparable.
import argparse
import json
import statistics
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import torch
import pynvml


def tflops_of(n: int, seconds: float) -> float:
    return (2.0 * n * n * n) / seconds / 1e12


def nvidia_smi_query(fields: str):
    try:
        out = subprocess.run(
            ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=15,
        )
        if out.returncode == 0:
            return [x.strip() for x in out.stdout.strip().splitlines()]
    except Exception:
        pass
    return []


class GpuSampler(threading.Thread):
    def __init__(self, handle, interval=0.02):
        super().__init__(daemon=True)
        self.handle = handle
        self.interval = interval
        self.stop = threading.Event()
        self.samples = []

    def run(self):
        while not self.stop.is_set():
            try:
                power_w = pynvml.nvmlDeviceGetPowerUsage(self.handle) / 1000.0
                sm_mhz = pynvml.nvmlDeviceGetClockInfo(self.handle, pynvml.NVML_CLOCK_SM)
                mem_mhz = pynvml.nvmlDeviceGetClockInfo(self.handle, pynvml.NVML_CLOCK_MEM)
                temp_c = pynvml.nvmlDeviceGetTemperature(self.handle, pynvml.NVML_TEMPERATURE_GPU)
                pstate = pynvml.nvmlDeviceGetPerformanceState(self.handle)
                self.samples.append({
                    "power_w": power_w,
                    "sm_mhz": sm_mhz,
                    "mem_mhz": mem_mhz,
                    "temp_c": temp_c,
                    "pstate": str(pstate),
                })
            except Exception:
                pass
            time.sleep(self.interval)


def summarize(samples):
    if not samples:
        return {}
    def avg(key):
        return round(statistics.mean(s["power_w"] if key == "power_w" else s["sm_mhz"] if key == "sm_mhz" else s["temp_c"] for s in samples), 2)
    pstates = sorted({s["pstate"] for s in samples})
    return {
        "samples": len(samples),
        "power_avg_w": round(statistics.mean(s["power_w"] for s in samples), 2),
        "power_max_w": round(max(s["power_w"] for s in samples), 2),
        "sm_clock_avg_mhz": round(statistics.mean(s["sm_mhz"] for s in samples), 1),
        "sm_clock_max_mhz": max(s["sm_mhz"] for s in samples),
        "mem_clock_avg_mhz": round(statistics.mean(s["mem_mhz"] for s in samples), 1),
        "temp_max_c": max(s["temp_c"] for s in samples),
        "pstates": pstates,
    }


def run_case(n: int, fp32_accum: bool, warmup_seconds: float, iters: int, handle):
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = not fp32_accum
    a = torch.randn((n, n), device="cuda", dtype=torch.float16)
    b = torch.randn((n, n), device="cuda", dtype=torch.float16)

    # time-based warmup: lets the GPU settle at boost clock and its power limit
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < warmup_seconds:
        c = torch.matmul(a, b)
    torch.cuda.synchronize()

    sampler = GpuSampler(handle)
    sampler.start()
    time.sleep(0.1)

    samples_ms = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        c = torch.matmul(a, b)
        end.record()
        torch.cuda.synchronize()
        samples_ms.append(start.elapsed_time(end))

    time.sleep(0.1)
    sampler.stop.set()
    sampler.join(timeout=1.0)

    del a, b, c
    torch.cuda.empty_cache()

    tf = [tflops_of(n, ms / 1000.0) for ms in samples_ms]
    return {
        "n": n,
        "fp32_accum": fp32_accum,
        "samples_ms": [round(x, 4) for x in samples_ms],
        "median_ms": round(statistics.median(samples_ms), 4),
        "min_ms": round(min(samples_ms), 4),
        "max_ms": round(max(samples_ms), 4),
        "median_tflops": round(statistics.median(tf), 3),
        "min_tflops": round(min(tf), 3),
        "max_tflops": round(max(tf), 3),
        "n_samples": len(samples_ms),
        "gpu": summarize(sampler.samples),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True, help="stock | unlocked")
    ap.add_argument("--sizes", default="4096,8192")
    ap.add_argument("--warmup-seconds", type=float, default=2.0)
    ap.add_argument("--iters", type=int, default=50)
    args = ap.parse_args()

    if not torch.cuda.is_available():
        print("CUDA is not available", file=sys.stderr)
        sys.exit(2)

    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(0)

    sizes = [int(x) for x in args.sizes.split(",")]
    props = torch.cuda.get_device_properties(0)
    result = {
        "label": args.label,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(0),
        "driver": nvidia_smi_query("driver_version"),
        "power_limit_w": nvidia_smi_query("power.limit"),
        "sm_count": props.multi_processor_count,
        "warmup_seconds": args.warmup_seconds,
        "cases": [],
    }

    print(f"torch={torch.__version__} cuda={torch.version.cuda} device={result['device']}")
    print(f"driver={result['driver']} power_limit={result['power_limit_w']} SMs={props.multi_processor_count}")
    print(f"FP16 GEMM, N in {sizes}, warmup={args.warmup_seconds}s, iters={args.iters}")
    print(f"{'config':<22}{'N':>7}{'median ms':>12}{'median TFLOPS':>16}{'SM MHz':>10}{'power W':>10}")
    print("-" * 77)

    for fp32_accum in (True, False):
        name = "fp16_fp32_accum" if fp32_accum else "fp16_accum_default"
        for n in sizes:
            r = run_case(n, fp32_accum, args.warmup_seconds, args.iters, handle)
            r["config"] = name
            result["cases"].append(r)
            g = r["gpu"]
            print(f"{name:<22}{n:>7}{r['median_ms']:>12.3f}{r['median_tflops']:>16.2f}"
                  f"{g.get('sm_clock_avg_mhz', 0):>10.0f}{g.get('power_avg_w', 0):>10.1f}")

    pynvml.nvmlShutdown()

    outdir = Path(__file__).resolve().parent / "results"
    outdir.mkdir(parents=True, exist_ok=True)
    outfile = outdir / f"{args.label}.json"
    outfile.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nsaved {outfile}")


if __name__ == "__main__":
    main()
