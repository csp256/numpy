from __future__ import annotations

import argparse
import gc
import json
import math
import os
import platform
import random
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PYTHON = REPO / ".venv" / "bin" / "python"
DEFAULT_BASELINE_SITE = Path("/tmp/numpy-baseline-c-site")
DEFAULT_OUTPUT = REPO / "MASK_ENTROPY_PERF.md"

SEED = 20260413
WARMUP = 3
REPEATS = 7
BINARY_LOGICAL_N = 2_000_000
REDUCE_LOGICAL_N = 4_000_000
MASK_TRUE_FRACTION = 0.5
TARGET_OLD_MS = 10.0
CALIBRATION_WARMUP = 1
CALIBRATION_REPEATS = 3
LOGICAL_N_GRANULARITY = 1024
MAX_REDUCE_WORKING_SET_BYTES = 512 * 1024 * 1024
MAX_BINARY_WORKING_SET_BYTES = 1024 * 1024 * 1024
LOW_ENTROPY_BLOCK = 8192


@dataclass(frozen=True)
class BenchCase:
    kind: str
    op: str
    dtype_name: str
    actual_dtype: str
    direction: str
    contiguous: bool
    step: int
    mask_pattern: str
    logical_elements: int
    mask_true_fraction: float
    old_ms: float
    new_ms: float

    @property
    def speedup(self) -> float:
        return self.old_ms / self.new_ms


def bench(fn):
    return bench_samples(fn, warmup=WARMUP, repeats=REPEATS)


def bench_samples(fn, *, warmup: int, repeats: int):
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        t1 = time.perf_counter()
        samples.append((t1 - t0) * 1000.0)
    return statistics.median(samples)


def round_logical_n(value: float) -> int:
    rounded = int(math.ceil(value / LOGICAL_N_GRANULARITY) * LOGICAL_N_GRANULARITY)
    return max(LOGICAL_N_GRANULARITY, rounded)


def calibrate_logical_n(fn, initial_logical_n: int) -> int:
    sample_ms = bench_samples(
        fn, warmup=CALIBRATION_WARMUP, repeats=CALIBRATION_REPEATS
    )
    if sample_ms <= 0:
        return initial_logical_n
    scale = TARGET_OLD_MS / sample_ms
    return round_logical_n(initial_logical_n * scale)


def cap_logical_n(value: int, max_value: int) -> int:
    return max(LOGICAL_N_GRANULARITY, min(value, max_value))


def max_reduce_logical_n(itemsize: int, stride_mag: int) -> int:
    bytes_per_logical = stride_mag * itemsize + stride_mag
    return max(1, MAX_REDUCE_WORKING_SET_BYTES // bytes_per_logical)


def max_binary_logical_n(itemsize: int, stride_mag: int) -> int:
    bytes_per_logical = stride_mag * itemsize * 3 + stride_mag
    return max(1, MAX_BINARY_WORKING_SET_BYTES // bytes_per_logical)


def dtype_initial(np, op_name, dtype):
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        return dtype.type(info.min if op_name == "maximum" else info.max)
    return dtype.type(-np.inf if op_name == "maximum" else np.inf)


def stable_seed(label: str) -> int:
    acc = SEED
    for i, byte in enumerate(label.encode("utf-8"), start=1):
        acc = (acc + i * byte) & 0xFFFFFFFFFFFFFFFF
    return acc


PAIR_ORDER_SEED = stable_seed("mask-entropy-order")


def make_values(np, rng, dtype, size):
    scalar_type = np.dtype(dtype).type
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        return rng.integers(
            low=info.min, high=info.max, size=size, endpoint=True, dtype=dtype
        )

    arr = rng.normal(size=size).astype(dtype)
    if size >= 8:
        arr[0] = scalar_type(0.0)
        arr[1] = scalar_type(-0.0)
        arr[2] = scalar_type("nan")
        arr[3] = scalar_type(1.0)
        arr[4] = scalar_type("nan")
        arr[5] = scalar_type("nan")
        arr[6] = scalar_type("inf")
        arr[7] = scalar_type("-inf")
    return arr


def sentinel_for_masked_binary(np, dtype):
    if np.issubdtype(dtype, np.integer):
        return dtype.type(0)
    return dtype.type(0.0)


def view_for_step(base, step):
    return base[::step]


def make_mask(np, rng, size, *, pattern: str):
    if pattern == "high_entropy":
        return rng.random(size) < MASK_TRUE_FRACTION
    if pattern == "low_entropy":
        mask = np.zeros(size, dtype=np.bool_)
        true_count = int(round(size * MASK_TRUE_FRACTION))
        cursor = 0
        value = True
        remaining_true = true_count
        remaining_false = size - true_count
        while cursor < size:
            if value:
                run = min(LOW_ENTROPY_BLOCK, remaining_true)
                if run > 0:
                    mask[cursor : cursor + run] = True
                    cursor += run
                    remaining_true -= run
                value = False
            else:
                run = min(LOW_ENTROPY_BLOCK, remaining_false)
                cursor += run
                remaining_false -= run
                value = True
            if run == 0:
                value = not value
        return mask
    raise ValueError(pattern)


def case_key(kind, op_name, dtype_name, direction_name, contiguous, mask_pattern):
    return "|".join(
        [
            kind,
            op_name,
            dtype_name,
            direction_name,
            "contig" if contiguous else "strided",
            mask_pattern,
        ]
    )


def add_case(results, **kwargs):
    key = case_key(
        kwargs["kind"],
        kwargs["op"],
        kwargs["dtype_name"],
        kwargs["direction"],
        kwargs["contiguous"],
        kwargs["mask_pattern"],
    )
    results[key] = kwargs


def iter_case_specs(np):
    ops = [("maximum", np.maximum), ("minimum", np.minimum)]
    dtypes = [
        np.int8,
        np.uint8,
        np.int16,
        np.uint16,
        np.int32,
        np.uint32,
        np.int64,
        np.uint64,
        np.intp,
        np.uintp,
        np.float32,
        np.float64,
        np.longdouble,
    ]
    directions = [("forward", 1), ("reverse", -1)]
    contiguities = [(True, 1), (False, 2)]
    mask_patterns = ["low_entropy", "high_entropy"]

    for dtype in dtypes:
        dtype_name = np.dtype(dtype).name
        actual_dtype = np.empty(0, dtype=dtype).dtype.name
        for op_name, func in ops:
            for direction_name, direction_sign in directions:
                for contiguous, stride_mag in contiguities:
                    step = direction_sign * stride_mag
                    for mask_pattern in mask_patterns:
                        yield {
                            "kind": "reduce",
                            "key": case_key(
                                "reduce",
                                op_name,
                                dtype_name,
                                direction_name,
                                contiguous,
                                mask_pattern,
                            ),
                            "op": op_name,
                            "func": func,
                            "dtype": dtype,
                            "dtype_name": dtype_name,
                            "actual_dtype": actual_dtype,
                            "direction": direction_name,
                            "contiguous": contiguous,
                            "step": step,
                            "stride_mag": stride_mag,
                            "mask_pattern": mask_pattern,
                        }
                    for mask_pattern in mask_patterns:
                        yield {
                            "kind": "binary",
                            "key": case_key(
                                "binary",
                                op_name,
                                dtype_name,
                                direction_name,
                                contiguous,
                                mask_pattern,
                            ),
                            "op": op_name,
                            "func": func,
                            "dtype": dtype,
                            "dtype_name": dtype_name,
                            "actual_dtype": actual_dtype,
                            "direction": direction_name,
                            "contiguous": contiguous,
                            "step": step,
                            "stride_mag": stride_mag,
                            "mask_pattern": mask_pattern,
                        }


def row_sort_key(row: BenchCase):
    return (
        0 if row.kind == "binary" else 1,
        row.op,
        row.dtype_name,
        0 if row.direction == "forward" else 1,
        0 if row.contiguous else 1,
        row.mask_pattern,
    )


def collect(
    size_config: dict[str, int] | None = None,
    calibrate_sizes: bool = False,
    only_keys: set[str] | None = None,
):
    import numpy as np

    results = {
        "__meta__": {
            "numpy_file": np.__file__,
            "numpy_version": np.__version__,
            "python": sys.version.split()[0],
            "machine": platform.machine(),
            "system": platform.system(),
            "warmup": WARMUP,
            "repeats": REPEATS,
            "binary_logical_n_initial": BINARY_LOGICAL_N,
            "reduce_logical_n_initial": REDUCE_LOGICAL_N,
            "mask_true_fraction": MASK_TRUE_FRACTION,
            "low_entropy_block": LOW_ENTROPY_BLOCK,
            "seed": SEED,
            "target_old_ms": TARGET_OLD_MS,
            "calibration_warmup": CALIBRATION_WARMUP,
            "calibration_repeats": CALIBRATION_REPEATS,
        }
    }

    for spec in iter_case_specs(np):
        key = spec["key"]
        if only_keys is not None and key not in only_keys:
            continue

        dtype = spec["dtype"]
        stride_mag = spec["stride_mag"]
        step = spec["step"]
        func = spec["func"]
        op_name = spec["op"]
        dtype_obj = np.dtype(dtype)
        mask_pattern = spec["mask_pattern"]

        if spec["kind"] == "reduce":
            max_n = max_reduce_logical_n(dtype_obj.itemsize, stride_mag)
            logical_n = (
                size_config[key] if size_config is not None else REDUCE_LOGICAL_N
            )
            if calibrate_sizes:
                logical_n = cap_logical_n(REDUCE_LOGICAL_N, max_n)

            rng = np.random.default_rng(stable_seed(key))
            base = make_values(np, rng, dtype, logical_n * stride_mag)
            arr = view_for_step(base, step)
            mask_base = make_mask(np, rng, logical_n * stride_mag, pattern=mask_pattern)
            mask = view_for_step(mask_base, step)
            mask[0] = True
            initial = dtype_initial(np, op_name, dtype_obj)
            fn = lambda f=func, a=arr, m=mask, init=initial: f.reduce(
                a, where=m, initial=init
            )

            if calibrate_sizes:
                logical_n = cap_logical_n(
                    calibrate_logical_n(fn, REDUCE_LOGICAL_N), max_n
                )
                rng = np.random.default_rng(stable_seed(key))
                base = make_values(np, rng, dtype, logical_n * stride_mag)
                arr = view_for_step(base, step)
                mask_base = make_mask(
                    np, rng, logical_n * stride_mag, pattern=mask_pattern
                )
                mask = view_for_step(mask_base, step)
                mask[0] = True
                fn = lambda f=func, a=arr, m=mask, init=initial: f.reduce(
                    a, where=m, initial=init
                )

            add_case(
                results,
                kind="reduce",
                op=op_name,
                dtype_name=spec["dtype_name"],
                actual_dtype=spec["actual_dtype"],
                direction=spec["direction"],
                contiguous=spec["contiguous"],
                step=step,
                mask_pattern=mask_pattern,
                logical_elements=logical_n,
                mask_true_fraction=float(mask.mean()),
                ms=bench(fn),
            )
            del fn, mask, mask_base, arr, base, rng
        else:
            max_n = max_binary_logical_n(dtype_obj.itemsize, stride_mag)
            logical_n = (
                size_config[key] if size_config is not None else BINARY_LOGICAL_N
            )
            if calibrate_sizes:
                logical_n = cap_logical_n(BINARY_LOGICAL_N, max_n)

            rng = np.random.default_rng(stable_seed(key))
            base_size = logical_n * stride_mag
            lhs_base = make_values(np, rng, dtype, base_size)
            rhs_base = make_values(np, rng, dtype, base_size)
            lhs = view_for_step(lhs_base, step)
            rhs = view_for_step(rhs_base, step)
            out_base = np.empty(base_size, dtype=dtype)
            out = view_for_step(out_base, step)
            mask_base = make_mask(np, rng, base_size, pattern=mask_pattern)
            mask = view_for_step(mask_base, step)
            mask[0] = True
            sentinel = sentinel_for_masked_binary(np, dtype_obj)
            out.fill(sentinel)
            fn = lambda f=func, a=lhs, b=rhs, o=out, m=mask: f(a, b, out=o, where=m)

            if calibrate_sizes:
                logical_n = cap_logical_n(
                    calibrate_logical_n(fn, BINARY_LOGICAL_N), max_n
                )
                rng = np.random.default_rng(stable_seed(key))
                base_size = logical_n * stride_mag
                lhs_base = make_values(np, rng, dtype, base_size)
                rhs_base = make_values(np, rng, dtype, base_size)
                lhs = view_for_step(lhs_base, step)
                rhs = view_for_step(rhs_base, step)
                out_base = np.empty(base_size, dtype=dtype)
                out = view_for_step(out_base, step)
                mask_base = make_mask(np, rng, base_size, pattern=mask_pattern)
                mask = view_for_step(mask_base, step)
                mask[0] = True
                out.fill(sentinel)
                fn = lambda f=func, a=lhs, b=rhs, o=out, m=mask: f(a, b, out=o, where=m)

            add_case(
                results,
                kind="binary",
                op=op_name,
                dtype_name=spec["dtype_name"],
                actual_dtype=spec["actual_dtype"],
                direction=spec["direction"],
                contiguous=spec["contiguous"],
                step=step,
                mask_pattern=mask_pattern,
                logical_elements=logical_n,
                mask_true_fraction=float(mask.mean()),
                ms=bench(fn),
            )
            del fn, mask, mask_base, out, out_base, rhs, rhs_base, lhs, lhs_base, rng

        gc.collect()

    print(json.dumps(results, sort_keys=True))


def run_collect(
    mode: str,
    baseline_site: Path,
    *,
    size_config_path: Path | None = None,
    calibrate_sizes: bool = False,
    case_keys: list[str] | None = None,
):
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    argv = [str(PYTHON)]
    if mode == "current":
        env["PATH"] = f"{REPO / '.venv' / 'bin'}:" + env.get("PATH", "")
        cwd = str(REPO)
    elif mode == "baseline":
        env["PYTHONPATH"] = str(baseline_site)
        argv.append("-S")
        cwd = "/tmp"
    else:
        raise ValueError(mode)

    cmd = argv + [str(Path(__file__)), "collect"]
    if size_config_path is not None:
        cmd += ["--size-config", str(size_config_path)]
    if calibrate_sizes:
        cmd += ["--calibrate-sizes"]
    if case_keys:
        for case_key_value in case_keys:
            cmd += ["--case-key", case_key_value]

    proc = subprocess.run(
        cmd,
        cwd=cwd,
        env=env,
        check=True,
        text=True,
        capture_output=True,
    )
    return json.loads(proc.stdout)


def run_single_case(mode: str, baseline_site: Path, key: str, logical_n: int):
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", suffix=".json", delete=False
    ) as tmp:
        json.dump({key: logical_n}, tmp, sort_keys=True)
        size_config_path = Path(tmp.name)
    try:
        return run_collect(
            mode,
            baseline_site,
            size_config_path=size_config_path,
            case_keys=[key],
        )
    finally:
        size_config_path.unlink(missing_ok=True)


def run_paired_case_with_retry(baseline_site: Path, key: str, logical_n: int):
    while True:
        try:
            baseline_one = run_single_case("baseline", baseline_site, key, logical_n)
            current_one = run_single_case("current", baseline_site, key, logical_n)
            return baseline_one, current_one
        except subprocess.CalledProcessError:
            next_n = round_logical_n(max(1, logical_n / 2))
            if next_n >= logical_n:
                raise
            logical_n = next_n


def format_speedup(speedup: float) -> str:
    text = f"{speedup:.3f}x"
    if speedup < 0.95:
        return f"**{text}**"
    return text


def format_bool(value: bool) -> str:
    return "yes" if value else "no"


def write_markdown(output: Path, baseline_site: Path):
    calibration = run_collect("baseline", baseline_site, calibrate_sizes=True)
    size_config = {
        key: value["logical_elements"]
        for key, value in calibration.items()
        if key != "__meta__"
    }
    presentation_keys = sorted(
        size_config,
        key=lambda key: row_sort_key(
            BenchCase(
                kind=calibration[key]["kind"],
                op=calibration[key]["op"],
                dtype_name=calibration[key]["dtype_name"],
                actual_dtype=calibration[key]["actual_dtype"],
                direction=calibration[key]["direction"],
                contiguous=calibration[key]["contiguous"],
                step=calibration[key]["step"],
                mask_pattern=calibration[key]["mask_pattern"],
                logical_elements=calibration[key]["logical_elements"],
                mask_true_fraction=calibration[key]["mask_true_fraction"],
                old_ms=calibration[key]["ms"],
                new_ms=calibration[key]["ms"],
            )
        ),
    )
    randomized_keys = presentation_keys[:]
    random.Random(PAIR_ORDER_SEED).shuffle(randomized_keys)

    baseline_results: dict[str, dict[str, object]] = {}
    current_results: dict[str, dict[str, object]] = {}
    current_meta = None
    for key in randomized_keys:
        baseline_one, current_one = run_paired_case_with_retry(
            baseline_site, key, size_config[key]
        )
        baseline_results[key] = baseline_one[key]
        current_results[key] = current_one[key]
        if current_meta is None:
            current_meta = current_one["__meta__"]

    rows = []
    for key in presentation_keys:
        base = baseline_results[key]
        cur = current_results[key]
        rows.append(
            BenchCase(
                kind=base["kind"],
                op=base["op"],
                dtype_name=base["dtype_name"],
                actual_dtype=base["actual_dtype"],
                direction=base["direction"],
                contiguous=base["contiguous"],
                step=base["step"],
                mask_pattern=base["mask_pattern"],
                logical_elements=base["logical_elements"],
                mask_true_fraction=base["mask_true_fraction"],
                old_ms=base["ms"],
                new_ms=cur["ms"],
            )
        )

    meta = current_meta
    generated_at = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%SZ")
    header = "| kind | op | dtype | actual dtype | direction | contiguous | step | mask pattern | logical elems | mask true % | old [ms] | new [ms] | speedup |"
    separator = "|---|---|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|"

    lines = [
        "# Mask Entropy Performance Comparison",
        "",
        "## Test specifics",
        "",
        f"- Generated at: `{generated_at}`",
        f"- Machine: `{meta['machine']}` on `{meta['system']}`",
        f"- Python: `{meta['python']}`",
        f"- Baseline NumPy: `{calibration['__meta__']['numpy_version']}` from `{calibration['__meta__']['numpy_file']}`",
        f"- Current NumPy: `{meta['numpy_version']}` from `{meta['numpy_file']}`",
        f"- Baseline site-packages override: `{baseline_site}`",
        f"- Warmup calls per case: `{meta['warmup']}`",
        f"- Timed repeats per case: `{meta['repeats']}`",
        f"- Each case's logical element count was calibrated on the baseline implementation to target about `{meta['target_old_ms']:.1f} ms` per call",
        f"- Calibration is capped to about `{MAX_REDUCE_WORKING_SET_BYTES // (1024 * 1024)} MiB` working set for reductions and `{MAX_BINARY_WORKING_SET_BYTES // (1024 * 1024)} MiB` for binary ops",
        f"- Measurement order was randomized with seed `{PAIR_ORDER_SEED}`",
        f"- `high_entropy` mask: independent Bernoulli mask with true probability about `{meta['mask_true_fraction']:.0%}`",
        f"- `low_entropy` mask: alternating long runs using block length `{meta['low_entropy_block']}` with the same overall true fraction",
        "- Each row was measured as a baseline/current pair in a serial run",
        "",
        "## Results",
        "",
    ]

    grouped: dict[tuple[str, str, str, str, bool, int], dict[str, BenchCase]] = {}
    for row in rows:
        grouped.setdefault(
            (row.kind, row.op, row.dtype_name, row.direction, row.contiguous, row.step),
            {},
        )[row.mask_pattern] = row

    entropy_flips = []
    for key, patterns in grouped.items():
        if "low_entropy" in patterns and "high_entropy" in patterns:
            low = patterns["low_entropy"]
            high = patterns["high_entropy"]
            entropy_flips.append((high.new_ms / low.new_ms, low, high))
    entropy_flips.sort(key=lambda item: item[0], reverse=True)

    lines.extend(["## High-vs-Low Entropy Summary", ""])
    summary_header = "| kind | op | dtype | direction | contiguous | step | low entropy [ms] | high entropy [ms] | high/low |"
    summary_sep = "|---|---|---|---|---:|---:|---:|---:|---:|"
    lines.append(summary_header)
    lines.append(summary_sep)
    for ratio, low, high in entropy_flips:
        lines.append(
            "| "
            + " | ".join(
                [
                    low.kind,
                    low.op,
                    low.dtype_name,
                    low.direction,
                    format_bool(low.contiguous),
                    str(low.step),
                    f"{low.new_ms:.3f}",
                    f"{high.new_ms:.3f}",
                    f"{ratio:.3f}x",
                ]
            )
            + " |"
        )

    lines.extend(["", "## Full Results", ""])
    for start in range(0, len(rows), 10):
        chunk = rows[start : start + 10]
        lines.append(f"### Rows {start + 1}-{start + len(chunk)}")
        lines.append("")
        lines.append(header)
        lines.append(separator)
        for row in chunk:
            lines.append(
                "| "
                + " | ".join(
                    [
                        row.kind,
                        row.op,
                        row.dtype_name,
                        row.actual_dtype,
                        row.direction,
                        format_bool(row.contiguous),
                        str(row.step),
                        row.mask_pattern,
                        str(row.logical_elements),
                        f"{row.mask_true_fraction * 100:.1f}%",
                        f"{row.old_ms:.3f}",
                        f"{row.new_ms:.3f}",
                        format_speedup(row.speedup),
                    ]
                )
                + " |"
            )
        if start + 10 < len(rows):
            lines.append("")

    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", nargs="?", choices=["collect"])
    parser.add_argument("--baseline-site", default=str(DEFAULT_BASELINE_SITE))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--size-config")
    parser.add_argument("--calibrate-sizes", action="store_true")
    parser.add_argument("--case-key", action="append")
    args = parser.parse_args()

    if args.mode == "collect":
        size_config = None
        if args.size_config:
            size_config = json.loads(Path(args.size_config).read_text(encoding="utf-8"))
        only_keys = set(args.case_key) if args.case_key else None
        collect(
            size_config=size_config,
            calibrate_sizes=args.calibrate_sizes,
            only_keys=only_keys,
        )
        return

    baseline_site = Path(args.baseline_site)
    if not baseline_site.exists():
        raise SystemExit(f"baseline site does not exist: {baseline_site}")
    t0 = time.perf_counter()
    write_markdown(Path(args.output), baseline_site)
    elapsed = time.perf_counter() - t0
    print(f"elapsed_seconds={elapsed:.3f}")


if __name__ == "__main__":
    main()
