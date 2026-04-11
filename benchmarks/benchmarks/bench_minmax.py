"""Benchmarks for combined min/max reductions."""

from asv_runner.benchmarks.mark import SkipNotImplemented

import numpy as np

from .common import Benchmark


try:
    StringDType = np.dtypes.StringDType
except AttributeError:
    StringDType = None


class MinMaxCombinedReduction(Benchmark):
    """Compare np.minmax against separate min/max reductions."""

    param_names = ["case"]
    params = [[
        "float64_1d_contiguous",
        "float64_1d_reversed",
        "float64_1d_step2",
        "int64_1d_contiguous",
        "int64_1d_reversed",
        "float64_2d_axis0",
        "float64_2d_axis1",
        "float64_3d_tuple_axis_transposed",
        "float64_3d_tuple_axis_strided",
        "stringdtype_1d",
    ]]

    def setup(self, case):
        if not hasattr(np, "minmax"):
            raise SkipNotImplemented("requires np.minmax")

        self.arr, self.kwargs = self._build_case(case)
        # Warm dispatch/setup costs so `asv --quick` reflects steady-state
        # reduction performance rather than first-call initialization.
        np.minmax(self.arr, **self.kwargs)
        np.min(self.arr, **self.kwargs)
        np.max(self.arr, **self.kwargs)

    def _build_case(self, case):
        if case == "float64_1d_contiguous":
            arr = np.linspace(-3.0, 5.0, 2_000_000, dtype=np.float64)
            kwargs = {}
        elif case == "float64_1d_reversed":
            arr = np.linspace(-3.0, 5.0, 2_000_000, dtype=np.float64)[::-1]
            kwargs = {}
        elif case == "float64_1d_step2":
            arr = np.linspace(-1.0, 1.0, 4_000_000, dtype=np.float64)[::2]
            kwargs = {}
        elif case == "int64_1d_contiguous":
            arr = np.arange(2_000_000, dtype=np.int64)
            kwargs = {}
        elif case == "int64_1d_reversed":
            arr = np.arange(2_000_000, dtype=np.int64)[::-1]
            kwargs = {}
        elif case == "float64_2d_axis0":
            arr = np.arange(2048 * 1024, dtype=np.float64).reshape(2048, 1024)
            kwargs = {"axis": 0}
        elif case == "float64_2d_axis1":
            arr = np.arange(2048 * 1024, dtype=np.float64).reshape(2048, 1024)
            kwargs = {"axis": 1}
        elif case == "float64_3d_tuple_axis_transposed":
            arr = np.arange(
                64 * 128 * 32, dtype=np.float64
            ).reshape(64, 128, 32).transpose(2, 0, 1)
            kwargs = {"axis": (1, 2)}
        elif case == "float64_3d_tuple_axis_strided":
            arr = np.arange(
                96 * 64 * 48, dtype=np.float64
            ).reshape(96, 64, 48)[:, :, ::2]
            kwargs = {"axis": (0, 2)}
        elif case == "stringdtype_1d":
            if StringDType is None:
                raise SkipNotImplemented("requires StringDType")
            arr = np.array(
                [f"{(i * 17) % 100_003:06d}" for i in range(100_000)],
                dtype=StringDType(),
            )
            kwargs = {}
        else:
            raise ValueError(f"unknown benchmark case {case!r}")

        return arr, kwargs

    def time_minmax(self, case):
        np.minmax(self.arr, **self.kwargs)

    def time_separate_min_max(self, case):
        np.min(self.arr, **self.kwargs)
        np.max(self.arr, **self.kwargs)
