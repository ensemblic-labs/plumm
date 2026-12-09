"""Opt-in host wall timings for benchmark runs, with optional NVTX ranges.

These timings include waits inside OpenMM calls. They are not CUDA kernel
durations. No synchronization is inserted by the profiler itself.
"""

from collections import defaultdict
from contextlib import contextmanager
import ctypes
import ctypes.util
from functools import wraps
from time import perf_counter


class WallProfiler:
    """Nested inclusive/exclusive timings; patches only the supplied instances."""

    def __init__(self, *, nvtx=False):
        self.records = defaultdict(lambda: dict(calls=0, inclusive_seconds=0.0,
                                               exclusive_seconds=0.0))
        self._stack = []
        self._patches = []
        self._nvtx = None
        if nvtx:
            library = ctypes.util.find_library("nvToolsExt")
            if library is None:
                raise RuntimeError("NVTX requested but libnvToolsExt was not found")
            self._nvtx = ctypes.CDLL(library)
            self._nvtx.nvtxRangePushA.argtypes = [ctypes.c_char_p]
            self._nvtx.nvtxRangePushA.restype = ctypes.c_int
            self._nvtx.nvtxRangePop.argtypes = []
            self._nvtx.nvtxRangePop.restype = ctypes.c_int

    @contextmanager
    def measure(self, name):
        if self._nvtx is not None:
            self._nvtx.nvtxRangePushA(("plumm."+name).encode())
        frame = [perf_counter(), 0.0]
        self._stack.append(frame)
        try:
            yield
        finally:
            elapsed = perf_counter()-frame[0]
            self._stack.pop()
            if self._stack:
                self._stack[-1][1] += elapsed
            record = self.records[name]
            record["calls"] += 1
            record["inclusive_seconds"] += elapsed
            record["exclusive_seconds"] += elapsed-frame[1]
            if self._nvtx is not None:
                self._nvtx.nvtxRangePop()

    def wrap(self, instance, method, name):
        """Wrap an instance method until close(), retaining its original binding."""
        original = getattr(instance, method)
        had_override = method in vars(instance)
        old_override = vars(instance).get(method)

        @wraps(original)
        def measured(*args, **kwargs):
            with self.measure(name):
                return original(*args, **kwargs)

        setattr(instance, method, measured)
        self._patches.append((instance, method, had_override, old_override))

    def attach(self, simulation, bias=None):
        self.wrap(simulation, "step", "integration")
        self.wrap(simulation.context, "getTime", "time_read")
        # Boundary synchronizations are called through the saved bound method
        # in the benchmark, so this category measures OPES energy requests only.
        if bias is None:
            return
        self.wrap(simulation.context, "getState", "bias_energy_read")
        self.wrap(bias.force, "getCollectiveVariableValues", "cv_read")
        self.wrap(bias, "_observe", "observation")
        self.wrap(bias, "_sample_sigma", "sigma_statistics")
        self.wrap(bias, "_deposit", "deposition")
        self.wrap(bias.estimator, "deposit", "estimator_update")
        if getattr(bias, "_device_kde", False):
            # Compression and Zed in one device call, including its result download.
            self.wrap(bias.force, "depositKernels", "kernel_set_update")
        else:
            self.wrap(bias.estimator, "_addKernel", "kernel_compression")
            self.wrap(bias.estimator, "_updateZn", "normalization")
        self.wrap(bias, "_rebuild_device_grid" if getattr(bias, "_device_kde", False) else "_rebuild_grid",
                  "grid_construction")
        if bias.table is not None:
            self.wrap(bias.table, "setFunctionParameters", "table_parameters")
            self.wrap(bias.force, "updateParametersInContext", "table_upload")
        else:
            self.wrap(bias.force, "updateBiasGridInContext", "table_upload")
        self.wrap(bias, "_report", "reporting")
        if getattr(bias, "_tracker", None) is not None:
            self.wrap(bias._tracker, "pull", "tracker_read")

    def snapshot(self):
        return {name: dict(values) for name, values in sorted(self.records.items())}

    def close(self):
        for instance, method, had_override, original in reversed(self._patches):
            if had_override:
                setattr(instance, method, original)
            else:
                delattr(instance, method)
        self._patches.clear()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
