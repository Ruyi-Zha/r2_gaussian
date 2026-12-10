"""Per-phase training timing: wall-clock + GPU stream time.

Self-contained (torch only). Phase boundaries are recorded as CUDA events on
the default stream, so they must be sequential on that stream -- which the
training loop is. Use it from the instrumented `train_timing.py` only; the
original `train.py` stays untouched.

Output:
  * a table every `print_every` iterations (ms/iter per phase, GPU share)
  * phase_timing.csv in the model directory for later plotting
"""
import csv
import time
from collections import defaultdict

import torch


class PhaseTimer:
    def __init__(self, csv_path=None, print_every=50, log=print):
        self.csv_path = csv_path
        self.print_every = print_every
        self.log = log

        self._current = None
        self._wall_start = 0.0
        self._gpu_start = None
        self._pending_gpu = []  # (phase, start_event, end_event)
        self._window_wall = defaultdict(float)
        self._window_gpu = defaultdict(float)
        self._count = 0
        self._last_iteration = 0

        if csv_path is not None:
            with open(csv_path, "w", newline="") as f:
                csv.writer(f).writerow(
                    [
                        "window_end_iteration",
                        "phase",
                        "wall_ms_per_iter",
                        "gpu_ms_per_iter",
                        "gpu_share_pct",
                    ]
                )

    def start(self, phase):
        """Open a new phase; implicitly closes the previous one."""
        self._close_current()
        self._current = phase
        self._wall_start = time.perf_counter()
        self._gpu_start = torch.cuda.Event(enable_timing=True)
        self._gpu_start.record()

    def _close_current(self):
        if self._current is None:
            return
        wall_ms = (time.perf_counter() - self._wall_start) * 1000.0
        end_event = torch.cuda.Event(enable_timing=True)
        end_event.record()
        self._window_wall[self._current] += wall_ms
        self._pending_gpu.append((self._current, self._gpu_start, end_event))
        self._current = None

    def tick(self, iteration):
        """Close the last phase of one training iteration and count it."""
        self._close_current()
        self._count += 1
        self._last_iteration = iteration
        if self._count % self.print_every == 0:
            self._report(iteration, self.print_every, reset=True)

    def finalize(self):
        """Report whatever remains in the (partial) last window."""
        remaining = self._count % self.print_every
        if remaining:
            self._report(self._last_iteration, remaining, reset=False)

    def _report(self, iteration, window_iters, reset):
        torch.cuda.synchronize()
        for phase, start_event, end_event in self._pending_gpu:
            self._window_gpu[phase] += start_event.elapsed_time(end_event)
        self._pending_gpu.clear()

        gpu_sum = sum(self._window_gpu.values())
        rows = []
        self.log("=" * 72)
        self.log(
            f"Phase timing @ iter {iteration} "
            f"(avg over {window_iters} iters, ms/iter)"
        )
        self.log(f"{'phase':<12}{'wall':>10}{'gpu':>10}{'gpu%':>8}{'wall-gpu':>10}")
        for phase in sorted(self._window_gpu, key=lambda p: -self._window_gpu[p]):
            wall = self._window_wall.get(phase, 0.0) / window_iters
            gpu = self._window_gpu.get(phase, 0.0) / window_iters
            share = (
                100.0 * self._window_gpu.get(phase, 0.0) / gpu_sum
                if gpu_sum > 0
                else 0.0
            )
            rows.append((iteration, phase, f"{wall:.2f}", f"{gpu:.2f}", f"{share:.1f}"))
            self.log(
                f"{phase:<12}{wall:>10.2f}{gpu:>10.2f}{share:>7.1f}%{wall - gpu:>10.2f}"
            )
        self.log("=" * 72)

        if self.csv_path is not None:
            with open(self.csv_path, "a", newline="") as f:
                csv.writer(f).writerows(rows)

        if reset:
            self._window_wall.clear()
            self._window_gpu.clear()
