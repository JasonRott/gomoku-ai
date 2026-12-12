"""FP32 batch-one evaluators for the frozen Phase 7 DDQN models."""

from time import perf_counter

import numpy as np
import torch

from ..final_integration.registry import _load, verified
from ..learning.neural import planes
from ..phase_7a.evaluator import DDQNInference


class BatchOne(DDQNInference):
    def __init__(self, model, variant, backend):
        super().__init__(model, variant)
        if backend not in {"cuda-sync", "cuda-buffer", "cuda-graph", "cpu-buffer"}:
            raise ValueError(f"Unknown batch-one backend {backend}")
        self.backend = backend
        self.cells = np.empty((15, 15), dtype=np.int8)
        self.device_input = torch.empty((1, 2, 15, 15), dtype=torch.float32, device=self.device)
        self.host_input = (torch.empty_like(self.device_input, device="cpu", pin_memory=True)
                           if self.device.type == "cuda" else self.device_input)
        self.input_view = self.host_input.numpy()[0]
        self.host_output = torch.empty((1, 225), pin_memory=self.device.type == "cuda")
        self.graph = None
        if backend == "cuda-graph":
            self._capture()

    @torch.inference_mode()
    def _capture(self):
        warm = torch.cuda.Stream(device=self.device)
        warm.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(warm):
            self.device_input.zero_()
            for _ in range(3):
                self.model(self.device_input)
        torch.cuda.current_stream(self.device).wait_stream(warm)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.graph_output = self.model(self.device_input)

    @torch.inference_mode()
    def raw(self, states):
        if len(states) != 1 or states[0].size != 15:
            raise ValueError("Phase 7D evaluator requires one 15×15 snapshot")
        state, = states
        started = perf_counter()
        if self.backend == "cuda-sync":
            packed = np.asarray(state.cells, dtype=np.int8).reshape(1, 15, 15) * state.player
            q = self.model(planes(packed, self.device)).cpu().numpy()
        else:
            self.cells.flat[:] = state.cells
            np.equal(self.cells, state.player, out=self.input_view[0])
            np.equal(self.cells, -state.player, out=self.input_view[1])
            if self.device.type == "cuda":
                self.device_input.copy_(self.host_input, non_blocking=True)
            if self.graph is None:
                output = self.model(self.device_input)
            else:
                self.graph.replay()
                output = self.graph_output
            # The result is read on the host immediately. A blocking D2H copy
            # fences earlier work on this stream, including the input copy.
            self.host_output.copy_(output)
            q = self.host_output.numpy().copy()
        self.stats.calls += 1
        self.stats.evaluations += 1
        self.stats.histogram[1] = self.stats.calls
        self.stats.forward += perf_counter() - started  # Combined path, including transfer.
        return q, None


def evaluator(model_id, backend, *, pv=True):
    device = "cpu" if backend == "cpu-buffer" else "cuda"
    net = _load(*verified(model_id), device)
    variant = "DDQN-PV" if pv else "DDQN-P0"
    if backend == "baseline":
        return DDQNInference(net, variant)
    return BatchOne(net, variant, backend)
