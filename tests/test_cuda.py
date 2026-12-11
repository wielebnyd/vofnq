import pytest
import torch

from vofnq.circuit import Circuit, run
from vofnq.grid import LevelGrid
from vofnq.vofn import StepVOFN
from vofnq.inference import decide
from vofnq.measure import probabilities, sample


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
def test_ghz10_cuda_equals_cpu():
    G = LevelGrid(4)
    th = StepVOFN.from_trapezoid(1.3, 1.5, 1.6, 1.8, G)
    c = Circuit(10).ry(th, 0)
    for q in range(9):
        c.cx(q, q + 1)
    cpu = run(c, G, device="cpu")
    gpu = run(c, G, device="cuda")
    assert gpu.tensor.dtype == torch.complex64  # default on CUDA
    assert torch.allclose(gpu.tensor.cpu().to(torch.complex128), cpu.tensor, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
def test_measurement_and_decision_on_cuda():
    G = LevelGrid(4)
    th = StepVOFN.from_trapezoid(1.3, 1.5, 1.6, 1.8, G)
    st = run(Circuit(3).ry(th, 0).cx(0, 1), G, device="cuda")
    cpu = run(Circuit(3).ry(th, 0).cx(0, 1), G, device="cpu")
    assert torch.allclose(probabilities(st).centroid().cpu().double(), probabilities(cpu).centroid(), atol=1e-5)
    assert sum(sample(st, 50).values()) == 50
    assert decide(st).label == decide(cpu).label


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
def test_chunked_to_cpu_keeps_gpu_small():
    G = LevelGrid(4)
    th = StepVOFN.drift(1.0, 0.1, G)
    c = Circuit(20).ry(th, 0)
    for q in range(19):
        c.cx(q, q + 1)
    torch.cuda.reset_peak_memory_stats()
    st = run(c, G, device="cuda", chunk_size=1, out_device="cpu")
    one_vector = 2 ** 20 * 8  # complex64 bytes
    assert torch.cuda.max_memory_allocated() < 6 * one_vector   # one chunk + temporaries, not 8 vectors
    assert st.tensor.device.type == "cpu"
