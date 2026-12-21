import importlib.util

import pytest
import torch


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    # Device tests are skipped, not failed, so the CPU suite runs anywhere.
    skip_gpu = pytest.mark.skip(reason="gpu: no CUDA device (torch.cuda.is_available() is False)")
    skip_ttsim = pytest.mark.skip(reason="ttsim: the ttnn package is not installed")
    has_cuda = torch.cuda.is_available()
    has_ttnn = importlib.util.find_spec("ttnn") is not None
    device_markers = {"cpu", "gpu", "ttsim"}
    for item in items:
        # An unmarked test would be deselected by `pytest -m cpu` in CI and never run.
        if not device_markers & {m.name for m in item.iter_markers()}:
            raise pytest.UsageError(f"{item.nodeid}: mark the test cpu, gpu or ttsim")
        if item.get_closest_marker("gpu") and not has_cuda:
            item.add_marker(skip_gpu)
        if item.get_closest_marker("ttsim") and not has_ttnn:
            item.add_marker(skip_ttsim)
