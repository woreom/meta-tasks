import os
import sys

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


@pytest.fixture(autouse=True)
def _deterministic():
    torch.manual_seed(0)
    torch.set_num_threads(4)


@pytest.fixture
def tiny_images():
    """6 classes x 24 images x 3 x 84 x 84, uint8, every image different."""
    g = torch.Generator().manual_seed(1)
    return torch.randint(0, 256, (6, 24, 3, 84, 84), dtype=torch.uint8, generator=g)
