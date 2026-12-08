import os
import sys
from pathlib import Path

os.environ["MEMORYMESH_BACKEND"] = "fallback"          # tests must run offline
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest  # noqa: E402

from app.pipeline import MemoryMesh  # noqa: E402


@pytest.fixture
def mesh():
    return MemoryMesh(":memory:", today="2025-07-01")
