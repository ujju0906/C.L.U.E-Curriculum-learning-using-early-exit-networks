import os
import sys

import pytest
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


@pytest.fixture(scope="session")
def cfg():
    with open(os.path.join(ROOT, "configs", "gate0.yaml")) as f:
        return yaml.safe_load(f)
