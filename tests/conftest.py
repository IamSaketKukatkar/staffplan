import os

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


@pytest.fixture
def fixtures():
    return os.path.join(HERE, "fixtures")


@pytest.fixture
def examples():
    return os.path.join(ROOT, "examples")
