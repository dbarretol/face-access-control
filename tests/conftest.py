"""Sustituye DeepFace por un doble: los tests no cargan TensorFlow ni modelos."""
import sys
from types import ModuleType
from unittest.mock import MagicMock

import pytest

_falso = ModuleType('deepface')
_falso.DeepFace = MagicMock()
sys.modules['deepface'] = _falso


@pytest.fixture
def deepface():
    _falso.DeepFace.reset_mock(return_value=True, side_effect=True)
    return _falso.DeepFace
