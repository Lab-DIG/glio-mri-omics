"""export_external_embeddings.py: inference-code equivalence check against the handoff bundle."""
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("monai")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import export_external_embeddings as ex

BUNDLED = '''
import numpy as np
from torch import nn
SCALE = 5.0
COHORTS = {"A", "B"}

def helper(x):
    return x / SCALE

def preprocess(x):
    """Normalise."""
    return helper(np.asarray(x))

class Model(nn.Module):
    pass

def make_model(name):
    return Model()

def select_cases(rows):
    return [r for r in rows if r in COHORTS]
'''
ENTRY = ("preprocess", "make_model")


def test_changes_outside_inference_are_allowed_and_reported():
    repo = BUNDLED.replace('COHORTS = {"A", "B"}', 'COHORTS = {"A", "B", "C"}') + "\n# a new comment\n"
    assert ex.compare_inference_code(BUNDLED, repo, ENTRY) == ["COHORTS"]


def test_formatting_and_comments_do_not_count():
    repo = BUNDLED.replace("return x / SCALE", "return x / SCALE  # same maths")
    assert ex.compare_inference_code(BUNDLED, repo, ENTRY) == []


@pytest.mark.parametrize("old, new", [
    ("return helper(np.asarray(x))", "return helper(np.asarray(x)) * 2"),  # entry point body
    ("SCALE = 5.0", "SCALE = 4.0"),                                        # constant reached via helper
    ("from torch import nn", "import torch.nn as nn"),                     # import reached via Model
    ("class Model(nn.Module):\n    pass", "class Model(nn.Module):\n    x = 1"),  # class reached via make_model
])
def test_any_change_reached_by_inference_is_refused(old, new):
    with pytest.raises(ValueError):
        ex.compare_inference_code(BUNDLED, BUNDLED.replace(old, new), ENTRY)
