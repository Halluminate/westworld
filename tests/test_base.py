"""DatasetItem enum-like fields must match whole values, not just one end of an alternation."""

import pytest
from pydantic import ValidationError

from westworld.base import DatasetItem

VALID = {
    "env": ["real", "sim"],
    "l1_category": ["realestate", "food", "e_commerce", "social", "travel"],
    "suggested_difficulty": ["easy", "medium", "hard"],
    "suggested_split": ["train", "validation", "test"],
}

INVALID = {
    "env": ["realistic", "xsim", "xreal", "simulated", "xrealx", "", "REAL"],
    "l1_category": ["realestates", "xrealestate", "seafood", "foodie", "xfood", "social2", "xtravel", "travels", ""],
    "suggested_difficulty": ["easyish", "xeasy", "mediumish", "harder", "xhard", "hardest", ""],
    "suggested_split": ["training", "xtrain", "retest", "testing", "xvalidation", "validations", ""],
}


def make(**overrides):
    base = {
        "task_id": "ds/domain/0",
        "task_generation_config_json": "{}",
        "env": "real",
        "domain": "example.com",
        "l1_category": "food",
    }
    base.update(overrides)
    return DatasetItem(**base)


@pytest.mark.parametrize("field,value", [(f, v) for f, vs in VALID.items() for v in vs])
def test_valid_values_accepted(field, value):
    assert getattr(make(**{field: value}), field) == value


@pytest.mark.parametrize("field,value", [(f, v) for f, vs in INVALID.items() for v in vs])
def test_prefix_suffix_bypass_rejected(field, value):
    with pytest.raises(ValidationError):
        make(**{field: value})


def test_optional_fields_default_to_none():
    item = make()
    assert item.suggested_difficulty is None
    assert item.suggested_split is None
