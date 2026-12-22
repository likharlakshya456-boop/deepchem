"""Tests for deepchem.utils.debug_utils."""
from deepchem.utils import debug_utils


def test_get_and_set_print_threshold():
    """Test getting and updating the dataset print threshold."""
    original = debug_utils.get_print_threshold()
    try:
        assert original == 10
        debug_utils.set_print_threshold(25)
        assert debug_utils.get_print_threshold() == 25
        debug_utils.set_print_threshold(0)
        assert debug_utils.get_print_threshold() == 0
    finally:
        debug_utils.set_print_threshold(original)
    assert debug_utils.get_print_threshold() == original


def test_get_and_set_max_print_size():
    """Test getting and updating the dataset max print size."""
    original = debug_utils.get_max_print_size()
    try:
        assert original == 1000
        debug_utils.set_max_print_size(500)
        assert debug_utils.get_max_print_size() == 500
        debug_utils.set_max_print_size(0)
        assert debug_utils.get_max_print_size() == 0
    finally:
        debug_utils.set_max_print_size(original)
    assert debug_utils.get_max_print_size() == original


def test_print_threshold_and_max_print_size_independent():
    """Verify print threshold and max print size mutate independently."""
    orig_threshold = debug_utils.get_print_threshold()
    orig_max_size = debug_utils.get_max_print_size()
    try:
        debug_utils.set_print_threshold(42)
        assert debug_utils.get_max_print_size() == orig_max_size
        debug_utils.set_max_print_size(2048)
        assert debug_utils.get_print_threshold() == 42
    finally:
        debug_utils.set_print_threshold(orig_threshold)
        debug_utils.set_max_print_size(orig_max_size)
