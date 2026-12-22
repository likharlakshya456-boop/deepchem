import pytest
from deepchem.utils.misc_utils import (
    ConvergenceWarning,
    GetSetParamsError,
    MathWarning,
    UnimplementedError,
    Uniquifier,
    get_option,
    indent,
    memoize_method,
    shape2str,
)


def test_indent():
    assert indent("line1\nline2\nline3", 4) == "line1\n    line2\n    line3"
    assert indent("single", 4) == "single"
    assert indent("a\nb", 0) == "a\nb"
    assert indent("", 3) == ""


def test_shape2str():
    assert shape2str((2, 3, 4)) == "(2, 3, 4)"
    assert shape2str([10]) == "(10)"
    assert shape2str(()) == "()"


def test_custom_exceptions_and_warnings():
    assert issubclass(UnimplementedError, Exception)
    assert issubclass(GetSetParamsError, Exception)
    assert issubclass(ConvergenceWarning, Warning)
    assert issubclass(MathWarning, Warning)


def test_uniquifier():
    a = [1]
    b = [2]
    c = [3]
    u = Uniquifier([a, b, c, a, b])
    assert u.get_unique_objs() == [a, b, c]
    assert u.num_unique == 3
    assert u.all_unique is False

    parallel = ["x", "y", "z", "x2", "y2"]
    assert u.get_unique_objs(parallel) == ["x", "y", "z"]
    assert u.map_unique_objs(["X", "Y", "Z"]) == ["X", "Y", "Z", "X", "Y"]

    with pytest.raises(AssertionError):
        u.get_unique_objs(["too_short"])
    with pytest.raises(AssertionError):
        u.map_unique_objs(["too_short"])


def test_uniquifier_all_unique():
    a, b, c = object(), object(), object()
    u = Uniquifier([a, b, c])
    assert u.all_unique is True
    assert u.get_unique_objs([10, 20, 30]) == [10, 20, 30]
    assert u.map_unique_objs([10, 20, 30]) == [10, 20, 30]


def test_memoize_method():

    class Counter:

        def __init__(self):
            self.calls = 0

        @memoize_method
        def compute(self):
            self.calls += 1
            return self.calls * 10

    c1 = Counter()
    c2 = Counter()
    assert c1.compute() == 10
    assert c1.compute() == 10
    assert c1.calls == 1
    assert c2.compute() == 10
    assert c2.calls == 1


def test_get_option():
    options = {"a": 1, "b": 2}
    assert get_option("name", "a", options) == 1
    with pytest.raises(ValueError, match="Unknown name: c"):
        get_option("name", "c", options)
