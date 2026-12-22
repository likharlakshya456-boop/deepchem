"""
Test Attribute Utils
"""
import pytest


def test_get_attr():
    from deepchem.utils.attribute_utils import get_attr

    class MyClass:

        def __init__(self):
            self.a = 1
            self.b = 2

    obj = MyClass()
    assert get_attr(obj, "a") == 1


def test_set_attr():
    from deepchem.utils.attribute_utils import set_attr

    class MyClass:

        def __init__(self):
            self.a = 1
            self.b = 2

    obj = MyClass()
    set_attr(obj, "a", 3)
    set_attr(obj, "c", 4)
    assert obj.a == 3
    assert obj.c == 4


def test_del_attr():
    from deepchem.utils.attribute_utils import del_attr

    class MyClass:

        def __init__(self):
            self.a = 1
            self.b = 2

    obj = MyClass()
    del_attr(obj, "a")
    alpha = 0
    try:
        obj.a
    except AttributeError:
        alpha = 1  # alpha changes to 1 if not found
    assert alpha == 1


def test_nested_object_attributes():
    from deepchem.utils.attribute_utils import get_attr, set_attr, del_attr

    class Inner:

        def __init__(self):
            self.value = 10

    class Outer:

        def __init__(self):
            self.inner = Inner()

    obj = Outer()
    assert get_attr(obj, "inner.value") == 10
    set_attr(obj, "inner.value", 25)
    assert obj.inner.value == 25
    del_attr(obj, "inner.value")
    assert not hasattr(obj.inner, "value")


def test_dict_attribute_access():
    from deepchem.utils.attribute_utils import get_attr, set_attr, del_attr

    class Container:

        def __init__(self):
            self.mapping = {"alpha": 1, "beta": 2}

    obj = Container()
    assert get_attr(obj, "mapping['alpha']") == 1
    set_attr(obj, 'mapping["beta"]', 99)
    assert obj.mapping["beta"] == 99
    set_attr(obj, "mapping['gamma']", 3)
    assert obj.mapping["gamma"] == 3
    del_attr(obj, "mapping['alpha']")
    assert "alpha" not in obj.mapping


def test_list_attribute_access_and_del_preserves_length():
    from deepchem.utils.attribute_utils import get_attr, set_attr, del_attr

    class Container:

        def __init__(self):
            self.items = [10, 20, 30]

    obj = Container()
    assert get_attr(obj, "items[1]") == 20
    set_attr(obj, "items[1]", 42)
    assert obj.items == [10, 42, 30]
    del_attr(obj, "items[1]")
    assert len(obj.items) == 3
    assert obj.items == [10, None, 30]


def test_combined_nested_dict_and_list_path():
    from deepchem.utils.attribute_utils import get_attr, set_attr

    class Node:

        def __init__(self):
            self.data = {"scores": [5, 10, 15]}

    class Root:

        def __init__(self):
            self.node = Node()

    obj = Root()
    assert get_attr(obj, "node.data['scores'][2]") == 15
    set_attr(obj, "node.data['scores'][2]", 99)
    assert obj.node.data["scores"][2] == 99


def test_indexing_non_dict_or_list_raises_type_error():
    from deepchem.utils.attribute_utils import get_attr, set_attr, del_attr

    class Container:

        def __init__(self):
            self.fixed = (1, 2, 3)

    obj = Container()
    with pytest.raises(TypeError):
        get_attr(obj, "fixed[0]")
    with pytest.raises(TypeError):
        set_attr(obj, "fixed[0]", 9)
    with pytest.raises(TypeError):
        del_attr(obj, "fixed[0]")
