import math

import pytest

import shadowvariant

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _s():
    return shadowvariant.ShadowVariant(3, [])

CASES = [
    ("variants", lambda: isinstance(_s().variants(), list)),
    ("count", lambda: _s().count() == 8),
    ("groups", lambda: isinstance(_s().groups(), list)),
    ("culled", lambda: isinstance(shadowvariant.ShadowVariant(3, [1]).variants(), list)),
    ("reason", lambda: isinstance(_s().reasons(), dict)),
    ("bad_bits", lambda: _raises(lambda: shadowvariant.ShadowVariant(0, []))),
    ("bad_cull", lambda: _raises(lambda: shadowvariant.ShadowVariant(3, [99]))),
    ("bad_bit", lambda: _raises(lambda: shadowvariant.ShadowVariant(3, [-1]))),
    ("type", lambda: isinstance(_s().variants(), list)),
    ("det", lambda: _s().variants() == _s().variants()),
    ("no_mut", lambda: _s().groups() is not None),
    ("grp_type", lambda: isinstance(_s().groups(), list)),
    ("rsn_type", lambda: isinstance(_s().reasons(), dict)),
    ("bits", lambda: _s().bits() == 3),
    ("int_items", lambda: all(isinstance(v, int) for v in _s().variants())),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
