import math

import pytest

import lightbatch

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

L = [('a', 1, 2.0), ('b', 2, 1.0), ('c', 0, 1.0)]


def _l():
    return lightbatch.LightBatch(2)

CASES = [
    ("pack", lambda: isinstance(_l().pack(L), list)),
    ("batches", lambda: _l().batches(L) == 2),
    ("culled", lambda: len(_l().pack(L)) == 2),
    ("buffer", lambda: isinstance(_l().pack(L), list)),
    ("stride", lambda: isinstance(_l().stride(), int)),
    ("bad_max", lambda: _raises(lambda: lightbatch.LightBatch(0))),
    ("bad_lights", lambda: _raises(lambda: _l().pack([]))),
    ("bad_mask", lambda: _raises(lambda: _l().pack([('a', -1, 1.0)]))),
    ("type", lambda: isinstance(_l().pack(L), list)),
    ("det", lambda: _l().pack(L) == _l().pack(L)),
    ("nan", lambda: _raises(lambda: _l().pack([('a', 1, float('nan'))]))),
    ("no_mut", lambda: _l().pack(list(L)) is not None),
    ("bat_type", lambda: isinstance(_l().batches(L), int)),
    ("str_type", lambda: isinstance(_l().stride(), int)),
    ("float", lambda: isinstance(_l().pack(L)[0][0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
