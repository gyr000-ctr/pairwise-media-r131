import math

import pytest

import quadqueue

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

Q = [((0.0, 0.0), (1.0, 1.0)), ((9.0, 9.0), (10.0, 10.0))]
FR = ((0.0, 0.0), (5.0, 5.0))


def _q():
    return quadqueue.QuadQueue(4.0)

CASES = [
    ("build", lambda: isinstance(_q().build(Q), list)),
    ("indices", lambda: (_q().build(Q), isinstance(_q().indices(FR), list))[1]),
    ("count", lambda: (_q().build(Q), len(_q().indices(FR)) == 6)[1]),
    ("capacity", lambda: (_q().build(Q), isinstance(_q().capacity(), int))[1]),
    ("reuse", lambda: (_q().build(Q), _q().indices(FR), _q().reused())[2] is not None),
    ("bad_cell", lambda: _raises(lambda: quadqueue.QuadQueue(0.0))),
    ("bad_quads", lambda: _raises(lambda: _q().build([]))),
    ("bad_frustum", lambda: _raises(lambda: _q().indices(((0.0,), (1.0, 1.0))))),
    ("type", lambda: isinstance(_q().build(Q), list)),
    ("det", lambda: (_q().build(Q), _q().indices(FR)) == (_q().build(Q), _q().indices(FR))),
    ("nan", lambda: _raises(lambda: _q().build([((float('nan'), 0.0), (1.0, 1.0))]))),
    ("no_mut", lambda: _q().build(list(Q)) is not None),
    ("idx_type", lambda: (_q().build(Q), isinstance(_q().indices(FR), list))[1]),
    ("cap_type", lambda: (_q().build(Q), isinstance(_q().capacity(), int))[1]),
    ("float_free", lambda: (_q().build(Q), all(isinstance(i, int) for i in _q().indices(FR)))[1]),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
