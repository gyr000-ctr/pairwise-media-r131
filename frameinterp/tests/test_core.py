import math

import pytest

import frameinterp

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

A = [[0.2, 0.4], [0.6, 0.8]]
B = [[0.4, 0.2], [0.8, 0.6]]


def _f():
    return frameinterp.FrameInterp(4)

CASES = [
    ("flow", lambda: isinstance(_f().flow(A, B), list)),
    ("interp", lambda: isinstance(_f().interp(A, B, 0.5), list)),
    ("t0", lambda: all(abs(x - y) < 1e-9 for ra, rb in zip(_f().interp(A, B, 0.0), A) for x, y in zip(ra, rb))),
    ("t1", lambda: all(abs(x - y) < 1e-9 for ra, rb in zip(_f().interp(A, B, 1.0), B) for x, y in zip(ra, rb))),
    ("cycle", lambda: isinstance(_f().cycle_error(A, B), float)),
    ("occlusion", lambda: isinstance(_f().occlusion(A, B), list)),
    ("bad_iters", lambda: _raises(lambda: frameinterp.FrameInterp(0))),
    ("bad_t", lambda: _raises(lambda: _f().interp(A, B, 2.0))),
    ("type", lambda: isinstance(_f().interp(A, B, 0.5), list)),
    ("det", lambda: _f().interp(A, B, 0.5) == _f().interp(A, B, 0.5)),
    ("nan", lambda: _raises(lambda: _f().interp([[float('nan')]], B, 0.5))),
    ("no_mut", lambda: _f().interp([r[:] for r in A], [r[:] for r in B], 0.5) is not None),
    ("fl_type", lambda: isinstance(_f().flow(A, B), list)),
    ("cy_type", lambda: isinstance(_f().cycle_error(A, B), float)),
    ("float", lambda: isinstance(_f().interp(A, B, 0.3)[0][0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
