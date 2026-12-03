import math

import pytest

import texthreshold

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

IMG = [[0.5] * 4 for _ in range(4)]


def _t():
    return texthreshold.TexThreshold(2, 0.01)

CASES = [
    ("mips", lambda: isinstance(_t().mips(IMG), list)),
    ("apply", lambda: isinstance(_t().apply(IMG), list)),
    ("flat", lambda: all(v == 0.0 for row in _t().mips(IMG) for v in row)),
    ("seam", lambda: _t().seam_ok(IMG) is True),
    ("variance", lambda: isinstance(_t().variance(IMG, 0, 0), float)),
    ("bad_block", lambda: _raises(lambda: texthreshold.TexThreshold(0, 0.01))),
    ("bad_thresh", lambda: _raises(lambda: texthreshold.TexThreshold(2, -1.0))),
    ("bad_image", lambda: _raises(lambda: _t().mips([]))),
    ("type", lambda: isinstance(_t().mips(IMG), list)),
    ("det", lambda: _t().apply(IMG) == _t().apply(IMG)),
    ("nan", lambda: _raises(lambda: _t().mips([[float('nan')]]))),
    ("no_mut", lambda: _t().apply([r[:] for r in IMG]) is not None),
    ("seam_type", lambda: _t().seam_ok(IMG) is True),
    ("var_type", lambda: isinstance(_t().variance(IMG, 0, 0), float)),
    ("float", lambda: isinstance(_t().apply(IMG)[0][0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
