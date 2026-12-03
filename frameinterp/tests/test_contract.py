"""frameinterp 规格契约测试（仅标准库 + pytest）。

覆盖题面全部硬性约束：
* 双向光流 + 时间权重归一（残差 <= 1e-12）；
* t=0/t=1 端点等于两端帧（<= 1e-9）；
* 双向流循环一致性（残差 <= 1e-6，并用独立双线性采样复核）；
* 遮挡区单向流回退且掩码/方向标记可测；
* 1 万像素插值 <= 900 ms；
* 非法时间与非法流场抛出可区分的异常类型。
"""

import math
import time

import pytest

import frameinterp
from frameinterp import (
    FrameInterp,
    InvalidTimeError,
    InvalidFlowError,
    InvalidImageError,
    temporal_weights,
)


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------


def _ramp(w, h, scale=1.0):
    return [[scale * (x * 0.7 + y * 0.3) / max(1, w + h) for x in range(w)]
            for y in range(h)]


def _noise(w, h, seed=1):
    out = []
    for y in range(h):
        row = []
        for x in range(w):
            v = (math.sin(x * 12.9898 + y * 78.233 + seed * 3.1)
                 * 43758.5453) % 1.0
            row.append(v)
        out.append(row)
    return out


def _shift(img, dx, dy):
    """最近邻平移（越界用边缘值填充），返回与输入同形的 B。"""
    h = len(img)
    w = len(img[0])
    out = [[0.0] * w for _ in range(h)]
    for y in range(h):
        for x in range(w):
            sx = x - dx
            sy = y - dy
            if 0 <= sx < w and 0 <= sy < h:
                out[y][x] = img[sy][sx]
            else:
                cy = min(h - 1, max(0, sy))
                cx = min(w - 1, max(0, sx))
                out[y][x] = img[cy][cx]
    return out


def _sample_flow(field, x, y):
    """独立的双线性流场采样（与实现解耦的复核参考）。"""
    h = len(field)
    w = len(field[0])
    x = min(max(x, 0.0), float(w - 1))
    y = min(max(y, 0.0), float(h - 1))
    x0 = int(x)
    y0 = int(y)
    x1 = x0 + 1 if x0 < w - 1 else x0
    y1 = y0 + 1 if y0 < h - 1 else y0
    tx = x - x0
    ty = y - y0
    vals = []
    for c in range(2):
        v = (field[y0][x0][c] * (1 - tx) * (1 - ty)
             + field[y0][x1][c] * tx * (1 - ty)
             + field[y1][x0][c] * (1 - tx) * ty
             + field[y1][x1][c] * tx * ty)
        vals.append(v)
    return vals[0], vals[1]


def _independent_cycle(fwd, bwd):
    h = len(fwd)
    w = len(fwd[0])
    worst = 0.0
    for y in range(h):
        for x in range(w):
            fx, fy = fwd[y][x]
            bx, by = _sample_flow(bwd, x + fx, y + fy)
            worst = max(worst, abs(fx + bx), abs(fy + by))
    return worst


# ---------------------------------------------------------------------------
# API 形态
# ---------------------------------------------------------------------------


def test_api_surface_and_return_types():
    fi = FrameInterp(4)
    a = _ramp(6, 6)
    b = _shift(a, 1, 0)
    pair = fi.flow(a, b)
    assert isinstance(pair, list) and len(pair) == 2
    fwd, bwd = pair
    assert len(fwd) == 6 and len(fwd[0]) == 6
    assert all(isinstance(cell, list) and len(cell) == 2
               for row in fwd for cell in row)
    assert all(isinstance(v, float) for row in fwd for cell in row for v in cell)
    out = fi.interp(a, b, 0.5)
    assert isinstance(out, list) and len(out) == 6
    assert all(isinstance(v, float) for row in out for v in row)
    assert isinstance(fi.cycle_error(a, b), float)
    mask = fi.occlusion(a, b)
    assert isinstance(mask, list) and len(mask) == 6
    assert all(isinstance(v, int) for row in mask for v in row)


def test_iters_validation():
    FrameInterp(1)
    FrameInterp(4.0)  # 整数浮点也接受
    FrameInterp(True)
    for bad in (0, -1, -10, 1.5, "4", None):
        with pytest.raises(ValueError):
            FrameInterp(bad)


# ---------------------------------------------------------------------------
# 时间权重归一
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("t", [0.0, 0.07, 1 / 3, 0.25, 0.5, 0.73, 0.999, 1.0])
def test_temporal_weights_normalized(t):
    w = temporal_weights(t)
    assert len(w) == 2
    assert abs(sum(w) - 1.0) <= 1e-12
    assert all(0.0 <= v <= 1.0 for v in w)


def test_temporal_weights_endpoints():
    assert temporal_weights(0.0) == [1.0, 0.0]
    assert temporal_weights(1.0) == [0.0, 1.0]


# ---------------------------------------------------------------------------
# 端点精确性
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["ramp", "noise"])
@pytest.mark.parametrize("shift", [(2, 0), (0, 2), (-2, 1)])
def test_endpoints_exact(kind, shift):
    w = h = 12
    a = _ramp(w, h) if kind == "ramp" else _noise(w, h)
    b = _shift(a, *shift)
    fi = FrameInterp(5)
    out0 = fi.interp(a, b, 0.0)
    out1 = fi.interp(a, b, 1.0)
    err0 = max(abs(out0[y][x] - a[y][x]) for y in range(h) for x in range(w))
    err1 = max(abs(out1[y][x] - b[y][x]) for y in range(h) for x in range(w))
    assert err0 <= 1e-9
    assert err1 <= 1e-9


def test_integer_inputs_endpoints_and_float_output():
    a = [[0, 1, 2], [3, 4, 5], [6, 7, 8]]
    b = [[2, 1, 0], [5, 4, 3], [8, 7, 6]]
    fi = FrameInterp(4)
    out = fi.interp(a, b, 0.5)
    assert all(isinstance(v, float) for row in out for v in row)
    assert max(abs(fi.interp(a, b, 0.0)[y][x] - a[y][x])
               for y in range(3) for x in range(3)) <= 1e-9
    assert max(abs(fi.interp(a, b, 1.0)[y][x] - b[y][x])
               for y in range(3) for x in range(3)) <= 1e-9


# ---------------------------------------------------------------------------
# 循环一致性（实现自身度量 + 独立复核）
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["ramp", "noise"])
@pytest.mark.parametrize("shift", [(1, 0), (2, 0), (0, 2), (-2, 1), (2, -2)])
def test_cycle_consistency(kind, shift):
    w = h = 14
    a = _ramp(w, h) if kind == "ramp" else _noise(w, h, seed=7)
    b = _shift(a, *shift)
    fi = FrameInterp(6)
    pair = fi.flow(a, b)
    reported = fi.cycle_error(a, b)
    independent = _independent_cycle(pair[0], pair[1])
    assert reported <= 1e-6, reported
    assert independent <= 1e-6, independent


def test_cycle_on_shipped_smoke_matrices():
    a = [[0.2, 0.4], [0.6, 0.8]]
    b = [[0.4, 0.2], [0.8, 0.6]]
    fi = FrameInterp(4)
    pair = fi.flow(a, b)
    assert fi.cycle_error(a, b) <= 1e-6
    assert _independent_cycle(pair[0], pair[1]) <= 1e-6


def test_cycle_error_accepts_external_flows_and_measures():
    a = _ramp(8, 8)
    b = _shift(a, 1, 0)
    fi = FrameInterp(4)
    fwd, bwd = fi.flow(a, b)
    assert fi.cycle_error(a, b, flows=[fwd, bwd]) <= 1e-6


# ---------------------------------------------------------------------------
# 遮挡：构造移动块 + 新旧位置标记 + 单向回退
# ---------------------------------------------------------------------------


def _occlusion_pair(w=24, h=24):
    bg = [[(x * 3 + y * 5) % 17 / 17.0 for x in range(w)] for y in range(h)]
    a = [row[:] for row in bg]
    b = [row[:] for row in bg]
    # A 中块位于 (5..9, 8..13)；B 中同一块右移到 (15..19, 8..13)。
    for y in range(8, 14):
        for x in range(5, 10):
            a[y][x] = 0.95
        for x in range(15, 20):
            b[y][x] = 0.95
    return a, b


def test_occlusion_mask_marks_both_block_zones():
    a, b = _occlusion_pair()
    fi = FrameInterp(8)
    mask = fi.occlusion(a, b)
    assert sum(sum(row) for row in mask) > 0
    old_zone = any(mask[y][x] for y in range(8, 14) for x in range(5, 10))
    new_zone = any(mask[y][x] for y in range(8, 14) for x in range(15, 20))
    assert old_zone
    assert new_zone
    # 远离运动区域的顶部背景不应被标记。
    assert all(mask[y][x] == 0 for y in range(0, 4) for x in range(0, 24))


def test_interp_uses_unidirectional_fallback_and_marks_it():
    a, b = _occlusion_pair()
    fi = FrameInterp(8)
    rep = fi.interp(a, b, 0.5, detail=True)
    mask = rep["mask"]
    fallback = rep["fallback"]
    assert len(mask) == 24 and len(fallback) == 24
    marked = [(y, x) for y in range(24) for x in range(24) if mask[y][x]]
    assert marked
    # 每个被标记像素都记录了回退方向（1=A 单向，2=B 单向，3=混合回退）。
    assert all(fallback[y][x] in (1, 2, 3) for (y, x) in marked)
    assert any(fallback[y][x] in (1, 2) for (y, x) in marked)
    # 返回帧全部有限且为 float。
    frame = rep["frame"]
    assert all(math.isfinite(v) for row in frame for v in row)
    # 实例上也保留了可测标记。
    assert fi.last_mask is mask
    assert fi.last_fallback is fallback
    assert abs(sum(rep["weights"]) - 1.0) <= 1e-12


# ---------------------------------------------------------------------------
# 性能：1 万像素 <= 900 ms
# ---------------------------------------------------------------------------


def test_ten_k_pixels_under_900ms():
    w = h = 100
    a = _noise(w, h, seed=3)
    b = _shift(a, 3, 2)
    fi = FrameInterp(4)
    # 预热一次（含任何一次性开销），再计时验收。
    fi.interp(a, b, 0.5)
    t0 = time.perf_counter()
    out = fi.interp(a, b, 0.5)
    elapsed = time.perf_counter() - t0
    assert len(out) == h and len(out[0]) == w
    assert elapsed <= 0.9, (
        f"100x100 interp took {elapsed*1000:.0f} ms > 900 ms"
    )


# ---------------------------------------------------------------------------
# 非法时间 / 非法流场：可区分异常
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_t", [2.0, -0.01, 3, float("nan"),
                                  float("inf"), -float("inf"), "0.5", None])
def test_invalid_time_distinct_error(bad_t):
    fi = FrameInterp(4)
    a = _ramp(6, 6)
    b = _shift(a, 1, 0)
    with pytest.raises(InvalidTimeError) as ei:
        fi.interp(a, b, bad_t)
    assert issubclass(InvalidTimeError, ValueError)
    assert ei.value.code == "invalid_time"


def test_invalid_flow_via_warp():
    fi = FrameInterp(4)
    a = _ramp(4, 4)
    good = [[[0.0, 0.0] for _ in range(4)] for _ in range(4)]
    # 形状错误
    with pytest.raises(InvalidFlowError):
        fi.warp(a, [[[0.0, 0.0]] for _ in range(4)])
    # 非有限分量
    bad_nan = [[[float("nan"), 0.0] for _ in range(4)] for _ in range(4)]
    with pytest.raises(InvalidFlowError):
        fi.warp(a, bad_nan)
    # 单元长度错误
    with pytest.raises(InvalidFlowError):
        fi.warp(a, [[[0.0] for _ in range(4)] for _ in range(4)])
    # 合法流场可用
    out = fi.warp(a, good)
    assert len(out) == 4 and all(isinstance(v, float) for row in out for v in row)


def test_invalid_flow_via_interp_and_cycle():
    fi = FrameInterp(4)
    a = _ramp(6, 6)
    b = _shift(a, 1, 0)
    bad_pair = (
        [[[0.0, 0.0] for _ in range(5)] for _ in range(6)],  # 宽度不符
        [[[0.0, 0.0] for _ in range(6)] for _ in range(6)],
    )
    with pytest.raises(InvalidFlowError):
        fi.interp(a, b, 0.5, flows=bad_pair)
    with pytest.raises(InvalidFlowError):
        fi.cycle_error(a, b, flows=bad_pair)
    with pytest.raises(InvalidFlowError):
        fi.interp(a, b, 0.5, flows=("not", "a", "pair"))


def test_time_and_flow_errors_are_distinguishable():
    fi = FrameInterp(4)
    a = _ramp(4, 4)
    b = _shift(a, 1, 0)
    try:
        fi.interp(a, b, 2.0)
    except InvalidTimeError as te:
        time_err = te
    else:  # pragma: no cover
        pytest.fail("expected InvalidTimeError")
    try:
        fi.warp(a, [[[0.0] for _ in range(4)] for _ in range(4)])
    except InvalidFlowError as fe:
        flow_err = fe
    else:  # pragma: no cover
        pytest.fail("expected InvalidFlowError")
    assert type(time_err) is not type(flow_err)
    assert isinstance(time_err, ValueError) and isinstance(flow_err, ValueError)
    assert time_err.code != flow_err.code


def test_invalid_images_raise_value_error():
    fi = FrameInterp(4)
    with pytest.raises(InvalidImageError):
        fi.interp([[float("nan"), 1.0], [2.0, 3.0]],
                  [[0.1, 0.2], [0.3, 0.4]], 0.5)
    with pytest.raises(InvalidImageError):
        fi.interp([[1, 2], [3]], _ramp(4, 4), 0.5)  # 不规则行
    with pytest.raises(InvalidImageError):
        fi.interp(_ramp(4, 4), _ramp(3, 3), 0.5)  # 形状不一致
    with pytest.raises(ValueError):
        fi.interp([], [], 0.5)


# ---------------------------------------------------------------------------
# 确定性与不可变性
# ---------------------------------------------------------------------------


def test_deterministic_and_non_mutating():
    a = _noise(10, 10, seed=11)
    b = _shift(a, 2, -1)
    a_copy = [row[:] for row in a]
    b_copy = [row[:] for row in b]
    fi1 = FrameInterp(5)
    fi2 = FrameInterp(5)
    r1 = fi1.interp(a, b, 0.37)
    r2 = fi2.interp(a, b, 0.37)
    assert r1 == r2
    assert fi1.flow(a, b) == fi2.flow(a, b)
    assert a == a_copy and b == b_copy


def test_module_level_helpers():
    a = _ramp(8, 8)
    b = _shift(a, 1, 0)
    out = frameinterp.interpolate(a, b, 0.5, iters=4)
    assert isinstance(out, list) and len(out) == 8
    pair = frameinterp.compute_flow(a, b, iters=4)
    assert isinstance(pair, list) and len(pair) == 2
