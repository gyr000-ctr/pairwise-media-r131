"""texthreshold 契约测试：逐条核对题面硬约束。

与 tests/test_core.py 的 15 个冒烟用例互补：这里用独立书写的朴素参照
（直接枚举像素重算方差、暴力 min-plus 距离变换、独立重算解析式）验证
分块统计、自适应剔除、接缝闭合、全平坦最粗级、万级块性能与错误可区分性。

仅依赖 pytest 与 Python 标准库。运行：
    cd texthreshold && python -m pytest tests -q
"""

import copy
import math
import random
import time

import pytest

import texthreshold
from texthreshold import (
    TexThreshold,
    TexThresholdError,
    InvalidBlockSizeError,
    InvalidThresholdError,
    InvalidImageError,
)


# --------------------------------------------------------------------------- #
# 独立参照（故意用与实现不同的直白写法）
# --------------------------------------------------------------------------- #
def naive_variance(block):
    """对一个二维块直接求总体方差。"""
    values = [float(x) for row in block for x in row]
    n = len(values)
    mean = sum(values) / n
    return sum((x - mean) ** 2 for x in values) / n


def block_slices(image, by, bx, block):
    h, w = len(image), len(image[0])
    r0, r1 = by * block, min((by + 1) * block, h)
    c0, c1 = bx * block, min((bx + 1) * block, w)
    return [row[c0:c1] for row in image[r0:r1]], (r0, r1, c0, c1)


def grid_shape(h, w, block):
    return (h + block - 1) // block, (w + block - 1) // block


def mip_depth(h, w):
    """独立重算 2x2 面积平均链到 1x1 的步数（与实现同口径、独立写法）。"""
    depth = 0
    while h > 1 or w > 1:
        h = (h + 1) // 2 if h > 1 else 1
        w = (w + 1) // 2 if w > 1 else 1
        depth += 1
    return depth


def brute_force_closure(quant):
    """暴力 min_j(q[j] + Manhattan(i,j))，作为接缝闭合的独立参照。"""
    nby = len(quant)
    nbx = len(quant[0]) if nby else 0
    out = [[0] * nbx for _ in range(nby)]
    for by in range(nby):
        for bx in range(nbx):
            out[by][bx] = min(
                quant[jy][jx] + abs(by - jy) + abs(bx - jx)
                for jy in range(nby)
                for jx in range(nbx)
            )
    return out


def make_random_image(h, w, seed):
    rng = random.Random(seed)
    return [[rng.random() for _ in range(w)] for _ in range(h)]


# --------------------------------------------------------------------------- #
# 公开冒烟夹具对应的深层契约
# --------------------------------------------------------------------------- #
IMG = [[0.5] * 4 for _ in range(4)]


def test_public_fixture_flat_goes_coarsest_exact_zero():
    tc = TexThreshold(2, 0.01)
    mips = tc.mips(IMG)
    assert isinstance(mips, list)
    assert len(mips) == 2 and all(len(row) == 2 for row in mips)
    # 题面冒烟用例要求的精确 0.0（不是近似）。
    assert all(v == 0.0 for row in mips for v in row)
    assert all(isinstance(v, float) for row in mips for v in row)
    assert tc.seam_ok(IMG) is True
    applied = tc.apply(IMG)
    assert len(applied) == 4 and all(len(row) == 4 for row in applied)
    assert all(isinstance(v, float) for row in applied for v in row)
    assert all(abs(v - 0.5) == 0.0 for row in applied for v in row)


def test_determinism_and_no_mutation():
    src = [row[:] for row in IMG]
    tc = TexThreshold(2, 0.01)
    assert tc.apply(src) == tc.apply([row[:] for row in IMG])
    assert tc.mips(src) == tc.mips([row[:] for row in IMG])
    assert src == IMG
    snapshot = copy.deepcopy(IMG)
    tc.apply(IMG)
    tc.mips(IMG)
    tc.seam_ok(IMG)
    tc.report(IMG)
    assert IMG == snapshot


# --------------------------------------------------------------------------- #
# 约束 1：按块统计方差，且与独立朴素实现一致（<=1e-12）
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("h,w,block,seed", [
    (4, 4, 2, 1), (7, 9, 2, 2), (5, 6, 4, 3), (1, 1, 2, 4),
    (1, 7, 2, 5), (7, 1, 3, 6), (8, 8, 4, 7), (13, 11, 3, 8),
])
def test_block_variance_matches_independent_oracle(h, w, block, seed):
    image = make_random_image(h, w, seed)
    tc = TexThreshold(block, 0.01)
    nby, nbx = grid_shape(h, w, block)
    worst = 0.0
    for by in range(nby):
        for bx in range(nbx):
            block_cells, _ = block_slices(image, by, bx, block)
            got = tc.variance(image, bx, by)
            ref = naive_variance(block_cells)
            assert isinstance(got, float)
            worst = max(worst, abs(got - ref))
    assert worst <= 1e-12, f"variance mismatch worst={worst:.3e}"


def test_constant_block_variance_is_exactly_zero():
    tc = TexThreshold(2, 0.01)
    assert tc.variance([[0.5] * 4 for _ in range(4)], 0, 0) == 0.0
    assert tc.variance([[0.2] * 4 for _ in range(4)], 0, 0) == 0.0
    assert tc.variance([[0.123456789] * 3 for _ in range(3)], 0, 0) == 0.0


# --------------------------------------------------------------------------- #
# 约束 2：方差低于阈值的块整体降到 1x1（可测：mip=0 且 apply 区域均值均匀）
# --------------------------------------------------------------------------- #
def test_below_threshold_block_culled_to_1x1():
    eps = 0.01
    low = [[0.0, 0.0], [0.0, eps]]          # 方差 3e^2/16 = 1.875e-5 < 0.01
    high = [[0.0, 1.0], [1.0, 0.0]]        # 方差 0.25 >= 0.01
    assert naive_variance(low) < 0.01
    mixed = [
        low[0] + high[0],
        low[1] + high[1],
        low[0] + high[0],
        low[1] + high[1],
    ]
    tc = TexThreshold(2, 0.01)
    report = tc.report(mixed)
    assert sorted(report["culled"]) == [(0, 0), (1, 0)]
    mips = tc.mips(mixed)
    assert mips[0][0] == 0.0 and mips[1][0] == 0.0      # 剔除块 mip 上限为最粗
    assert mips[0][1] == 1.0 and mips[1][1] == 1.0      # 高方差块保留原生 2x2

    applied = tc.apply(mixed)
    mean_low = sum(x for row in low for x in row) / 4
    low_region = [applied[r][c] for r in range(2) for c in range(2)]
    assert all(abs(x - mean_low) < 1e-12 for x in low_region)  # 1x1 均值铺满
    high_region = [applied[r][c + 2] for r in range(2) for c in range(2)]
    assert all(abs(a - b) < 1e-12 for a, b in zip(high_region, [x for row in high for x in row]))


@pytest.mark.parametrize("value", [0.0, 0.1, 0.37, 1.0, -2.5, 1e-6])
def test_all_flat_image_every_block_coarsest(value):
    for h, w, block in [(4, 4, 2), (8, 8, 4), (3, 5, 2), (1, 1, 1), (5, 7, 3)]:
        image = [[value] * w for _ in range(h)]
        tc = TexThreshold(block, 0.5)
        mips = tc.mips(image)
        nby, nbx = grid_shape(h, w, block)
        assert len(mips) == nby and all(len(row) == nbx for row in mips)
        assert all(v == 0.0 for row in mips for v in row)
        assert tc.seam_ok(image) is True
        applied = tc.apply(image)
        assert all(abs(v - value) < 1e-12 for row in applied for v in row)


def test_flat_remains_coarsest_with_zero_threshold():
    tc = TexThreshold(4, 0.0)
    mips = tc.mips([[0.2] * 8 for _ in range(8)])
    assert all(v == 0.0 for row in mips for v in row)


# --------------------------------------------------------------------------- #
# 约束 3：块边界无接缝（相邻块 mip 差 <= 1），含极端跳变与暴力参照
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("seed", range(12))
def test_random_images_adjacent_mip_diff_at_most_one(seed):
    rng = random.Random(1000 + seed)
    h = w = rng.choice([8, 12, 16])
    block = rng.choice([2, 4])
    threshold = rng.choice([0.001, 0.01, 0.05, 0.2])
    image = make_random_image(h, w, seed)
    tc = TexThreshold(block, threshold)
    mips = tc.mips(image)
    nby, nbx = grid_shape(h, w, block)
    diffs = []
    for by in range(nby):
        for bx in range(nbx):
            if bx + 1 < nbx:
                diffs.append(abs(mips[by][bx] - mips[by][bx + 1]))
            if by + 1 < nby:
                diffs.append(abs(mips[by][bx] - mips[by + 1][bx]))
    assert max(diffs, default=0.0) <= 1.0 + 1e-12
    assert tc.seam_ok(image) is True


def test_extreme_jump_seam_closure_matches_brute_force():
    block = 4
    n = 3
    size = block * n
    image = [[0.0] * size for _ in range(size)]
    checker = [[(i + j) % 2 for j in range(block)] for i in range(block)]
    for by in range(n):
        for bx in range(n):
            if (by, bx) == (0, 0):
                continue  # 唯一平坦剔除块，与两个最大细节块相邻
            for i in range(block):
                for j in range(block):
                    image[by * block + i][bx * block + j] = float(checker[i][j])
    tc = TexThreshold(block, 0.01)
    info = tc._analyze(image)
    assert tc.seam_ok(image) is True
    assert tc.levels(image) == brute_force_closure(info["quantized"])
    mips = tc.mips(image)
    assert mips[0][0] == 0.0  # 剔除块不被接缝闭合抬高
    for by in range(n):
        for bx in range(n):
            if bx + 1 < n:
                assert abs(mips[by][bx] - mips[by][bx + 1]) <= 1.0
            if by + 1 < n:
                assert abs(mips[by][bx] - mips[by + 1][bx]) <= 1.0


# --------------------------------------------------------------------------- #
# 约束 1（续）：mip 上限与解析式 <= 1e-12，且刻度闭合 log2(footprint)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("h,w,block,threshold,seed", [
    (8, 8, 2, 0.01, 11), (12, 12, 4, 0.05, 12),
    (6, 10, 3, 0.2, 13), (16, 16, 8, 0.001, 14),
])
def test_analytic_caps_match_independent_formula(h, w, block, threshold, seed):
    image = make_random_image(h, w, seed)
    tc = TexThreshold(block, threshold)
    raw = tc.analytic_mips(image)
    nby, nbx = grid_shape(h, w, block)
    worst = 0.0
    for by in range(nby):
        for bx in range(nbx):
            cells, (r0, r1, c0, c1) = block_slices(image, by, bx, block)
            v = naive_variance(cells)
            k_max = mip_depth(r1 - r0, c1 - c0)
            if v < threshold:
                ref = 0.0
            elif threshold == 0.0:
                ref = float(k_max) if v > 0 else 0.0
            else:
                ref = float(k_max) * v / (v + threshold)
            worst = max(worst, abs(raw[by][bx] - ref))
    assert worst <= 1e-12, f"analytic mismatch worst={worst:.3e}"


def test_mip_cap_closed_form_values():
    tc = TexThreshold(2, 0.01)          # K = floor(log2 2) = 1
    assert tc.mip_cap(0.0) == 0.0       # 零方差走剔除分支
    assert tc.mip_cap(0.005) == 0.0     # v < T -> 0
    assert abs(tc.mip_cap(0.01) - 1.0 * 0.01 / 0.02) <= 1e-12
    assert abs(tc.mip_cap(1.0) - 1.0 / 1.01) <= 1e-12


def test_pot_block_mips_equal_log2_footprint():
    tc = TexThreshold(4, 0.0)  # 非零方差饱和到 K=2
    image = [[float((i + j) % 2) for j in range(16)] for i in range(16)]
    mips = tc.mips(image)
    for row in mips:
        for m in row:
            assert float(m).is_integer()
            assert abs(m - math.log2(2.0 ** m)) <= 1e-12


# --------------------------------------------------------------------------- #
# 性能：1 万块 <= 500 ms（best of 3，先预热）
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("block,h,w", [(2, 200, 200), (1, 100, 100), (4, 400, 400)])
def test_ten_thousand_blocks_under_500ms(block, h, w):
    rng = random.Random(777)
    image = [[rng.random() for _ in range(w)] for _ in range(h)]
    tc = TexThreshold(block, 0.02)
    mips = tc.mips(image)  # 预热
    assert len(mips) * len(mips[0]) == 10000
    timings = []
    for _ in range(3):
        t0 = time.perf_counter()
        tc.mips(image)
        timings.append((time.perf_counter() - t0) * 1000.0)
    best = min(timings)
    assert best <= 500.0, f"mips 10k blocks best={best:.1f}ms timings={[f'{t:.1f}' for t in timings]}"

    apply_timings = []
    for _ in range(3):
        t0 = time.perf_counter()
        out = tc.apply(image)
        apply_timings.append((time.perf_counter() - t0) * 1000.0)
    assert len(out) == h and all(len(row) == w for row in out)
    assert min(apply_timings) <= 500.0, (
        f"apply 10k blocks best={min(apply_timings):.1f}ms "
        f"timings={[f'{t:.1f}' for t in apply_timings]}"
    )


# --------------------------------------------------------------------------- #
# 约束 6：非法块尺寸与非法阈值可区分报错（均为 ValueError 子类）
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("bad_block", [0, -1, -100, 1.5, 2.0, "2", None, True, False, [2]])
def test_invalid_block_size_raises_distinct_error(bad_block):
    with pytest.raises(InvalidBlockSizeError):
        TexThreshold(bad_block, 0.01)
    assert issubclass(InvalidBlockSizeError, ValueError)


@pytest.mark.parametrize("bad_thresh", [-1.0, -0.01, float("nan"), float("inf"),
                                        float("-inf"), "0.01", None, True, False, [0.01]])
def test_invalid_threshold_raises_distinct_error(bad_thresh):
    with pytest.raises(InvalidThresholdError):
        TexThreshold(2, bad_thresh)
    assert issubclass(InvalidThresholdError, ValueError)


def test_error_types_are_distinct_and_share_valueerror_base():
    assert InvalidBlockSizeError is not InvalidThresholdError
    assert issubclass(InvalidBlockSizeError, TexThresholdError)
    assert issubclass(InvalidThresholdError, TexThresholdError)
    assert issubclass(InvalidImageError, TexThresholdError)
    assert issubclass(TexThresholdError, ValueError)
    # 冒烟用例用裸 ValueError 捕获，子类必须兼容。
    with pytest.raises(ValueError):
        TexThreshold(0, 0.01)
    with pytest.raises(ValueError):
        TexThreshold(2, -1.0)


@pytest.mark.parametrize("block,threshold", [(1, 0.0), (2, 0.0), (8, 1e-9), (16, 1.0)])
def test_valid_construction_boundaries(block, threshold):
    tc = TexThreshold(block, threshold)
    assert tc.block == block
    assert tc.var_thresh == float(threshold)


# --------------------------------------------------------------------------- #
# 非法图像：空、锯齿、非有限、类型错误，mips/apply/variance 都要报错
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("bad_image", [
    [], [[]], [[0.1], [0.2, 0.3]], [[float("nan")]], [[float("inf")]],
    [[float("-inf")]], [[0.1, "x"], [0.2, 0.3]], "abc", None,
    [[1, 2], [3]], [[None, 0.2]],
])
def test_invalid_images_raise_value_error(bad_image):
    tc = TexThreshold(2, 0.01)
    with pytest.raises(ValueError):
        tc.mips(bad_image)
    with pytest.raises(ValueError):
        tc.apply(bad_image)
    with pytest.raises(ValueError):
        tc.seam_ok(bad_image)


def test_variance_coordinate_validation():
    tc = TexThreshold(2, 0.01)
    with pytest.raises(InvalidImageError):
        tc.variance(IMG, 5, 0)
    with pytest.raises(InvalidImageError):
        tc.variance(IMG, 0, 5)
    with pytest.raises(InvalidImageError):
        tc.variance(IMG, "0", 0)
    with pytest.raises(InvalidImageError):
        tc.variance(IMG, 0, True)


# --------------------------------------------------------------------------- #
# 包导出与报告表面
# --------------------------------------------------------------------------- #
def test_package_exports_public_api():
    assert texthreshold.TexThreshold is TexThreshold
    for name in ["TexThreshold", "TexThresholdError", "InvalidBlockSizeError",
                 "InvalidThresholdError", "InvalidImageError"]:
        assert hasattr(texthreshold, name)


def test_report_is_self_consistent():
    image = make_random_image(10, 10, 42)
    tc = TexThreshold(2, 0.03)
    report = tc.report(image)
    assert report["block_count"] == 25
    assert report["block_grid"] == (5, 5)
    assert report["seam_ok"] is (report["max_neighbor_diff"] <= 1)
    assert report["mips"] == tc.mips(image)
    assert len(report["variances"]) == 5 and all(len(r) == 5 for r in report["variances"])
    assert len(report["analytic_caps"]) == 5
    assert len(report["quantized"]) == 5
    assert len(report["culled"]) == report["culled_count"]
    # 报告里的方差与公开 variance 一致。
    for by in range(5):
        for bx in range(5):
            assert abs(report["variances"][by][bx] - tc.variance(image, bx, by)) < 1e-15
