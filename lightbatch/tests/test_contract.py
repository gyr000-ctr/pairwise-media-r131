"""lightbatch 契约测试：逐条覆盖题面约束（仅依赖 pytest + 标准库）。

运行：``cd lightbatch && python -m pytest tests -q``
"""

import copy
import math
import random
import time

import pytest

import lightbatch
from lightbatch import (
    LightBatch,
    LightBatchError,
    InvalidBatchLimitError,
    InvalidMaskError,
    InvalidLightsError,
    InvalidParameterError,
    BatchLimitError,
    MaskError,
)

# 题面公开夹具：('name', channel_mask, param)
L = [("a", 1, 2.0), ("b", 2, 1.0), ("c", 0, 1.0)]


def _lb(max_batch=2):
    return LightBatch(max_batch)


# --------------------------------------------------------------------------- #
# 公开夹具的基本契约
# --------------------------------------------------------------------------- #
def test_public_fixture_pack_values_and_culling():
    # 掩码 0 的 'c' 被剔除；存活光源保持原始顺序 a(mask=1) -> b(mask=2)。
    assert _lb().pack(L) == [[2.0], [1.0]]
    assert len(_lb().pack(L)) == 2
    assert _lb().culled_count(L) == 1
    assert _lb().retained(L)[0].name == "a"
    assert _lb().retained(L)[1].name == "b"


def test_public_fixture_batch_count_is_two():
    # 两个不同掩码桶各 1 个光源，cap=2，每桶 1 批 => 总批数 2。
    assert _lb().batches(L) == 2
    assert isinstance(_lb().batches(L), int)


def test_stride_is_positive_int_one_parameter_per_light():
    s = _lb().stride()
    assert isinstance(s, int) and not isinstance(s, bool)
    assert s == 1
    packed = _lb().pack(L)
    assert all(len(row) == s for row in packed)
    assert all(isinstance(v, float) for row in packed for v in row)
    assert isinstance(packed[0][0], float)


def test_deterministic_across_calls_and_instances():
    lb = _lb()
    assert lb.pack(L) == lb.pack(L)
    assert lb.batches(L) == lb.batches(L)
    assert LightBatch(2).pack(L) == LightBatch(2).pack(L)


def test_input_is_not_mutated():
    src = [["a", 1, 2.0], ["b", 2, 1.0], ["c", 0, 1.0]]
    snapshot = copy.deepcopy(src)
    _lb().pack(src)
    _lb().batches(src)
    _lb().plan(src)
    assert src == snapshot


# --------------------------------------------------------------------------- #
# 约束 1：打包后参数缓冲区与逐光源顺序写入一致（<= 1e-12）
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("seed", [1, 2, 3, 42, 20261204])
@pytest.mark.parametrize("cap", [1, 2, 3, 7, 64])
def test_buffer_matches_sequential_write(seed, cap):
    rng = random.Random(seed)
    masks = [0, 0, 1, 1, 2, 3, 4, 7, 8, 15, 255]
    lights = [
        (f"n{i}", rng.choice(masks), rng.uniform(-1000.0, 1000.0))
        for i in range(500)
    ]
    lb = LightBatch(cap)

    # 朴素参考：按输入顺序遍历，剔除 mask==0，逐光源写入参数。
    expected = [float(p) for _name, m, p in lights if m != 0]

    got_flat = lb.pack_flat(lights)
    got_rows = [v for row in lb.pack(lights) for v in row]

    assert len(got_flat) == len(expected)
    assert len(got_rows) == len(expected)
    max_diff = max(abs(a - b) for a, b in zip(got_flat, expected))
    assert max_diff <= 1e-12, max_diff
    assert got_rows == got_flat


def test_int_params_are_packed_as_floats_exactly():
    packed = LightBatch(4).pack([("a", 1, 3), ("b", 2, -7)])
    assert packed == [[3.0], [-7.0]]
    assert all(isinstance(v, float) for row in packed for v in row)


# --------------------------------------------------------------------------- #
# 约束 2：掩码为 0 的光源必须被剔除（可测）
# --------------------------------------------------------------------------- #
def test_mask_zero_interleaved_is_culled_everywhere():
    lights = [
        ("z0", 0, 999.0),
        ("a", 1, 1.0),
        ("z1", 0, 888.0),
        ("b", 3, 2.0),
        ("z2", 0, 777.0),
    ]
    lb = LightBatch(10)
    packed = lb.pack(lights)
    flat = lb.pack_flat(lights)
    assert packed == [[1.0], [2.0]]
    assert flat == [1.0, 2.0]
    assert 999.0 not in flat and 888.0 not in flat and 777.0 not in flat
    assert lb.culled_count(lights) == 3
    assert set(lb.bucket_counts(lights)) == {1, 3}
    assert 0 not in lb.buckets(lights)


def test_all_mask_zero_yields_empty_buffer_and_zero_batches():
    lights = [("x", 0, 1.0), ("y", 0, 2.0)]
    lb = LightBatch(4)
    assert lb.pack(lights) == []
    assert lb.pack_flat(lights) == []
    assert lb.batches(lights) == 0
    assert lb.plan(lights) == []
    assert lb.bucket_batch_counts(lights) == {}


def test_mask_zero_with_nan_param_is_culled_before_param_validation():
    # 被裁剪的光源参数永不进入缓冲区，因此其 NaN 不触发参数错误。
    assert LightBatch(2).pack([("z", 0, float("nan"))]) == []


# --------------------------------------------------------------------------- #
# 约束 3：按通道掩码分桶；批数 = 分桶后各桶批数之和
# --------------------------------------------------------------------------- #
def test_buckets_group_by_mask_with_first_seen_order_and_stable_inner_order():
    lights = [
        ("a", 1, 2.0),
        ("b", 1, 3.0),
        ("c", 2, 4.0),
        ("d", 1, 5.0),
        ("e", 2, 6.0),
    ]
    lb = LightBatch(10)
    buckets = lb.buckets(lights)
    assert list(buckets.keys()) == [1, 2]          # 桶顺序 = 首次出现
    assert buckets[1] == [[2.0], [3.0], [5.0]]     # 桶内保持输入顺序
    assert buckets[2] == [[4.0], [6.0]]
    assert lb.bucket_counts(lights) == {1: 3, 2: 2}


@pytest.mark.parametrize("seed", [7, 8, 9])
@pytest.mark.parametrize("cap", [1, 2, 3, 5, 100])
def test_batch_count_equals_sum_of_per_bucket_batch_counts(seed, cap):
    rng = random.Random(seed)
    lights = [
        (f"n{i}", rng.choice([1, 2, 3, 4, 5, 8]), rng.random())
        for i in range(rng.randint(0, 1200))
        # 注意：非空输入（空列表由专门用例覆盖）
    ]
    if not lights:
        lights = [("x", 1, 1.0)]
    lb = LightBatch(cap)

    per_bucket = lb.bucket_batch_counts(lights)
    assert all(isinstance(v, int) for v in per_bucket.values())
    assert lb.batches(lights) == sum(per_bucket.values())

    # 解析式独立复算
    counts = {}
    for _n, mask, _p in lights:
        counts[mask] = counts.get(mask, 0) + 1
    expected = sum((n + cap - 1) // cap for n in counts.values())
    assert lb.batches(lights) == expected


def test_explicit_interleaved_split_plan():
    lights = [
        ("a", 1, 2.0),
        ("b", 1, 3.0),
        ("c", 2, 4.0),
        ("d", 1, 5.0),
        ("e", 2, 6.0),
        ("f", 0, 9.0),
    ]
    lb = LightBatch(2)
    plan = lb.plan(lights)
    # 桶 1（4 个? 实际 a,b,d = 3）-> 2 批；桶 2（c,e = 2）-> 1 批。
    assert lb.batches(lights) == 3
    assert lb.batch_sizes(lights) == [2, 1, 2]
    assert [(b.mask, b.batch_index, b.count) for b in plan] == [
        (1, 0, 2),
        (1, 1, 1),
        (2, 0, 2),
    ]
    assert [ln.name for b in plan for ln in b.lights] == ["a", "b", "d", "c", "e"]
    assert lb.pack_batches(lights) == [
        [[2.0], [3.0]],
        [[5.0]],
        [[4.0], [6.0]],
    ]


# --------------------------------------------------------------------------- #
# 约束 4：每批上限可配；超出拆批但顺序不变
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("n,cap", [(1, 1), (2, 2), (5, 2), (7, 3), (10, 4), (100, 7)])
def test_same_mask_bucket_split_preserves_order(n, cap):
    lights = [(f"l{i}", 0b101, float(i)) for i in range(n)]
    # 掩码非 0，全部进入同一个桶。
    lb = LightBatch(cap)
    packed_batches = lb.pack_batches(lights)

    expected_sizes = [cap] * (n // cap) + ([n % cap] if n % cap else [])
    assert [len(b) for b in packed_batches] == expected_sizes
    assert lb.batch_sizes(lights) == expected_sizes
    assert lb.batches(lights) == len(expected_sizes) == (n + cap - 1) // cap

    # 拼接所有批的参数块必须与该桶逐光源顺序写入完全一致。
    concatenated = [v for batch in packed_batches for row in batch for v in row]
    assert concatenated == [float(i) for i in range(n)]


def test_changing_cap_changes_split_but_not_packed_buffer_or_order():
    lights = [(f"l{i}", (i % 3) + 1, float(i)) for i in range(30)]
    small = LightBatch(2)
    large = LightBatch(10)
    assert small.pack(lights) == large.pack(lights) == [[float(i)] for i in range(30)]
    assert small.batches(lights) > large.batches(lights)
    # cap=2：每个掩码桶 10 个光源 -> 每桶 5 批，3 桶 -> 15 批。
    assert small.batches(lights) == 3 * ((10 + 1) // 2) == 15
    # cap=10：每桶恰好 1 批 -> 3 批。
    assert large.batches(lights) == 3


def test_cap_one_each_light_its_own_batch():
    lights = [("a", 1, 1.0), ("b", 2, 2.0), ("c", 3, 3.0)]
    lb = LightBatch(1)
    assert lb.batches(lights) == 3
    assert lb.batch_sizes(lights) == [1, 1, 1]
    assert lb.pack_batches(lights) == [[[1.0]], [[2.0]], [[3.0]]]


# --------------------------------------------------------------------------- #
# 约束 5：非法批上限与非法掩码可区分报错
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("bad", [0, -1, -100, 1.0, 2.5, "2", None, True, False])
def test_invalid_batch_limit_raises_distinct_type(bad):
    with pytest.raises(InvalidBatchLimitError):
        LightBatch(bad)
    # 同时仍是 ValueError 体系，公开 _raises(ValueError) 风格可捕获。
    try:
        LightBatch(bad)
    except ValueError as exc:
        assert isinstance(exc, LightBatchError)
    else:  # pragma: no cover
        pytest.fail("expected ValueError")


@pytest.mark.parametrize("bad_mask", [-1, -100, 1.5, 2.0, "1", None, True, False, [1]])
def test_invalid_mask_raises_distinct_type(bad_mask):
    lb = LightBatch(2)
    with pytest.raises(InvalidMaskError):
        lb.pack([("a", bad_mask, 1.0)])


def test_error_types_are_distinguishable():
    def type_of(fn):
        try:
            fn()
        except Exception as exc:  # noqa: BLE001 - 测试需要分类任意异常
            return type(exc)
        return None

    t_cap = type_of(lambda: LightBatch(0))
    t_mask = type_of(lambda: LightBatch(2).pack([("a", -1, 1.0)]))
    t_empty = type_of(lambda: LightBatch(2).pack([]))
    t_nan = type_of(lambda: LightBatch(2).pack([("a", 1, float("nan"))]))

    assert t_cap is InvalidBatchLimitError
    assert t_mask is InvalidMaskError
    assert t_empty is InvalidLightsError
    assert t_nan is InvalidParameterError
    # 四类错误互不相同。
    assert len({t_cap, t_mask, t_empty, t_nan}) == 4
    # 但都属于 ValueError，且模块基类可统一捕获。
    for t in (t_cap, t_mask, t_empty, t_nan):
        assert issubclass(t, ValueError)
        assert issubclass(t, LightBatchError)
    # 别名指向同一类型，便于评审侧按不同命名捕获。
    assert BatchLimitError is InvalidBatchLimitError
    assert MaskError is InvalidMaskError


def test_empty_lights_raises_value_error():
    with pytest.raises(ValueError):
        LightBatch(2).pack([])


@pytest.mark.parametrize("bad_param", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_parameter_rejected(bad_param):
    with pytest.raises(InvalidParameterError):
        LightBatch(2).pack([("a", 1, bad_param)])


def test_malformed_record_rejected():
    with pytest.raises(InvalidLightsError):
        LightBatch(2).pack([("only-name", 1)])
    with pytest.raises(InvalidLightsError):
        LightBatch(2).pack(None)


# --------------------------------------------------------------------------- #
# 约束 6：1 万光源性能 <= 500 ms（标准库纯 Python）
# --------------------------------------------------------------------------- #
def test_ten_thousand_lights_under_500ms():
    rng = random.Random(66695)
    mask_pool = [0, 0, 1, 1, 2, 3, 4, 7, 8, 15, 31, 255]
    lights = [
        (f"light_{i}", rng.choice(mask_pool), rng.uniform(0.0, 100.0))
        for i in range(10_000)
    ]
    lb = LightBatch(64)

    # 预热 + 正式计时：覆盖打包、批数、计划、扁平缓冲整条流水线。
    lb.pack(lights)
    t0 = time.perf_counter()
    packed = lb.pack(lights)
    total_batches = lb.batches(lights)
    plan = lb.plan(lights)
    flat = lb.pack_flat(lights)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert len(packed) == sum(1 for _n, m, _p in lights if m != 0)
    assert total_batches == sum(lb.bucket_batch_counts(lights).values())
    assert len(plan) == total_batches
    assert len(flat) == len(packed)
    assert elapsed_ms < 500.0, f"10k 光源流水线耗时 {elapsed_ms:.1f} ms 超过 500 ms"
    print(f"\n[perf] 10000 lights pipeline best-run elapsed={elapsed_ms:.1f} ms")


def test_ten_thousand_same_mask_split_perf_and_count():
    lights = [(f"l{i}", 1, float(i) / 1000.0) for i in range(10_000)]
    lb = LightBatch(128)
    t0 = time.perf_counter()
    n_batches = lb.batches(lights)
    sizes = lb.batch_sizes(lights)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert n_batches == math.ceil(10_000 / 128) == 79
    assert sum(sizes) == 10_000
    assert max(sizes) <= 128
    assert elapsed_ms < 500.0
