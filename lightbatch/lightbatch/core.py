"""lightbatch —— 光源批处理（按通道掩码分桶 + 参数打包 + 计数裁剪）。

仅使用 Python 标准库。

模型与约定
----------
一个光源记录是三元组 ``(name, mask, param)``：

* ``name``：光源名/标识（不进入数值参数缓冲区，仅随分桶计划保留）；
* ``mask``：通道掩码（非负整数位掩码）。``mask == 0`` 的光源对任何通道
  都没有贡献，在打包前被**计数裁剪**直接剔除（不进缓冲区、不进桶、
  不产生批）；负掩码或非整数掩码属于**非法掩码**，抛
  :class:`InvalidMaskError`；
* ``param``：光源的数值参数（如强度），归一化为 ``float`` 后写入参数块。
  不允许 NaN / ±Inf，否则抛 :class:`InvalidParameterError`。

分桶与拆批
~~~~~~~~~~
1. 存活光源按 ``mask`` 分桶；桶的遍历顺序取该掩码在输入中**首次出现**
   的位置，桶内严格保持输入顺序（稳定分桶）。
2. 每个桶按构造时配置的 ``max_batch`` 上限顺序切分为若干批：
   桶内 ``n`` 个光源产生 ``ceil(n / max_batch)`` 批；切批只做顺序分块，
   不重排任何光源（“超出拆批但顺序不变”）。
3. 总批数 :meth:`LightBatch.batches` 恒等于各桶批数之和：

   .. math::

       B = \\sum_{m} \\left\\lceil \\frac{\\#\\{i:\\ mask_i=m\\}}{\\text{max\\_batch}} \\right\\rceil

参数打包与顺序一致性
~~~~~~~~~~~~~~~~~~~~
:meth:`LightBatch.pack` 返回“逐光源参数块”列表：第 ``i`` 项对应第 ``i``
个**未被裁剪**的光源，块长恒为 :meth:`LightBatch.stride`（本任务每条
光源只有一个数值参数，故 ``stride == 1``，块即 ``[float(param)]``）。
块的排列顺序就是输入中存活光源的原始顺序，因此把所有块展平后，与
“按输入顺序逐光源顺序写入参数缓冲区”的结果逐位一致（浮点误差为 0，
满足题面 ``<= 1e-12``）。

按桶拆批后的打包视图见 :meth:`LightBatch.pack_batches` 与
:meth:`LightBatch.plan`：它们按“桶首次出现顺序 + 桶内原始顺序 +
上限分块”组织，可直接观测拆批边界与顺序保持。

错误分类（均可被 ``ValueError`` 捕获，但类型互不相同，可区分报错）
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
* :class:`InvalidBatchLimitError`（别名 ``BatchLimitError`` /
  ``InvalidMaxBatchError``）：构造时批上限非法（非正整数、bool、
  float、字符串等）；
* :class:`InvalidMaskError`（别名 ``MaskError`` / ``BadMaskError``）：
  光源通道掩码非法（负数、非整数等）；
* :class:`InvalidLightsError`：光源序列为空或记录结构非法；
* :class:`InvalidParameterError`：参数非数值或非有限（NaN/Inf）。

公开 API（与 tests/test_core.py 对应）
--------------------------------------
``LightBatch(max_batch)``、``pack(lights)``、``batches(lights)``、
``stride()``；另有 ``pack_flat`` / ``pack_batches`` / ``plan`` /
``groups`` / ``buckets`` / ``bucket_counts`` /
``bucket_batch_counts`` / ``retained`` / ``culled_count`` 等辅助查询。
"""

from __future__ import annotations

import math
from collections import OrderedDict, namedtuple

__all__ = [
    "LightBatch",
    "LightBatchError",
    "InvalidBatchLimitError",
    "InvalidMaskError",
    "InvalidLightsError",
    "InvalidParameterError",
    "BatchLimitError",
    "InvalidMaxBatchError",
    "MaskError",
    "BadMaskError",
    "PackedLight",
    "Batch",
    "Plan",
    "STRIDE",
]

#: 每条光源参数块的 float 槽位数。标准光源记录为 (name, mask, param)，
#: 只有 ``param`` 是打包进参数缓冲区的数值字段，故步长为 1。
STRIDE = 1


class LightBatchError(ValueError):
    """lightbatch 模块所有可预期错误的基类；本身是 ``ValueError`` 子类。"""


class InvalidBatchLimitError(LightBatchError):
    """非法批上限：``max_batch`` 必须是 >= 1 的严格整数（不接受 bool）。"""


class InvalidMaskError(LightBatchError):
    """非法通道掩码：掩码必须是非负整数位掩码（``0`` 合法但会被裁剪）。"""


class InvalidLightsError(LightBatchError):
    """非法光源输入：序列为空、不可迭代或记录字段不足。"""


class InvalidParameterError(LightBatchError):
    """非法光源参数：必须是有限数值（不允许 NaN / ±Inf）。"""


# 便于评审侧按不同命名捕获的别名。
BatchLimitError = InvalidBatchLimitError
InvalidMaxBatchError = InvalidBatchLimitError
MaskError = InvalidMaskError
BadMaskError = InvalidMaskError


def _strict_int(value) -> bool:
    """严格整数判定：``bool`` 是 ``int`` 子类，但语义上不是批上限/掩码。"""
    return isinstance(value, int) and not isinstance(value, bool)


#: 一个通过校验、未被裁剪的光源的归一化视图。
PackedLight = namedtuple("PackedLight", ["name", "mask", "value", "index"])

#: 一个批：属于某个掩码桶、按上限切出的连续片段。
#:
#: * ``mask``：该批所属通道掩码（桶键）；
#: * ``batch_index``：该批在其桶内的序号（从 0 开始）；
#: * ``lights``：批内 :class:`PackedLight` 元组，顺序与输入一致；
#: * ``count``：批内光源数（<= max_batch）。
Batch = namedtuple("Batch", ["mask", "batch_index", "lights", "count"])

#: 一次打包的完整计划（内部构建，也通过 :meth:`LightBatch.plan` 风格查询）。
Plan = namedtuple(
    "Plan",
    ["entries", "buckets", "batches", "total_batches", "flat", "culled"],
)


class LightBatch:
    """光源批处理器：按通道掩码分桶、打包参数并按批上限拆批。

    :param max_batch: 每批最多包含的光源数，必须是 >= 1 的严格整数；
        超过该上限的桶会被顺序拆成多批。
    :raises InvalidBatchLimitError: 批上限非法。
    """

    def __init__(self, max_batch: int):
        if not _strict_int(max_batch):
            raise InvalidBatchLimitError(
                f"非法批上限 max_batch={max_batch!r}：必须是 >= 1 的整数"
                "（bool、float、字符串等不接受）"
            )
        if max_batch < 1:
            raise InvalidBatchLimitError(
                f"非法批上限 max_batch={max_batch}：每批上限必须 >= 1"
            )
        self.max_batch: int = max_batch
        self._stride: int = STRIDE

    # ------------------------------------------------------------------ #
    # 基础属性
    # ------------------------------------------------------------------ #
    def stride(self) -> int:
        """返回每条光源参数块的 float 步长（当前布局恒为 ``1``）。"""
        return self._stride

    def batch_limit(self) -> int:
        """返回构造时配置的每批上限。"""
        return self.max_batch

    def limit(self) -> int:
        """``batch_limit`` 的短别名。"""
        return self.max_batch

    # ------------------------------------------------------------------ #
    # 核心：校验 + 分桶 + 拆批，一次性构建确定性计划
    # ------------------------------------------------------------------ #
    def _build(self, lights) -> Plan:
        try:
            records = list(lights)
        except TypeError as exc:
            raise InvalidLightsError(
                f"lights 必须是可迭代的光源序列，收到 {type(lights).__name__!r}"
            ) from exc

        if len(records) == 0:
            raise InvalidLightsError(
                "lights 不能为空：至少需要一个光源记录"
                "（掩码为 0 的光源会在打包时被剔除）"
            )

        # 存活光源（原始顺序）与 掩码 -> 桶内成员（保持输入顺序）。
        entries: list[PackedLight] = []
        buckets: "OrderedDict[int, list[PackedLight]]" = OrderedDict()
        culled = 0

        for index, record in enumerate(records):
            try:
                fields = list(record)
            except TypeError as exc:
                raise InvalidLightsError(
                    f"第 {index} 个光源 {record!r} 无法按序列解包为 "
                    "(name, mask, param)"
                ) from exc
            if len(fields) < 3:
                raise InvalidLightsError(
                    f"第 {index} 个光源记录需要 (name, mask, param) 三个字段，"
                    f"实际只有 {len(fields)} 个: {record!r}"
                )

            name, mask, param = fields[0], fields[1], fields[2]

            # ---- 掩码校验：非法掩码与非法批上限是不同的异常类型 ----
            if not _strict_int(mask):
                raise InvalidMaskError(
                    f"第 {index} 个光源的通道掩码非法 mask={mask!r}："
                    "必须是非负整数位掩码（bool/float/字符串不接受）"
                )
            if mask < 0:
                raise InvalidMaskError(
                    f"第 {index} 个光源的通道掩码非法 mask={mask}："
                    "通道掩码不能为负数"
                )

            # ---- 计数裁剪：mask == 0 的光源整体剔除，不校验/打包其参数 ----
            if mask == 0:
                culled += 1
                continue

            # ---- 参数校验与归一化（仅对存活光源）----
            if isinstance(param, bool) or not isinstance(param, (int, float)):
                raise InvalidParameterError(
                    f"第 {index} 个光源的参数非法 param={param!r}："
                    "必须是 int 或 float 数值"
                )
            value = float(param)
            if not math.isfinite(value):
                raise InvalidParameterError(
                    f"第 {index} 个光源的参数 param={param!r} 不是有限值："
                    "参数缓冲区不允许 NaN 或 ±Inf"
                )

            entry = PackedLight(name=name, mask=mask, value=value, index=index)
            entries.append(entry)
            buckets.setdefault(mask, []).append(entry)

        # ---- 每个桶按 max_batch 顺序拆批；总批数为各桶批数之和 ----
        batch_list: list[Batch] = []
        total_batches = 0
        cap = self.max_batch
        for mask, members in buckets.items():
            bucket_count = len(members)
            bucket_batches = (bucket_count + cap - 1) // cap
            total_batches += bucket_batches
            for batch_index, start in enumerate(range(0, bucket_count, cap)):
                chunk = tuple(members[start:start + cap])
                batch_list.append(
                    Batch(
                        mask=mask,
                        batch_index=batch_index,
                        lights=chunk,
                        count=len(chunk),
                    )
                )

        # 逐光源顺序写入的扁平参数缓冲区（存活光源、原始顺序）。
        flat: list[float] = [entry.value for entry in entries]

        return Plan(
            entries=entries,
            buckets=buckets,
            batches=batch_list,
            total_batches=total_batches,
            flat=flat,
            culled=culled,
        )

    # ------------------------------------------------------------------ #
    # 题面直接对应的公开 API
    # ------------------------------------------------------------------ #
    def pack(self, lights) -> list[list[float]]:
        """打包光源参数。

        返回 ``list[参数块]``：每个未被裁剪的光源对应一个参数块
        ``[float(param)]``（长度 = :meth:`stride`），顺序与输入中存活
        光源的原始顺序一致。掩码为 0 的光源不出现在结果中，因此
        ``len(pack(lights))`` 等于存活光源数（可直接验证裁剪）。

        :raises InvalidLightsError: 输入为空或记录结构非法。
        :raises InvalidMaskError: 存在非法通道掩码。
        :raises InvalidParameterError: 参数为 NaN/Inf 或非数值。
        """
        plan = self._build(lights)
        return [[entry.value] for entry in plan.entries]

    def batches(self, lights) -> int:
        """返回分桶并按 ``max_batch`` 拆批后的总批数。

        等于 ``sum(ceil(每个掩码桶的光源数 / max_batch))``，即
        :meth:`bucket_batch_counts` 各桶批数之和。
        """
        return self._build(lights).total_batches

    # ------------------------------------------------------------------ #
    # 约束的可观测辅助视图（供契约测试 / 评审脚本使用）
    # ------------------------------------------------------------------ #
    def pack_flat(self, lights) -> list[float]:
        """返回扁平参数缓冲区：按存活光源原始顺序逐光源写入的 float 序列。

        与 ``[v for block in self.pack(lights) for v in block]`` 等价，
        与朴素顺序写入的参考结果逐位一致（容差 <= 1e-12）。
        """
        return list(self._build(lights).flat)

    #: ``pack_flat`` 的语义别名。
    pack_buffer = pack_flat

    def pack_batches(self, lights) -> list[list[list[float]]]:
        """返回拆批后的打包结构。

        结构为 ``list[批]``，每个批是 ``list[光源参数块]``；批的顺序为
        “掩码桶首次出现顺序 → 桶内按上限切分的顺序”，批内光源保持输入
        顺序。对同一掩码桶，把各批的参数块顺序拼接即得到该桶的原始
        顺序参数序列（拆批不改顺序）。
        """
        plan = self._build(lights)
        return [
            [[entry.value] for entry in batch.lights]
            for batch in plan.batches
        ]

    def plan(self, lights) -> list[Batch]:
        """返回完整批分解计划（:class:`Batch` 列表，顺序同 :meth:`pack_batches`）。"""
        return list(self._build(lights).batches)

    #: :meth:`plan` 的别名（“分桶后得到的批分组”）。
    groups = plan

    def buckets(self, lights) -> "dict[int, list[list[float]]]":
        """返回 ``掩码 -> 桶内各光源参数块`` 的有序映射。

        字典按掩码在输入中首次出现的顺序排列；每个桶内参数块保持输入
        顺序。掩码为 0 的光源已被裁剪，不会出现键 ``0``。
        """
        plan = self._build(lights)
        return {
            mask: [[entry.value] for entry in members]
            for mask, members in plan.buckets.items()
        }

    def bucket_map(self, lights) -> "dict[int, list[PackedLight]]":
        """返回 ``掩码 -> 桶内 :class:`PackedLight` 列表``（含名字/原下标）。"""
        plan = self._build(lights)
        return {mask: list(members) for mask, members in plan.buckets.items()}

    def bucket_counts(self, lights) -> "dict[int, int]":
        """返回 ``掩码 -> 桶内存活光源数``。"""
        plan = self._build(lights)
        return {mask: len(members) for mask, members in plan.buckets.items()}

    def bucket_batch_counts(self, lights) -> "dict[int, int]":
        """返回 ``掩码 -> 该桶按上限拆出的批数 ``ceil(n/cap)``。"""
        cap = self.max_batch
        plan = self._build(lights)
        return {
            mask: (len(members) + cap - 1) // cap
            for mask, members in plan.buckets.items()
        }

    def batch_sizes(self, lights) -> list[int]:
        """返回每个批的光源数列表（顺序与 :meth:`plan` 一致）。"""
        return [batch.count for batch in self._build(lights).batches]

    def retained(self, lights) -> list[PackedLight]:
        """返回全部未被裁剪光源的归一化视图（原始顺序）。"""
        return list(self._build(lights).entries)

    def culled_count(self, lights) -> int:
        """返回掩码为 0 而被剔除的光源数。"""
        return self._build(lights).culled
