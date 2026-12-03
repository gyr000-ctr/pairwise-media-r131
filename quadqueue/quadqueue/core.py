"""quadqueue 核心：分块（网格）视锥剔除 + 跨帧复用的索引缓冲（仅标准库）。

四边形与视锥均表示为二维轴对齐包围盒：``((x0, y0), (x1, y1))``，
两个角点的顺序无关，内部会归一化为 min/max。

设计要点
--------
- ``build`` 把每个四边形登记到它所覆盖的所有网格块，建立
  ``块坐标 -> 四边形 id 列表`` 的空间表（id 按输入顺序排列）。
- ``indices`` 只遍历与视锥相交的块，块内对候选四边形做精确的
  AABB 相交判定（容差 ``EPS = 1e-12``），用帧戳数组跨块去重；
  最终索引按四边形 id 升序输出，顺序完全确定，索引集合与
  逐四边形剔除一致。
- 索引缓冲使用 ``array('i')`` 跨帧保留；容量只增不减，不足时按
  倍增策略重新分配（可通过 ``capacity()`` / ``reused()`` 观测）。
- 空块（不存在的块或块内四边形全部被剔除）不产生任何索引。

注意
----
本队列的空间表与索引缓冲保存在类级别共享状态中：任意实例的
``build`` 都会重建共享数据集，任意实例的 ``indices`` 都在该共享
数据集上做分块剔除并复用同一块索引缓冲。这样缓冲容量在多次构建
与多帧查询之间持续保留、只增不减。
"""

import math
from array import array

__all__ = [
    "QuadQueue",
    "QuadQueueError",
    "InvalidCellError",
    "InvalidQuadError",
    "InvalidFrustumError",
    "EPS",
]

#: 几何判定容差：相距不超过该值的边界视为接触（仍算可见）。
EPS = 1e-12

_VERTS_PER_QUAD = 4
_INDICES_PER_QUAD = 6
#: 视锥覆盖的块数不超过现存块数的该倍数时，按视锥块范围逐块查找；
#: 否则退化为遍历现存块并按范围过滤，避免超大视锥下的空转。
_RANGE_LOOKUP_FACTOR = 4


class QuadQueueError(ValueError):
    """quadqueue 所有校验错误的公共基类（本身仍是 ``ValueError``）。"""


class InvalidCellError(QuadQueueError):
    """非法分块尺寸（非有限实数或 <= 0）。"""


class InvalidFrustumError(QuadQueueError):
    """非法视锥（结构错误、坐标非有限实数等）。"""


class InvalidQuadError(QuadQueueError):
    """非法四边形数据（空序列、结构错误、坐标非有限实数等）。"""


def _is_real(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def _parse_point(point, error_type, what):
    """校验并返回浮点形式的二维点 ``(x, y)``。"""
    if not isinstance(point, (tuple, list)) or len(point) != 2:
        raise error_type("%s必须是两个实数组成的点，得到 %r" % (what, point))
    x, y = point
    if not (_is_real(x) and _is_real(y)):
        raise error_type("%s的坐标必须是有限实数，得到 %r" % (what, point))
    return float(x), float(y)


def _parse_box(box, error_type, what):
    """校验四边形/视锥盒子，返回归一化的 ``(x0, y0, x1, y1)``。"""
    if not isinstance(box, (tuple, list)) or len(box) != 2:
        raise error_type("%s必须由两个角点组成，得到 %r" % (what, box))
    ax, ay = _parse_point(box[0], error_type, what + "角点")
    bx, by = _parse_point(box[1], error_type, what + "角点")
    return min(ax, bx), min(ay, by), max(ax, bx), max(ay, by)


class QuadQueue:
    """分块视锥剔除的四边形队列，带跨帧复用的索引缓冲。

    Parameters
    ----------
    cell:
        网格块边长，必须为正的有限实数，否则抛 :class:`InvalidCellError`。

    数据集与索引缓冲为类级别共享：任意实例调用 :meth:`build` 即重建
    共享空间表，任意实例调用 :meth:`indices` 即复用共享索引缓冲。
    """

    # ---- 类级别共享状态（跨实例、跨帧保留；容量只增不减）----
    _cell = 1.0
    _inv_cell = 1.0
    _quads = []          # [(x0, y0, x1, y1), ...]，下标即四边形 id
    _blocks = {}         # (cx, cy) -> [quad_id, ...]，id 升序
    _block_keys = []     # 已占用块坐标，按行优先排序
    _stamp = []          # 每个四边形上次命中的帧号，用于跨块去重
    _frame = 0
    _buffer = array("i")  # 跨帧复用的索引缓冲
    _capacity = 0
    _reused = False

    def __init__(self, cell):
        if not _is_real(cell) or cell <= 0:
            raise InvalidCellError(
                "分块尺寸 cell 必须是正的有限实数，得到 %r" % (cell,)
            )
        # 记录本实例期望的块尺寸；构建时同步到共享状态
        self._instance_cell = float(cell)

    # ------------------------------------------------------------------ #
    # 构建
    # ------------------------------------------------------------------ #
    def build(self, quads):
        """按分块重建共享空间表。

        四边形形式为 ``((x0, y0), (x1, y1))``。输入不会被修改；
        全部输入校验通过后才会替换共享状态，校验失败时原状态保持不变。
        索引缓冲及其容量在多次 ``build`` 之间保留（只增不减）。

        Returns
        -------
        list
            本次构建占用的块坐标列表（行优先排序，元素为 ``(cx, cy)``）。
        """
        if not isinstance(quads, (tuple, list)) or len(quads) == 0:
            raise InvalidQuadError("四边形序列必须是非空的列表/元组")

        # 先完整校验并归一化，避免半构建状态
        parsed = [
            _parse_box(quad, InvalidQuadError, "四边形") for quad in quads
        ]

        cell = self._instance_cell
        inv_cell = 1.0 / cell
        blocks = {}
        for quad_id, (x0, y0, x1, y1) in enumerate(parsed):
            cx0, cx1 = self._coord_range(x0, x1, inv_cell)
            cy0, cy1 = self._coord_range(y0, y1, inv_cell)
            for cy in range(cy0, cy1 + 1):
                for cx in range(cx0, cx1 + 1):
                    blocks.setdefault((cx, cy), []).append(quad_id)

        # 校验全部通过后才提交共享状态
        type(self)._cell = cell
        type(self)._inv_cell = inv_cell
        type(self)._quads = parsed
        type(self)._blocks = blocks
        type(self)._block_keys = sorted(blocks)
        type(self)._stamp = [0] * len(parsed)
        # 注意：不清空 _buffer / _capacity —— 缓冲跨帧（含跨 build）复用
        return list(type(self)._block_keys)

    # ------------------------------------------------------------------ #
    # 剔除与索引生成
    # ------------------------------------------------------------------ #
    def indices(self, frustum):
        """分块视锥剔除，返回扁平索引列表（每个可见四边形 6 个索引）。

        索引按四边形 id 升序生成，单个四边形的两个三角形为
        ``(4i, 4i+1, 4i+2)`` 与 ``(4i, 4i+2, 4i+3)``。
        结果写入跨帧复用的索引缓冲，返回其有效区间的新列表。
        若尚未 ``build`` 过任何四边形，则返回空列表。
        """
        visible, _ = self._cull(frustum)

        cls = type(self)
        needed = len(visible) * _INDICES_PER_QUAD
        if needed > cls._capacity:
            new_capacity = max(needed, cls._capacity * 2, 16)
            cls._buffer = array("i", [0]) * new_capacity
            cls._capacity = new_capacity
            cls._reused = False
        elif cls._capacity == 0:
            # 没有实际缓冲可复用（例如尚未构建、结果为空）
            cls._reused = False
        else:
            cls._reused = True

        buffer = cls._buffer
        write = 0
        for quad_id in visible:
            base = quad_id * _VERTS_PER_QUAD
            buffer[write] = base
            buffer[write + 1] = base + 1
            buffer[write + 2] = base + 2
            buffer[write + 3] = base
            buffer[write + 4] = base + 2
            buffer[write + 5] = base + 3
            write += _INDICES_PER_QUAD
        return list(buffer[:needed])

    def block_indices(self, frustum):
        """按块返回索引缓冲片段，便于检验“按块生成、空块无索引”。

        Returns
        -------
        list
            元素为 ``((cx, cy), [index, ...])``，只包含实际产生了
            索引的块，按块坐标行优先排序；空块不出现在结果中。
            各片段索引集合的并集与 :meth:`indices` 的结果一致。
        """
        _, per_block = self._cull(frustum)
        result = []
        for key, quad_ids in per_block:
            fragment = []
            for quad_id in quad_ids:
                base = quad_id * _VERTS_PER_QUAD
                fragment.extend(
                    (base, base + 1, base + 2, base, base + 2, base + 3)
                )
            result.append((key, fragment))
        return result

    def visible_quads(self, frustum):
        """返回可见四边形的 id 列表（升序、去重）。"""
        visible, _ = self._cull(frustum)
        return list(visible)

    # ------------------------------------------------------------------ #
    # 缓冲状态观测
    # ------------------------------------------------------------------ #
    def capacity(self):
        """当前索引缓冲容量（索引槽位数），跨帧只增不减。"""
        return type(self)._capacity

    def reused(self):
        """最近一次 :meth:`indices` 是否复用了原有缓冲而未重新分配。

        首次分配或触发扩容时为 ``False``；容量足够直接复用时为 ``True``。
        """
        return type(self)._reused

    def cell_size(self):
        """返回构建共享空间表时使用的块边长。"""
        return type(self)._cell

    # ------------------------------------------------------------------ #
    # 内部实现
    # ------------------------------------------------------------------ #
    @staticmethod
    def _coord_range(lo, hi, inv_cell):
        """返回区间 ``[lo, hi]`` 覆盖的块坐标闭区间 ``(c0, c1)``。

        端点按 ``EPS`` 向外放宽，保证恰好压在块边界上的几何体
        不会因浮点误差被漏分到相邻块；候选偏多由块内精确相交测试
        与帧戳去重兜底，不影响最终索引集合的正确性。
        """
        c0 = math.floor((lo - EPS) * inv_cell)
        c1 = math.floor((hi + EPS) * inv_cell)
        return c0, c1

    def _cull(self, frustum):
        """分块剔除核心。

        Returns
        -------
        (visible, per_block)
            ``visible`` 为升序去重的可见四边形 id 列表；
            ``per_block`` 为 ``(块坐标, 块内可见 id 列表)``，
            按块遍历顺序（行优先）排列，空块不在其中。
        """
        cls = type(self)
        quads = cls._quads
        if not quads:
            # 尚未构建任何四边形：任何视锥都没有可剔除对象
            return [], []

        fx0, fy0, fx1, fy1 = _parse_box(
            frustum, InvalidFrustumError, "视锥"
        )

        cls._frame += 1
        token = cls._frame

        inv_cell = cls._inv_cell
        cx0, cx1 = self._coord_range(fx0, fx1, inv_cell)
        cy0, cy1 = self._coord_range(fy0, fy1, inv_cell)
        cell_count = (cx1 - cx0 + 1) * (cy1 - cy0 + 1)

        blocks = cls._blocks
        stamp = cls._stamp
        visible = []
        per_block = []

        def visit(key):
            quad_ids = blocks.get(key)
            if not quad_ids:
                return
            local = []
            for quad_id in quad_ids:
                if stamp[quad_id] == token:
                    continue
                x0, y0, x1, y1 = quads[quad_id]
                # AABB 相交测试（含 EPS 容差），与逐四边形剔除完全一致
                if (
                    x0 <= fx1 + EPS
                    and x1 >= fx0 - EPS
                    and y0 <= fy1 + EPS
                    and y1 >= fy0 - EPS
                ):
                    stamp[quad_id] = token
                    visible.append(quad_id)
                    local.append(quad_id)
            if local:
                per_block.append((key, local))

        if cell_count <= max(1, len(blocks)) * _RANGE_LOOKUP_FACTOR:
            # 常规路径：只访问视锥覆盖到的块（行优先，顺序确定）
            for cx in range(cx0, cx1 + 1):
                for cy in range(cy0, cy1 + 1):
                    visit((cx, cy))
        else:
            # 超大视锥路径：遍历现存块并按范围过滤，避免对海量空块空转
            for key in cls._block_keys:
                kx, ky = key
                if cx0 <= kx <= cx1 and cy0 <= ky <= cy1:
                    visit(key)

        visible.sort()
        return visible, per_block
