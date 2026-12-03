"""texthreshold：纹理阈值（分块统计 + 自适应剔除 + 块间接缝约束）。

仅使用 Python 标准库。

模型与约定
----------
* 图像 ``image`` 是行优先的二维矩阵 ``list[list[float]]``：非空、矩形、
  每个单元都是有限实数。
* 构造参数 ``block`` 是正方形统计块的边长 ``B``（严格正整数，bool 非法）；
  图像边缘不足一个块的部分按边界裁剪，因此块网格为
  ``nby = ceil(H / B)`` 行、``nbx = ceil(W / B)`` 列。
* 块坐标 ``(bx, by)`` 中 ``bx`` 是块列号（x 方向），``by`` 是块行号
  （y 方向），均从 0 开始；``variance(image, bx, by)`` 返回该块的
  总体方差（除以块内像素数 n，而非 n-1），Welford 单遍稳定计算。
* ``mips(image)`` 返回与块网格同形的浮点矩阵，元素是每个块最终采用的
  mip 上限，刻度取“从最粗 1x1 起编号”的 LOD 指数（每块的级数上限
  等于该块区域 2x2 面积平均链到达 1x1 的步数）：

  - ``0.0`` 表示该块整体降到 1x1（最粗级，块内输出为块均值）；
  - 对边长为 ``2**K`` 的完整块，``m = k`` 对应保留 ``2**k x 2**k`` 的
    块内 footprint，即 ``m == math.log2(footprint 边长)``，与解析式
    ``log2(scale)`` 精确闭合；
  - 取值为整数刻度的浮点形式（``0.0``、``1.0``、...）。

自适应决策流水线（每块）：

1. 统计方差 ``v``；
2. 硬性剔除：``v < var_thresh`` 的块直接钉到 ``m = 0``（整体 1x1）；
3. 其余块用闭式响应曲线得到连续目标
   ``raw = Kc * v / (v + T)``（``Kc`` 为该块实际 mip 链深度，
   ``T = var_thresh``），再四舍五入量化到离散级 ``q ∈ [0, Kc]``；
4. 接缝闭合：在块网格上做 Manhattan 距离变换
   ``L[i] = min_j (q[j] + |i-j|_1)``（两遍光栅扫描实现，O(块数)），
   得到最终级 ``L``。该闭合保证相邻块 ``|L[i]-L[j]| <= 1``，
   且只把偏细的块向粗方向压、绝不抬高被剔除块（剔除块恒为 0）。

``apply(image)`` 按最终级为每个块构造 2x2 面积平均 mip 链，取对应级并
最近邻放大回原块区域，返回与输入同形的新浮点矩阵；不修改输入。
"""

import math

#: 题面要求的解析式闭合容差。
EPS = 1e-12


class TexThresholdError(ValueError):
    """texthreshold 所有可预期错误的共同基类（本身是 ValueError）。"""


class InvalidBlockSizeError(TexThresholdError):
    """非法块尺寸：block 不是严格正整数。"""


class InvalidThresholdError(TexThresholdError):
    """非法方差阈值：var_thresh 不是有限非负实数。"""


class InvalidImageError(TexThresholdError):
    """非法图像：为空、非矩形、含非有限值或类型不对。"""


def _is_real_int(value):
    """严格整数判定：接受 int，排除 bool（bool 是 int 子类）。"""
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value):
    """单元像素是否为有限实数（bool 按 0/1 接受）。"""
    if isinstance(value, bool):
        return True
    if isinstance(value, (int, float)):
        return math.isfinite(float(value))
    return False


def _finite_nonneg_real(value):
    """构造参数用：必须是有限、非负的实数；bool 一律拒绝。"""
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, float)):
        f = float(value)
        return math.isfinite(f) and f >= 0.0
    return False


class TexThreshold:
    """分块方差统计 + 自适应 mip 上限 + 接缝约束的纹理阈值器。

    Args:
        block: 正方形统计块边长，严格正整数（``True``/浮点/字符串等非法）。
        var_thresh: 方差阈值，有限非负实数；块方差严格小于它时整块降到 1x1。

    Raises:
        InvalidBlockSizeError: block 非法（与阈值错误类型可区分）。
        InvalidThresholdError: var_thresh 非法。
    """

    def __init__(self, block, var_thresh):
        if not _is_real_int(block):
            raise InvalidBlockSizeError(
                "block 必须是正整数（int，且不能是 bool），收到 %r（%s）"
                % (block, type(block).__name__)
            )
        if block <= 0:
            raise InvalidBlockSizeError(
                "block 必须是正整数（>= 1），收到 %r" % (block,)
            )

        if not _finite_nonneg_real(var_thresh):
            raise InvalidThresholdError(
                "var_thresh 必须是有限非负实数（>= 0），收到 %r（%s）"
                % (var_thresh, type(var_thresh).__name__)
            )

        self.block = block
        # 统一存成 float，便于解析式计算；0.0 表示“不做阈值剔除”的退化刻度。
        self.var_thresh = float(var_thresh)

    # ------------------------------------------------------------------ #
    # 图像校验与块统计
    # ------------------------------------------------------------------ #
    def _validate_image(self, image):
        """校验图像结构与单元有限性，返回 (H, W)。"""
        if not isinstance(image, list):
            raise InvalidImageError(
                "image 必须是行列表 list[list[float]]，收到 %s"
                % type(image).__name__
            )
        if len(image) == 0:
            raise InvalidImageError("image 不能为空：至少需要 1 行")

        height = len(image)
        width = None
        for row_index, row in enumerate(image):
            if not isinstance(row, list):
                raise InvalidImageError(
                    "image 第 %d 行必须是 list，收到 %s"
                    % (row_index, type(row).__name__)
                )
            if len(row) == 0:
                raise InvalidImageError("image 第 %d 行为空" % row_index)
            if width is None:
                width = len(row)
            elif len(row) != width:
                raise InvalidImageError(
                    "image 不是矩形：第 0 行宽 %d，第 %d 行宽 %d"
                    % (width, row_index, len(row))
                )
            for col_index, value in enumerate(row):
                if not _is_finite_number(value):
                    raise InvalidImageError(
                        "image[%d][%d] 必须是有限实数，收到 %r"
                        % (row_index, col_index, value)
                    )
        return height, width

    def _grid_shape(self, height, width):
        b = self.block
        return (height + b - 1) // b, (width + b - 1) // b

    @staticmethod
    def _mip_depth(height, width):
        """块区域 (height x width) 的 2x2 面积平均链到达 1x1 的步数。

        与 :meth:`_build_mip_chain` 的逐级 ceil 减半形状完全一致，
        因此公开刻度 ``m ∈ [0, depth]`` 可以精确索引到链的每一级
        （``m=depth`` 即原生级，``m=0`` 即 1x1 最粗级）。
        """
        depth = 0
        h, w = height, width
        while h > 1 or w > 1:
            h = max(1, (h + 1) // 2)
            w = max(1, (w + 1) // 2)
            depth += 1
        return depth

    def variance(self, image, bx, by):
        """返回块坐标 ``(bx, by)`` 的总体方差（float）。

        块坐标按块网格编号（``bx`` 列、``by`` 行，从 0 开始）；
        边缘块只统计实际覆盖到的像素。
        """
        height, width = self._validate_image(image)
        nby, nbx = self._grid_shape(height, width)
        if not _is_real_int(bx) or not _is_real_int(by):
            raise InvalidImageError(
                "块坐标 bx/by 必须是整数，收到 bx=%r（%s）、by=%r（%s）"
                % (bx, type(bx).__name__, by, type(by).__name__)
            )
        if not (0 <= bx < nbx) or not (0 <= by < nby):
            raise InvalidImageError(
                "块坐标越界：(bx=%d, by=%d)，块网格为 %d 行 x %d 列"
                % (bx, by, nby, nbx)
            )

        b = self.block
        r0, r1 = by * b, min((by + 1) * b, height)
        c0, c1 = bx * b, min((bx + 1) * b, width)
        return self._region_variance(image, r0, r1, c0, c1)

    @staticmethod
    def _region_variance(image, r0, r1, c0, c1):
        """计算矩形区域的总体方差（除以 n），Welford 单遍稳定算法。

        对完全常量的块，均值在首个像素后即等于该常量，后续偏差恒为
        0.0，因此方差精确返回 ``0.0``（不会因求和舍入产生伪方差）。
        """
        count = 0
        mean = 0.0
        m2 = 0.0
        for r in range(r0, r1):
            row = image[r]
            for c in range(c0, c1):
                x = float(row[c])
                count += 1
                delta = x - mean
                mean += delta / count
                m2 += delta * (x - mean)
        return m2 / count

    # ------------------------------------------------------------------ #
    # 解析式：方差 -> 连续自适应 mip 上限
    # ------------------------------------------------------------------ #
    def analytic_cap(self, variance_value, k_max):
        """闭式响应曲线：块方差 ``v`` -> 连续 mip 上限（粗最细刻度）。

        ``k_max`` 是该块实际 mip 链深度（完整 ``B x B`` 块即
        :meth:`_mip_depth`）。规则：

        * ``v < var_thresh`` -> ``0.0``，即硬性剔除到 1x1；
        * 阈值为 0 且 ``v == 0`` 时同样返回 ``0.0``；
        * 否则 ``raw = k_max * v / (v + var_thresh)``：单调、有界
          ``[0, k_max]``，无额外魔法常数，可被独立复算到 1e-12。
        """
        v = float(variance_value)
        k = int(k_max)
        if not math.isfinite(v) or k < 0:
            raise ValueError("analytic_cap 需要有限方差与非负 k_max")
        t = self.var_thresh
        if v < t:
            return 0.0
        if t == 0.0:
            # 阈值为 0：任何非零方差都饱和到最细级；零方差走上面的剔除分支。
            return float(k) if v > 0.0 else 0.0
        return float(k) * v / (v + t)

    def mip_cap(self, variance_value):
        """完整 ``block x block`` 块上的解析式 mip 上限（单方差便捷入口）。

        等价于 :meth:`analytic_cap` 取 ``k_max = _mip_depth(block, block)``
        （2 的幂块即 ``floor(log2(block))``）。
        """
        return self.analytic_cap(variance_value, self._mip_depth(self.block, self.block))

    def analytic_mips(self, image):
        """返回未经量化/接缝闭合的连续解析式 mip 上限矩阵（float）。"""
        height, width = self._validate_image(image)
        nby, nbx = self._grid_shape(height, width)
        result = [[0.0 for _ in range(nbx)] for _ in range(nby)]
        b = self.block
        for by in range(nby):
            r0, r1 = by * b, min((by + 1) * b, height)
            for bx in range(nbx):
                c0, c1 = bx * b, min((bx + 1) * b, width)
                v = self._region_variance(image, r0, r1, c0, c1)
                k_max = self._mip_depth(r1 - r0, c1 - c0)
                result[by][bx] = self.analytic_cap(v, k_max)
        return result

    # ------------------------------------------------------------------ #
    # 完整决策：统计 -> 解析式 -> 量化 -> 接缝闭合
    # ------------------------------------------------------------------ #
    def _analyze(self, image):
        height, width = self._validate_image(image)
        nby, nbx = self._grid_shape(height, width)
        b = self.block

        var_matrix = [[0.0 for _ in range(nbx)] for _ in range(nby)]
        raw_matrix = [[0.0 for _ in range(nbx)] for _ in range(nby)]
        quant = [[0 for _ in range(nbx)] for _ in range(nby)]
        k_max_matrix = [[0 for _ in range(nbx)] for _ in range(nby)]
        culled = []

        for by in range(nby):
            r0, r1 = by * b, min((by + 1) * b, height)
            for bx in range(nbx):
                c0, c1 = bx * b, min((bx + 1) * b, width)
                bh, bw = r1 - r0, c1 - c0
                k_max = self._mip_depth(bh, bw)
                k_max_matrix[by][bx] = k_max

                v = self._region_variance(image, r0, r1, c0, c1)
                var_matrix[by][bx] = v

                if v < self.var_thresh:
                    # 硬性剔除：整块降到 1x1，量化级恒为 0。
                    raw = 0.0
                    q = 0
                    culled.append((by, bx))
                else:
                    raw = self.analytic_cap(v, k_max)
                    raw_matrix[by][bx] = raw
                    q = int(math.floor(raw + 0.5))
                    if q < 0:
                        q = 0
                    elif q > k_max:
                        q = k_max
                quant[by][bx] = q

        levels = self._seam_close(quant)
        max_diff = 0
        for by in range(nby):
            for bx in range(nbx):
                if bx + 1 < nbx:
                    max_diff = max(max_diff, abs(levels[by][bx] - levels[by][bx + 1]))
                if by + 1 < nby:
                    max_diff = max(max_diff, abs(levels[by][bx] - levels[by + 1][bx]))

        return {
            "height": height,
            "width": width,
            "nby": nby,
            "nbx": nbx,
            "variances": var_matrix,
            "raw_caps": raw_matrix,
            "quantized": quant,
            "levels": levels,
            "k_max": k_max_matrix,
            "culled": culled,
            "max_neighbor_diff": max_diff,
        }

    @staticmethod
    def _seam_close(quant):
        """把离散级矩阵闭合到相邻差 <= 1。

        等价于 ``L[i] = min_j(q[j] + ManhattanDist(i, j))`` 的最大
        1-Lipschitz 上包络；两遍光栅扫描（前向用上/左，后向用下/右）
        即可在线性时间内求出。只向下压级、不向上抬，因此 q=0 的剔除块
        最终仍是 0。
        """
        nby = len(quant)
        nbx = len(quant[0]) if nby else 0
        levels = [row[:] for row in quant]

        for by in range(nby):
            row = levels[by]
            prev_row = levels[by - 1] if by > 0 else None
            for bx in range(nbx):
                if prev_row is not None:
                    cand = prev_row[bx] + 1
                    if cand < row[bx]:
                        row[bx] = cand
                if bx > 0:
                    cand = row[bx - 1] + 1
                    if cand < row[bx]:
                        row[bx] = cand

        for by in range(nby - 1, -1, -1):
            row = levels[by]
            next_row = levels[by + 1] if by + 1 < nby else None
            for bx in range(nbx - 1, -1, -1):
                if next_row is not None:
                    cand = next_row[bx] + 1
                    if cand < row[bx]:
                        row[bx] = cand
                if bx + 1 < nbx:
                    cand = row[bx + 1] + 1
                    if cand < row[bx]:
                        row[bx] = cand

        return levels

    # ------------------------------------------------------------------ #
    # 公开 API
    # ------------------------------------------------------------------ #
    def mips(self, image):
        """返回每个块最终 mip 上限的二维浮点矩阵（块网格形状）。

        元素为整数刻度的 float；``0.0`` 表示该块整体降到 1x1。
        矩阵本身已满足任意相邻块差 <= 1。
        """
        info = self._analyze(image)
        return [
            [float(info["levels"][by][bx]) for bx in range(info["nbx"])]
            for by in range(info["nby"])
        ]

    def levels(self, image):
        """返回与 :meth:`mips` 相同决策的整数级矩阵（list[list[int]]）。"""
        return self._analyze(image)["levels"]

    def seam_ok(self, image):
        """块边界接缝检查：所有 4-邻接块的 mip 级差都 <= 1 时返回 True。"""
        info = self._analyze(image)
        return info["max_neighbor_diff"] <= 1

    def culled_blocks(self, image):
        """返回方差低于阈值、被整体剔除到 1x1 的块坐标列表 ``[(by, bx), ...]``。"""
        return [tuple(pair) for pair in self._analyze(image)["culled"]]

    def report(self, image):
        """返回完整决策报告（方差/解析式原值/量化级/最终级/接缝/剔除清单）。

        便于独立复核与自测打印；所有数值均来自同一次 :meth:`_analyze`。
        """
        info = self._analyze(image)
        return {
            "block": self.block,
            "var_thresh": self.var_thresh,
            "image_shape": (info["height"], info["width"]),
            "block_grid": (info["nby"], info["nbx"]),
            "variances": [row[:] for row in info["variances"]],
            "analytic_caps": [row[:] for row in info["raw_caps"]],
            "quantized": [row[:] for row in info["quantized"]],
            "mips": [
                [float(info["levels"][by][bx]) for bx in range(info["nbx"])]
                for by in range(info["nby"])
            ],
            "max_neighbor_diff": info["max_neighbor_diff"],
            "seam_ok": info["max_neighbor_diff"] <= 1,
            "culled": [tuple(pair) for pair in info["culled"]],
            "culled_count": len(info["culled"]),
            "block_count": info["nby"] * info["nbx"],
        }

    # ------------------------------------------------------------------ #
    # 应用：按最终 mip 级渲染同形图像
    # ------------------------------------------------------------------ #
    @staticmethod
    def _build_mip_chain(block):
        """对一个块区域构造 2x2 面积平均 mip 链。

        ``chain[0]`` 是原块；每一级由上一级 2x2 区域取算术平均得到，
        奇数边长用边界复制裁剪（clamp），直到 1x1。
        """
        chain = [block]
        current = block
        while len(current) > 1 or len(current[0]) > 1:
            height = len(current)
            width = len(current[0])
            next_height = max(1, (height + 1) // 2)
            next_width = max(1, (width + 1) // 2)
            nxt = []
            for i in range(next_height):
                r0 = 2 * i
                rows = (r0, r0 + 1) if r0 + 1 < height else (r0,)
                out_row = []
                for j in range(next_width):
                    c0 = 2 * j
                    cols = (c0, c0 + 1) if c0 + 1 < width else (c0,)
                    total = 0.0
                    count = 0
                    for r in rows:
                        cur_row = current[r]
                        for c in cols:
                            total += float(cur_row[c])
                            count += 1
                    out_row.append(total / count)
                nxt.append(out_row)
            chain.append(nxt)
            current = nxt
        return chain

    def apply(self, image):
        """把自适应 mip 决策应用到图像，返回同形的新浮点矩阵。

        每个块按最终级取 mip 链对应层级，再最近邻放大回原块区域；
        被剔除块（mip=0）的整个区域因此等于块均值（即 1x1 结果铺满）。
        输入图像不会被修改。
        """
        info = self._analyze(image)
        height, width = info["height"], info["width"]
        nby, nbx = info["nby"], info["nbx"]
        levels = info["levels"]
        b = self.block

        output = [[0.0 for _ in range(width)] for _ in range(height)]

        for by in range(nby):
            r0 = by * b
            r1 = min(r0 + b, height)
            for bx in range(nbx):
                c0 = bx * b
                c1 = min(c0 + b, width)
                bh, bw = r1 - r0, c1 - c0

                block = [image[r][c0:c1] for r in range(r0, r1)]
                chain = self._build_mip_chain(block)
                chain_depth = len(chain) - 1
                # 公开刻度 m=0 对应最粗链级 chain_depth（1x1）；
                # m=chain_depth 对应原生 chain[0]。
                chain_index = chain_depth - int(levels[by][bx])
                level_matrix = chain[chain_index]
                lh = len(level_matrix)
                lw = len(level_matrix[0])

                for i in range(bh):
                    li = (i * lh) // bh
                    if li >= lh:
                        li = lh - 1
                    src_row = level_matrix[li]
                    dst_row = output[r0 + i]
                    for j in range(bw):
                        lj = (j * lw) // bw
                        if lj >= lw:
                            lj = lw - 1
                        dst_row[c0 + j] = float(src_row[lj])

        return output


__all__ = [
    "TexThreshold",
    "TexThresholdError",
    "InvalidBlockSizeError",
    "InvalidThresholdError",
    "InvalidImageError",
    "EPS",
]
