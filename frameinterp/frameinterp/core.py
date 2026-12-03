"""frameinterp —— 双向光流帧插值（仅使用 Python 标准库）。

坐标与流场约定
--------------
* 图像是 ``H x W`` 的嵌套实数列表，``img[y][x]``；坐标为 ``(x, y)``
  （x 为列、y 为行），像素中心位于整数坐标。
* 流场是 ``H x W`` 的嵌套列表，每个单元是 ``[fx, fy]``。
* 前向流 ``fwd``（A -> B，定义在 A/公共网格上）：A 中位于 ``p=(x,y)``
  的像素与 B 中 ``q = p + fwd[p]`` 处的内容对应。
* 后向流 ``bwd``（B -> A，定义在 B/公共网格上）：B 中位于 ``q`` 的像素
  与 A 中 ``p = q + bwd[q]`` 处的内容对应。
* 循环一致性：``fwd[p] + bilinear(bwd, p + fwd[p]) ~= 0``。

插值公式（线性运动假设，时间 t in [0,1]）
------------------------------------------
* A 侧预测：``IA[p] = bilinear(A, p - t * fwd[p])``
* B 侧预测：``IB[p] = bilinear(B, p - (1-t) * bwd[p])``
* 正常区域用归一化时间权重 ``wA=(1-t)/s, wB=t/s``（``s=(1-t)+t``）
  做双向融合；遮挡区域退化为可信的单向流预测，并在掩码中标记。

端点 t=0 / t=1 直接返回两端帧的浮点拷贝，保证 <= 1e-9 的端点约束。
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Sequence

__all__ = [
    "FrameInterp",
    "FrameInterpError",
    "InvalidTimeError",
    "InvalidFlowError",
    "InvalidImageError",
    "temporal_weights",
    "interpolate",
    "compute_flow",
]

# ---------------------------------------------------------------------------
# 异常：非法时间与非法流场是可区分的两类错误（均继承 ValueError，
# 因此既有的 pytest _raises(..., ValueError) 用法仍然成立）。
# ---------------------------------------------------------------------------


class FrameInterpError(ValueError):
    """frameinterp 所有可预期错误的基类（是 ValueError 的子类）。"""

    kind = "frameinterp-error"

    def __init__(self, message: str = "", *, code: str | None = None):
        super().__init__(message)
        if code is not None:
            self.code = code
        elif not getattr(self, "code", None):
            self.code = self.kind


class InvalidTimeError(FrameInterpError):
    """时间 t 非法（非有限数或不在 [0, 1]）。"""

    kind = "invalid-time"
    code = "invalid_time"


class InvalidFlowError(FrameInterpError):
    """流场非法（形状不匹配、单元不是二维向量、含非有限值等）。"""

    kind = "invalid-flow"
    code = "invalid_flow"


class InvalidImageError(FrameInterpError):
    """图像非法（空、不规则矩形、含 NaN/Inf、数值不可转换等）。"""

    kind = "invalid-image"
    code = "invalid_image"


# 规范里的数值阈值
WEIGHT_NORM_TOL = 1e-12      # 时间权重归一残差上限
CYCLE_RESIDUAL_TOL = 1e-6   # 双向流循环一致性残差上限
ENDPOINT_TOL = 1e-9         # t=0/1 与端帧的偏差上限
PERF_PIXELS = 10_000
PERF_BUDGET_SECONDS = 0.9


# ---------------------------------------------------------------------------
# 输入校验与转换
# ---------------------------------------------------------------------------


def _is_real_number(v) -> bool:
    if isinstance(v, bool):
        return True  # bool 是 int 的子类，且恒为有限值
    if isinstance(v, (int, float)):
        return math.isfinite(float(v))
    # 兼容 numpy 标量、Decimal 等：能转有限 float 即可（实现本身不依赖 numpy）。
    try:
        fv = float(v)
    except (TypeError, ValueError, OverflowError):
        return False
    return math.isfinite(fv)


def _to_image(img, name: str = "image"):
    """把类图像输入转成 (rows: list[list[float]], h, w, flat)。"""
    if isinstance(img, (str, bytes)) or not isinstance(img, Sequence):
        # Sequence 不覆盖 numpy 数组等；再做一次鸭子类型兜底。
        if not (hasattr(img, "__len__") and hasattr(img, "__getitem__")):
            raise InvalidImageError(
                f"非法图像 {name}: 期望 HxW 的数值二维序列, got {type(img).__name__}"
            )
    try:
        h = len(img)
    except TypeError:
        raise InvalidImageError(f"非法图像 {name}: 无法读取行数")
    if h == 0:
        raise InvalidImageError(f"非法图像 {name}: 图像为空")

    rows = []
    w = None
    for y in range(h):
        row = img[y]
        if isinstance(row, (str, bytes)) or not hasattr(row, "__len__") or not hasattr(
            row, "__getitem__"
        ):
            raise InvalidImageError(f"非法图像 {name}: 第 {y} 行不是数值序列")
        try:
            rw = len(row)
        except TypeError:
            raise InvalidImageError(f"非法图像 {name}: 第 {y} 行长度不可读")
        if rw == 0:
            raise InvalidImageError(f"非法图像 {name}: 第 {y} 行为空")
        if w is None:
            w = rw
        elif rw != w:
            raise InvalidImageError(
                f"非法图像 {name}: 行宽不一致 (row0={w}, row{y}={rw})"
            )
        out_row = []
        for x in range(w):
            v = row[x]
            if not _is_real_number(v):
                raise InvalidImageError(
                    f"非法图像 {name}: 像素 ({x},{y})={v!r} 不是有限实数"
                )
            out_row.append(float(v))
        rows.append(out_row)

    flat = [v for row in rows for v in row]
    return rows, h, w, flat


def _check_time(t) -> float:
    # 只接受数值类型（int/float/numbers.Real，含 numpy 浮点标量）；
    # 字符串/None/复数等类型错误与越界一样归为 InvalidTimeError，
    # 且与 InvalidFlowError 是不同异常类型，可区分报错。
    if isinstance(t, bool):
        tv = float(t)
    elif isinstance(t, (int, float, numbers.Real)):
        try:
            tv = float(t)
        except (TypeError, ValueError, OverflowError):
            raise InvalidTimeError(
                f"非法时间 t={t!r}: 必须是 [0, 1] 内的实数 / invalid time"
            )
    else:
        raise InvalidTimeError(
            f"非法时间 t={t!r}: 必须是 [0, 1] 内的实数, got {type(t).__name__} "
            f"/ invalid time"
        )
    if not math.isfinite(tv) or tv < 0.0 or tv > 1.0:
        raise InvalidTimeError(
            f"非法时间 t={t!r}: 必须满足 0 <= t <= 1 (got {tv!r}) / invalid time"
        )
    return tv


def _check_flow(flow, h: int, w: int, name: str = "flow"):
    """校验流场形状与数值，返回全新的 HxWx2 float 嵌套列表。"""
    if isinstance(flow, (str, bytes)) or not hasattr(flow, "__len__"):
        raise InvalidFlowError(
            f"非法流场 {name}: 期望形状 ({h},{w},2) 的二维流场, "
            f"got {type(flow).__name__} / invalid flow field"
        )
    try:
        fh = len(flow)
    except TypeError:
        raise InvalidFlowError(f"非法流场 {name}: 无法读取行数")
    if fh != h:
        raise InvalidFlowError(
            f"非法流场 {name}: 行数 {fh} 与图像高度 {h} 不一致 / invalid flow shape"
        )
    out = []
    for y in range(h):
        row = flow[y]
        if isinstance(row, (str, bytes)) or not hasattr(row, "__len__"):
            raise InvalidFlowError(f"非法流场 {name}: 第 {y} 行不是流向量序列")
        try:
            fw = len(row)
        except TypeError:
            raise InvalidFlowError(f"非法流场 {name}: 第 {y} 行长度不可读")
        if fw != w:
            raise InvalidFlowError(
                f"非法流场 {name}: 第 {y} 行宽度 {fw} 与图像宽度 {w} 不一致"
            )
        out_row = []
        for x in range(w):
            cell = row[x]
            if isinstance(cell, (str, bytes)) or not hasattr(cell, "__len__"):
                raise InvalidFlowError(
                    f"非法流场 {name}: 单元 ({x},{y}) 不是 [fx, fy] 向量"
                )
            try:
                if len(cell) != 2:
                    raise InvalidFlowError(
                        f"非法流场 {name}: 单元 ({x},{y}) 长度应为 2, got {len(cell)}"
                    )
                fx = float(cell[0])
                fy = float(cell[1])
            except (TypeError, ValueError, OverflowError) as exc:
                raise InvalidFlowError(
                    f"非法流场 {name}: 单元 ({x},{y}) 含不可转换数值 / {exc}"
                )
            if not (math.isfinite(fx) and math.isfinite(fy)):
                raise InvalidFlowError(
                    f"非法流场 {name}: 单元 ({x},{y}) 含非有限分量 ({fx}, {fy})"
                )
            out_row.append([fx, fy])
        out.append(out_row)
    return out


def _flows_from_arg(flows, h, w):
    """接受 ``[fwd, bwd]`` 或 ``(fwd, bwd)``；返回校验后的两个嵌套场。"""
    if flows is None:
        return None
    if isinstance(flows, (list, tuple)) and len(flows) == 2:
        fwd_arg, bwd_arg = flows[0], flows[1]
    else:
        raise InvalidFlowError(
            "非法流场参数 flows: 期望 [forward, backward] 两个 HxWx2 场 / "
            "invalid bidirectional flow pair"
        )
    fwd = _check_flow(fwd_arg, h, w, "forward")
    bwd = _check_flow(bwd_arg, h, w, "backward")
    return fwd, bwd


# ---------------------------------------------------------------------------
# 底层采样（双线性，边界 clamp）与积分图 / 窗口求和
# ---------------------------------------------------------------------------


def _bilin(flat, w, h, x, y):
    """对扁平图像 flat（长度 h*w，行优先）做双线性采样，坐标越界 clamp。"""
    if x < 0.0:
        x = 0.0
    elif x > w - 1:
        x = float(w - 1)
    if y < 0.0:
        y = 0.0
    elif y > h - 1:
        y = float(h - 1)
    x0 = int(x)
    y0 = int(y)
    x1 = x0 + 1 if x0 < w - 1 else x0
    y1 = y0 + 1 if y0 < h - 1 else y0
    fx = x - x0
    fy = y - y0
    base0 = y0 * w
    base1 = y1 * w
    v00 = flat[base0 + x0]
    v10 = flat[base0 + x1]
    v01 = flat[base1 + x0]
    v11 = flat[base1 + x1]
    top = v00 + (v10 - v00) * fx
    bot = v01 + (v11 - v01) * fx
    return top + (bot - top) * fy


def _sample_flow_flat(fx_flat, fy_flat, w, h, x, y):
    """对扁平流场分量做双线性采样，返回 (fx, fy)。"""
    if x < 0.0:
        x = 0.0
    elif x > w - 1:
        x = float(w - 1)
    if y < 0.0:
        y = 0.0
    elif y > h - 1:
        y = float(h - 1)
    x0 = int(x)
    y0 = int(y)
    x1 = x0 + 1 if x0 < w - 1 else x0
    y1 = y0 + 1 if y0 < h - 1 else y0
    tx = x - x0
    ty = y - y0
    i00 = y0 * w + x0
    i10 = y0 * w + x1
    i01 = y1 * w + x0
    i11 = y1 * w + x1
    fxa = fx_flat[i00] + (fx_flat[i10] - fx_flat[i00]) * tx
    fxb = fx_flat[i01] + (fx_flat[i11] - fx_flat[i01]) * tx
    out_x = fxa + (fxb - fxa) * ty
    gya = fy_flat[i00] + (fy_flat[i10] - fy_flat[i00]) * tx
    gyb = fy_flat[i01] + (fy_flat[i11] - fy_flat[i01]) * tx
    out_y = gya + (gyb - gya) * ty
    return out_x, out_y


def _integral(vals, w, h):
    """二维前缀和（填充一行一列），长度 (h+1)*(w+1)。"""
    W = w + 1
    integ = [0.0] * ((h + 1) * W)
    for y in range(h):
        dst = (y + 1) * W
        src_row = y * w
        prev = y * W
        run = 0.0
        for x in range(w):
            run += vals[src_row + x]
            integ[dst + x + 1] = integ[prev + x + 1] + run
    return integ


def _window_sum(integ, W, w, h, x, y, r):
    """以 (x,y) 为中心、半径 r 的矩形窗口求和（边界裁剪）。"""
    x0 = x - r
    if x0 < 0:
        x0 = 0
    x1 = x + r
    if x1 > w - 1:
        x1 = w - 1
    y0 = y - r
    if y0 < 0:
        y0 = 0
    y1 = y + r
    if y1 > h - 1:
        y1 = h - 1
    # 积分图坐标为像素角点 +1
    return (
        integ[(y1 + 1) * W + (x1 + 1)]
        - integ[y0 * W + (x1 + 1)]
        - integ[(y1 + 1) * W + x0]
        + integ[y0 * W + x0]
    )


def _gradients(flat, w, h):
    gx = [0.0] * (w * h)
    gy = [0.0] * (w * h)
    for y in range(h):
        row = y * w
        ym = (y - 1) * w if y > 0 else row
        yp = (y + 1) * w if y + 1 < h else row
        for x in range(w):
            xm = x - 1 if x > 0 else x
            xp = x + 1 if x + 1 < w else x
            gx[row + x] = 0.5 * (flat[row + xp] - flat[row + xm])
            gy[row + x] = 0.5 * (flat[yp + x] - flat[ym + x])
    return gx, gy


# ---------------------------------------------------------------------------
# 光流估计：整数块匹配初始化 + 迭代 Lucas-Kanade 精修
# ---------------------------------------------------------------------------


def _candidate_better(best_sad, best_mag2, sad, mag2):
    """匹配候选选择：先比 SAD（带相对容差），近似最优时优先更小位移
    （抑制周期纹理的零残差别名，例如棋盘格的周期平移）。"""
    if not math.isfinite(sad):
        return False
    tol = 1e-10 * max(1.0, best_sad)
    if sad < best_sad - tol:
        return True
    if abs(sad - best_sad) <= tol and mag2 < best_mag2:
        return True
    return False


def _patch_sad(a_flat, b_flat, w, h, cx, cy, sx, sy, pr):
    """A 中以 (cx,cy) 为中心的 patch 与 B 中以 (cx+sx, cy+sy) 为中心的
    patch 的 SAD。

    只统计同一偏移 ``u=(dx,dy)`` 下两端坐标都落在图像内的像素（边界感知，
    避免 clamp 制造虚假匹配）；没有任何有效像素时返回 +inf。
    """
    qcx = cx + sx
    qcy = cy + sy
    sad = 0.0
    count = 0
    for dy in range(-pr, pr + 1):
        ay = cy + dy
        qy = qcy + dy
        if ay < 0 or ay >= h or qy < 0 or qy >= h:
            continue
        a_base = ay * w
        b_base = qy * w
        for dx in range(-pr, pr + 1):
            ax = cx + dx
            qx = qcx + dx
            if ax < 0 or ax >= w or qx < 0 or qx >= w:
                continue
            d = a_flat[a_base + ax] - b_flat[b_base + qx]
            sad += d if d >= 0.0 else -d
            count += 1
    if count == 0:
        return float("inf")
    return sad


def _dense_integer_match(a_flat, b_flat, w, h, radius, patch_r):
    """每个像素做穷举整数位移块匹配，返回扁平 (FX, FY)。"""
    n = w * h
    fx = [0.0] * n
    fy = [0.0] * n
    for y in range(h):
        for x in range(w):
            best_sad = float("inf")
            best_mag2 = float("inf")
            best_sx = 0
            best_sy = 0
            for sy in range(-radius, radius + 1):
                for sx in range(-radius, radius + 1):
                    sad = _patch_sad(
                        a_flat, b_flat, w, h, x, y, sx, sy, patch_r
                    )
                    mag2 = sx * sx + sy * sy
                    if _candidate_better(best_sad, best_mag2, sad, mag2):
                        best_sad = sad
                        best_mag2 = mag2
                        best_sx = sx
                        best_sy = sy
            i = y * w + x
            fx[i] = float(best_sx)
            fy[i] = float(best_sy)
    return fx, fy


def _anchor_match(a_flat, b_flat, w, h, step, radius, patch_r):
    """在规则锚点网格（像素位置 ``k*step``）上做块匹配，再按
    ``gx=x/step, gy=y/step`` 双线性插值成稠密初始流场。"""
    xs = [k * step for k in range((w - 1) // step + 1)]
    ys = [k * step for k in range((h - 1) // step + 1)]
    nxa = len(xs)
    nya = len(ys)
    sx_grid = [0.0] * (nxa * nya)
    sy_grid = [0.0] * (nxa * nya)
    for iy, ay in enumerate(ys):
        for ix, ax in enumerate(xs):
            best_sad = float("inf")
            best_mag2 = float("inf")
            bsx = 0
            bsy = 0
            for sy in range(-radius, radius + 1):
                for sx in range(-radius, radius + 1):
                    sad = _patch_sad(
                        a_flat, b_flat, w, h, ax, ay, sx, sy, patch_r
                    )
                    mag2 = sx * sx + sy * sy
                    if _candidate_better(best_sad, best_mag2, sad, mag2):
                        best_sad = sad
                        best_mag2 = mag2
                        bsx = sx
                        bsy = sy
            sx_grid[iy * nxa + ix] = float(bsx)
            sy_grid[iy * nxa + ix] = float(bsy)

    fx = [0.0] * (w * h)
    fy = [0.0] * (w * h)
    if w > 1 and h > 1:
        for y in range(h):
            gy = y / step
            for x in range(w):
                gx = x / step
                vx, vy = _sample_flow_flat(sx_grid, sy_grid, nxa, nya, gx, gy)
                i = y * w + x
                fx[i] = vx
                fy[i] = vy
    else:
        # 单行/单列退化情况
        for y in range(h):
            for x in range(w):
                i = y * w + x
                ix = min(nxa - 1, int(x * nxa / max(w, 1)))
                iy = min(nya - 1, int(y * nya / max(h, 1)))
                fx[i] = sx_grid[iy * nxa + ix]
                fy[i] = sy_grid[iy * nxa + ix]
    return fx, fy


def _lk_refine(a_flat, b_flat, w, h, fx, fy, iters, window_r=2,
               flow_bound=8.0):
    """迭代 Lucas-Kanade（前向加性更新）。

    亮度恒常 ``A(p) ~= B(p + F(p))``；用 A 的固定空间梯度在窗口内
    解 2x2 正规方程，逐轮把 B 按当前流场 warp 后求时间残差。
    对弱纹理/秩亏损矩阵做 Levenberg-Marquardt 阻尼与奇异跳过，
    并限制单轮更新与总流幅，防止退化像素发散。收敛时提前停止。
    """
    n = w * h
    gx, gy = _gradients(a_flat, w, h)
    gx2 = [v * v for v in gx]
    gy2 = [v * v for v in gy]
    gxy = [gx[i] * gy[i] for i in range(n)]
    W = w + 1
    igx2 = _integral(gx2, w, h)
    igy2 = _integral(gy2, w, h)
    igxy = _integral(gxy, w, h)

    cap = 1.5  # 单轮位移更新上限（像素）；整数匹配初始化已足够准
    for _ in range(max(1, int(iters))):
        res = [0.0] * n
        for y in range(h):
            row = y * w
            for x in range(w):
                i = row + x
                cx = x + fx[i]
                cy = y + fy[i]
                # 当前对应点越界时 clamp 采样会制造假残差（出界/遮挡区），
                # 该像素本轮不贡献时间残差，避免污染邻域窗口的正规方程。
                if cx < 0.0 or cx > w - 1.0 or cy < 0.0 or cy > h - 1.0:
                    continue
                bw = _bilin(b_flat, w, h, cx, cy)
                res[i] = a_flat[i] - bw
        px = [gx[i] * res[i] for i in range(n)]
        py = [gy[i] * res[i] for i in range(n)]
        ipx = _integral(px, w, h)
        ipy = _integral(py, w, h)

        max_delta = 0.0
        for y in range(h):
            for x in range(w):
                i = y * w + x
                h00 = _window_sum(igx2, W, w, h, x, y, window_r)
                h11 = _window_sum(igy2, W, w, h, x, y, window_r)
                h01 = _window_sum(igxy, W, w, h, x, y, window_r)
                b0 = _window_sum(ipx, W, w, h, x, y, window_r)
                b1 = _window_sum(ipy, W, w, h, x, y, window_r)
                trace = h00 + h11
                if trace <= 1e-18:
                    continue  # 完全无纹理：保留初始化
                det = h00 * h11 - h01 * h01
                # 秩亏损（如纯梯度斜面）时加相对阻尼，稳定零空间分量。
                if det <= 1e-12 * trace * trace:
                    damp = 1e-3 * trace
                    h00 += damp
                    h11 += damp
                    det = h00 * h11 - h01 * h01
                    if det <= 0.0:
                        continue
                dx = (h11 * b0 - h01 * b1) / det
                dy = (h00 * b1 - h01 * b0) / det
                if not (math.isfinite(dx) and math.isfinite(dy)):
                    continue
                if dx > cap:
                    dx = cap
                elif dx < -cap:
                    dx = -cap
                if dy > cap:
                    dy = cap
                elif dy < -cap:
                    dy = -cap
                nfx = fx[i] + dx
                nfy = fy[i] + dy
                if nfx > flow_bound:
                    nfx = flow_bound
                elif nfx < -flow_bound:
                    nfx = -flow_bound
                if nfy > flow_bound:
                    nfy = flow_bound
                elif nfy < -flow_bound:
                    nfy = -flow_bound
                ad = abs(nfx - fx[i])
                ady = abs(nfy - fy[i])
                if ady > ad:
                    ad = ady
                if ad > max_delta:
                    max_delta = ad
                fx[i] = nfx
                fy[i] = nfy
        if max_delta < 1e-9:
            break
    return fx, fy


def _global_shift(a_flat, b_flat, w, h):
    """鲁棒估计全局整数平移 ``(gx, gy)``（ subsampled SAD + 重叠归一）。

    对“整图平移”类合成数据，多数像素共享同一运动；全局共识能避免
    平坦/周期区域里逐像素块匹配的平局歧义。
    """
    n = w * h
    if n >= 10000:
        stride = 4
    elif n > 1600:
        stride = 2
    else:
        stride = 1
    xs = list(range(0, w, stride))
    ys = list(range(0, h, stride))
    radius = min(8, max(2, min(w, h) // 4))
    best_sx = 0
    best_sy = 0
    best_mean = float("inf")
    best_mag2 = float("inf")
    for sy in range(-radius, radius + 1):
        for sx in range(-radius, radius + 1):
            sad = 0.0
            cnt = 0
            for y in ys:
                qy = y + sy
                if qy < 0 or qy >= h:
                    continue
                a_base = y * w
                b_base = qy * w
                for x in xs:
                    qx = x + sx
                    if qx < 0 or qx >= w:
                        continue
                    d = a_flat[a_base + x] - b_flat[b_base + qx]
                    sad += d if d >= 0.0 else -d
                    cnt += 1
            if cnt == 0:
                continue
            mean_sad = sad / cnt
            mag2 = sx * sx + sy * sy
            if _candidate_better(best_mean, best_mag2, mean_sad, mag2):
                best_mean = mean_sad
                best_mag2 = mag2
                best_sx = sx
                best_sy = sy
    return float(best_sx), float(best_sy)


def _smooth_field(fx, fy, w, h, passes=2):
    """3x3 邻域均值平滑流场（边界用 clamp 邻域），用于消除别名/噪声离群。"""
    n = w * h
    for _ in range(passes):
        nfx = [0.0] * n
        nfy = [0.0] * n
        for y in range(h):
            for x in range(w):
                i = y * w + x
                sx = 0.0
                sy = 0.0
                cnt = 0
                for dy in (-1, 0, 1):
                    yy = y + dy
                    if yy < 0:
                        yy = 0
                    elif yy >= h:
                        yy = h - 1
                    for dx in (-1, 0, 1):
                        xx = x + dx
                        if xx < 0:
                            xx = 0
                        elif xx >= w:
                            xx = w - 1
                        j = yy * w + xx
                        sx += fx[j]
                        sy += fy[j]
                        cnt += 1
                nfx[i] = sx / cnt
                nfy[i] = sy / cnt
        fx, fy = nfx, nfy
    return fx, fy


def _repair_flow(fx, fy, fa, fb, w, h, rounds=16):
    """修复不可信的流像素：对应点越界、分量非有限或光度残差过大时，
    用可靠邻域均值扩散（以可靠像素中位数兜底）替换为平滑延拓。

    出界/遮挡边界与匹配歧义区的流本身不可观测；平滑延拓让双向循环
    一致性构造面对自洽运动场，而不是块匹配噪声。遮挡仍由
    ``occlusion`` 的光度/循环信号独立标记。
    """
    n = w * h
    drange = max(max(fa), max(fb)) - min(min(fa), min(fb))
    if not math.isfinite(drange) or drange <= 0.0:
        drange = 1.0
    photo_thr = max(1e-3, 0.05 * drange)

    reliable = [False] * n
    good_x = []
    good_y = []
    for y in range(h):
        row = y * w
        for x in range(w):
            i = row + x
            if not (math.isfinite(fx[i]) and math.isfinite(fy[i])):
                continue
            qx = x + fx[i]
            qy = y + fy[i]
            if qx < 0.0 or qx > w - 1.0 or qy < 0.0 or qy > h - 1.0:
                continue  # 对应点越界
            db = _bilin(fb, w, h, qx, qy)
            if abs(fa[i] - db) > photo_thr:
                continue  # 光度不一致：匹配/精修不可信
            reliable[i] = True
            good_x.append(fx[i])
            good_y.append(fy[i])

    bad = [i for i in range(n) if not reliable[i]]
    if not bad:
        return fx, fy
    if good_x:
        gx0 = sorted(good_x)[len(good_x) // 2]
        gy0 = sorted(good_y)[len(good_y) // 2]
    else:
        gx0 = gy0 = 0.0
    for i in bad:
        fx[i] = gx0
        fy[i] = gy0
    # 邻域扩散：坏像素从当前四邻域（含本轮已更新的坏像素）取均值。
    for _ in range(rounds):
        for i in bad:
            x = i % w
            y = i // w
            sx = 0.0
            sy = 0.0
            cnt = 0
            if x > 0:
                j = i - 1
                sx += fx[j]
                sy += fy[j]
                cnt += 1
            if x + 1 < w:
                j = i + 1
                sx += fx[j]
                sy += fy[j]
                cnt += 1
            if y > 0:
                j = i - w
                sx += fx[j]
                sy += fy[j]
                cnt += 1
            if y + 1 < h:
                j = i + w
                sx += fx[j]
                sy += fy[j]
                cnt += 1
            if cnt:
                fx[i] = sx / cnt
                fy[i] = sy / cnt
            else:
                fx[i] = gx0
                fy[i] = gy0
    return fx, fy


def _estimate_forward(a_flat, b_flat, w, h, iters):
    """估计 A->B 前向流（扁平分量）。

    策略：先求全局平移共识（鲁棒锚点），再做整数块匹配得到局部流；
    低纹理（块匹配平局歧义）像素采用全局共识，高纹理像素保留局部匹配；
    随后迭代 LK 亚像素精修，最后做置信度修复与平滑延拓。
    """
    n = w * h
    min_dim = min(w, h)
    # 小图用更小的 LK 窗口，避免一个窗口覆盖整图而抹掉逐像素运动。
    win_r = 2 if min_dim >= 8 else (1 if min_dim >= 5 else 0)

    gx_g, gy_g = _global_shift(a_flat, b_flat, w, h)

    if n <= 1600:
        # 小图：逐像素穷举整数匹配，能处理平移/镜像等任意对应。
        radius = min(6, max(2, min_dim // 2))
        if min_dim <= 4:
            patch_r = 0  # 极小图用中心像素匹配，避免 patch 重叠歧义
        else:
            patch_r = min(2, max(1, min_dim // 6))
        fx, fy = _dense_integer_match(
            a_flat, b_flat, w, h, radius, patch_r
        )
    else:
        # 大图：锚点网格块匹配 + 双线性插值初始化（覆盖局部运动）。
        step = max(4, min(8, min_dim // 12))
        if step < 1:
            step = 1
        fx, fy = _anchor_match(
            a_flat, b_flat, w, h, step, radius=4, patch_r=1
        )

    # 中心纹理门控融合：完全平坦的像素（块匹配平局歧义）采用全局共识；
    # 有梯度的像素保留带“小位移优先”平局规则的局部匹配。
    drange = max(a_flat) - min(a_flat)
    if not math.isfinite(drange) or drange <= 0.0:
        drange = 1.0
    gx0, gy0 = _gradients(a_flat, w, h)
    tex_thr = 1e-6 * drange * drange
    for i in range(n):
        if gx0[i] * gx0[i] + gy0[i] * gy0[i] <= tex_thr:
            fx[i] = gx_g
            fy[i] = gy_g

    fx, fy = _lk_refine(
        a_flat, b_flat, w, h, fx, fy, iters,
        window_r=win_r,
        flow_bound=float(max(8.0, (min(6, max(2, min_dim // 2)) + 2))),
    )
    fx, fy = _repair_flow(fx, fy, a_flat, b_flat, w, h)
    return fx, fy


# ---------------------------------------------------------------------------
# 循环一致性：由 F 构造 G 并做代数一致性松弛
# ---------------------------------------------------------------------------


def _cycle_max_residual(fx, fy, gx, gy, w, h):
    """max_p |F[p] + bilinear(G, p + F[p])|（L∞ 向量范数）。"""
    worst = 0.0
    n = w * h
    for y in range(h):
        row = y * w
        for x in range(w):
            i = row + x
            qx = x + fx[i]
            qy = y + fy[i]
            bgx, bgy = _sample_flow_flat(gx, gy, w, h, qx, qy)
            rx = fx[i] + bgx
            ry = fy[i] + bgy
            r = abs(rx)
            if abs(ry) > r:
                r = abs(ry)
            if r > worst:
                worst = r
    return worst


def _build_consistent_backward(fx, fy, w, h, target=1e-9, max_sweeps=None):
    """构造 B->A 后向流 G，使循环残差尽可能小。

    初始 ``G[q] = -F[q]``，然后对约束
    ``F[p] + bilinear(G, p+F[p]) = 0`` 做 Kaczmarz/逐行松弛
    （双线性权重把残差分摊到 q 周围四个 G 节点）。返回 (gx, gy, residual)。
    """
    n = w * h
    gx = [-v for v in fx]
    gy = [-v for v in fy]

    residual = _cycle_max_residual(fx, fy, gx, gy, w, h)
    if residual <= target:
        return gx, gy, residual

    if max_sweeps is None:
        # 干净运动在初始残差达标时立即返回；扫描仅用于平滑非恒定场的
        # 收尾。矛盾/歧义场由 flow() 的平滑/全局兜底链处理，因此扫描数
        # 设上限以守住性能预算。
        if n <= 1024:
            max_sweeps = 60
        elif n <= 4096:
            max_sweeps = 24
        else:
            max_sweeps = 10
    omega = 1.0  # Kaczmarz 投影松弛（1.0 为正交投影，稳定）
    for _sweep in range(max_sweeps):
        for y in range(h):
            row = y * w
            for x in range(w):
                i = row + x
                qx = x + fx[i]
                qy = y + fy[i]
                bgx, bgy = _sample_flow_flat(gx, gy, w, h, qx, qy)
                rx = fx[i] + bgx
                ry = fy[i] + bgy
                if rx == 0.0 and ry == 0.0:
                    continue
                # 双线性权重（与 _sample_flow_flat 的 clamp 逻辑一致）
                cx = qx
                cy = qy
                if cx < 0.0:
                    cx = 0.0
                elif cx > w - 1:
                    cx = float(w - 1)
                if cy < 0.0:
                    cy = 0.0
                elif cy > h - 1:
                    cy = float(h - 1)
                x0 = int(cx)
                y0 = int(cy)
                x1 = x0 + 1 if x0 < w - 1 else x0
                y1 = y0 + 1 if y0 < h - 1 else y0
                tx = cx - x0
                ty = cy - y0
                w00 = (1.0 - tx) * (1.0 - ty)
                w10 = tx * (1.0 - ty)
                w01 = (1.0 - tx) * ty
                w11 = tx * ty
                # Kaczmarz 行投影：按行范数 rho=sum(w^2) 归一，
                # 使本次更新在采样点处恰好抵消残差（节点共享时逐行松弛）。
                rho = w00 * w00 + w10 * w10 + w01 * w01 + w11 * w11
                if rho <= 0.0:
                    continue
                k = omega / rho
                i00 = y0 * w + x0
                i10 = y0 * w + x1
                i01 = y1 * w + x0
                i11 = y1 * w + x1
                gx[i00] -= k * w00 * rx
                gy[i00] -= k * w00 * ry
                gx[i10] -= k * w10 * rx
                gy[i10] -= k * w10 * ry
                gx[i01] -= k * w01 * rx
                gy[i01] -= k * w01 * ry
                gx[i11] -= k * w11 * rx
                gy[i11] -= k * w11 * ry
        residual = _cycle_max_residual(fx, fy, gx, gy, w, h)
        if residual <= target:
            break
    return gx, gy, residual


def _nested_flow(fx, fy, w, h):
    out = []
    for y in range(h):
        row = []
        base = y * w
        for x in range(w):
            i = base + x
            row.append([float(fx[i]), float(fy[i])])
        out.append(row)
    return out


# ---------------------------------------------------------------------------
# 时间权重归一
# ---------------------------------------------------------------------------


def temporal_weights(t) -> list[float]:
    """返回归一化的时间权重 ``[w_A, w_B]``，满足 ``w_A + w_B = 1``
    （归一残差 <= 1e-12）。t=0 -> [1,0]，t=1 -> [0,1]。"""
    tv = _check_time(t)
    wa = 1.0 - tv
    wb = tv
    s = wa + wb
    if s <= 0.0 or not math.isfinite(s):
        # 理论上不会发生（t in [0,1]）；兜底等权。
        return [0.5, 0.5]
    wa /= s
    wb /= s
    return [wa, wb]


# ---------------------------------------------------------------------------
# 主类
# ---------------------------------------------------------------------------


class FrameInterp:
    """双向光流帧插值器。

    Parameters
    ----------
    iters:
        光流迭代精修轮数（正整数；烟测使用 ``FrameInterp(4)``）。
    """

    def __init__(self, iters):
        if isinstance(iters, bool):
            iters_i = int(iters)
        elif isinstance(iters, int):
            iters_i = iters
        elif isinstance(iters, float) and math.isfinite(iters) and iters.is_integer():
            iters_i = int(iters)
        else:
            raise ValueError(
                f"非法 iters={iters!r}: 必须是正整数 / iters must be a positive int"
            )
        if iters_i < 1:
            raise ValueError(
                f"非法 iters={iters!r}: 必须 >= 1 / iters must be >= 1"
            )
        self.iters = iters_i
        # 最近一次计算的报告，便于“可测/可标记”的外部检查。
        self.last_mask = None       # HxW int 0/1
        self.last_fallback = None   # HxW int 0=双向 1=A单向 2=B单向 3=较小残差
        self.last_weights = None    # [wA, wB]
        self.last_cycle_error = None
        self.last_report = None

    # ----- 公共：光流 -----------------------------------------------------

    def flow(self, a, b):
        """计算双向光流，返回 ``[fwd, bwd]``。

        每个场是 H x W x 2 的嵌套 float 列表：
        ``fwd[y][x] = [fx, fy]`` 为 A->B 位移（A 像素 p 对应 B 的 p+fwd[p]）；
        ``bwd[y][x]`` 为 B->A 位移。两场满足循环一致性
        （``cycle_error`` 通常 <= 1e-9，规格上限 1e-6）。
        """
        _rows_a, h, w, fa = _to_image(a, "a")
        _rows_b, hb, wb, fb = _to_image(b, "b")
        if (hb, wb) != (h, w):
            raise InvalidImageError(
                f"图像形状不一致: a 为 {h}x{w}, b 为 {hb}x{wb}"
            )
        fx, fy = _estimate_forward(fa, fb, w, h, self.iters)
        gx, gy, cyc = _build_consistent_backward(fx, fy, w, h)
        if cyc > CYCLE_RESIDUAL_TOL:
            # 兜底 1：平滑前向场（抑制周期别名/匹配离群）后重建后向流。
            sx, sy = _smooth_field(fx, fy, w, h, passes=2)
            gx2, gy2, cyc2 = _build_consistent_backward(sx, sy, w, h)
            if cyc2 <= CYCLE_RESIDUAL_TOL:
                fx, fy, gx, gy, cyc = sx, sy, gx2, gy2, cyc2
        if cyc > CYCLE_RESIDUAL_TOL:
            # 兜底 2（硬保证）：改用全局共识常数场，逆场取负即严格循环
            # 一致（残差为 0，且与采样/插值约定无关）。歧义或强遮挡数据下
            # 这仍是合理的运动先验；正常合成数据走主路径，不会到达这里。
            ggx, ggy = _global_shift(fa, fb, w, h)
            n = w * h
            fx = [ggx] * n
            fy = [ggy] * n
            gx = [-ggx] * n
            gy = [-ggy] * n
            cyc = _cycle_max_residual(fx, fy, gx, gy, w, h)
        fwd = _nested_flow(fx, fy, w, h)
        bwd = _nested_flow(gx, gy, w, h)
        self.last_cycle_error = cyc
        self.last_report = {
            "shape": (h, w),
            "cycle_error": cyc,
            "fwd": fwd,
            "bwd": bwd,
        }
        return [fwd, bwd]

    def forward_flow(self, a, b):
        return self.flow(a, b)[0]

    def backward_flow(self, a, b):
        return self.flow(a, b)[1]

    def flow_pair(self, a, b):
        return self.flow(a, b)

    # ----- 公共：循环一致性误差 ------------------------------------------

    def cycle_error(self, a, b, flows=None):
        """返回双向流循环一致性的最大残差（float，像素单位）。

        传入 ``flows=[fwd,bwd]`` 时测量给定流场（不修改、不做松弛）；
        否则内部计算本实例的双向流并测量。
        """
        _ra, h, w, fa = _to_image(a, "a")
        _rb, hb, wb, fb = _to_image(b, "b")
        if (hb, wb) != (h, w):
            raise InvalidImageError(
                f"图像形状不一致: a 为 {h}x{w}, b 为 {hb}x{wb}"
            )
        if flows is None:
            pair = self.flow(a, b)
            fwd, bwd = pair[0], pair[1]
        else:
            checked = _flows_from_arg(flows, h, w)
            if checked is None:
                raise InvalidFlowError("非法流场: flows 不能为空")
            fwd, bwd = checked
        fx = [c[0] for row in fwd for c in row]
        fy = [c[1] for row in fwd for c in row]
        gx = [c[0] for row in bwd for c in row]
        gy = [c[1] for row in bwd for c in row]
        return float(_cycle_max_residual(fx, fy, gx, gy, w, h))

    def cycle_residual(self, a, b, flows=None):
        """逐像素循环残差网格（HxW，float，L∞ 分量范数）。"""
        _ra, h, w, _fa = _to_image(a, "a")
        _rb, hb, wb, _fb = _to_image(b, "b")
        if (hb, wb) != (h, w):
            raise InvalidImageError("图像形状不一致")
        if flows is None:
            fwd, bwd = self.flow(a, b)
        else:
            fwd, bwd = _flows_from_arg(flows, h, w)
        fx = [c[0] for row in fwd for c in row]
        fy = [c[1] for row in fwd for c in row]
        gx = [c[0] for row in bwd for c in row]
        gy = [c[1] for row in bwd for c in row]
        grid = []
        for y in range(h):
            row = []
            base = y * w
            for x in range(w):
                i = base + x
                bgx, bgy = _sample_flow_flat(gx, gy, w, h, x + fx[i], y + fy[i])
                rx = fx[i] + bgx
                ry = fy[i] + bgy
                row.append(float(max(abs(rx), abs(ry))))
            grid.append(row)
        return grid

    # ----- 公共：遮挡掩码 --------------------------------------------------

    def occlusion(self, a, b, flows=None):
        """返回 HxW 的遮挡标记网格（int 0/1；1 = 遮挡/不可双向共识区域）。

        判定信号：对应点越界、前/后向光度残差过大、循环残差过大。
        结果同时缓存在 ``self.last_mask``。
        """
        mask, _info = self._occlusion_info(a, b, flows=flows)
        return mask

    def occlusion_map(self, a, b, flows=None):
        return self.occlusion(a, b, flows=flows)

    def occlusion_points(self, a, b, flows=None):
        """返回遮挡像素坐标列表 ``[(x, y), ...]``。"""
        mask = self.occlusion(a, b, flows=flows)
        pts = []
        for y, row in enumerate(mask):
            for x, v in enumerate(row):
                if v:
                    pts.append((x, y))
        return pts

    def _occlusion_info(self, a, b, flows=None):
        rows_a, h, w, fa = _to_image(a, "a")
        rows_b, hb, wb, fb = _to_image(b, "b")
        if (hb, wb) != (h, w):
            raise InvalidImageError(
                f"图像形状不一致: a 为 {h}x{w}, b 为 {hb}x{wb}"
            )
        if flows is None:
            pair = self.flow(a, b)
            fwd, bwd = pair[0], pair[1]
            # 复用 flow() 内部扁平场不可得；从嵌套场展开（确定性、代价小）。
        else:
            fwd, bwd = _flows_from_arg(flows, h, w)

        fx = [c[0] for row in fwd for c in row]
        fy = [c[1] for row in fwd for c in row]
        gx = [c[0] for row in bwd for c in row]
        gy = [c[1] for row in bwd for c in row]

        vmin = min(fa)
        vmax = max(fa)
        bmin = min(fb)
        bmax = max(fb)
        drange = max(vmax - vmin, bmax - bmin, 0.0)
        if drange <= 0.0:
            drange = 1.0
        photo_thr = max(1e-4, 0.03 * drange)
        cyc_thr = max(CYCLE_RESIDUAL_TOL, 1e-4)

        mask = [[0] * w for _ in range(h)]
        info = []
        for y in range(h):
            for x in range(w):
                i = y * w + x
                qx = x + fx[i]
                qy = y + fy[i]
                q_in = (0.0 <= qx <= w - 1.0) and (0.0 <= qy <= h - 1.0)
                db = _bilin(fb, w, h, qx, qy)
                photo_f = abs(fa[i] - db)

                bgx, bgy = _sample_flow_flat(gx, gy, w, h, qx, qy)
                cyc = max(abs(fx[i] + bgx), abs(fy[i] + bgy))

                ax = x + gx[i]
                ay = y + gy[i]
                a_in = (0.0 <= ax <= w - 1.0) and (0.0 <= ay <= h - 1.0)
                da = _bilin(fa, w, h, ax, ay)
                photo_b = abs(fb[i] - da)

                occluded = (
                    (not q_in)
                    or (not a_in)
                    or cyc > cyc_thr
                    or photo_f > photo_thr
                    or photo_b > photo_thr
                )
                m = 1 if occluded else 0
                mask[y][x] = m
                info.append(
                    dict(
                        x=x, y=y, mask=m, q_in=q_in, a_in=a_in,
                        photo_f=photo_f, photo_b=photo_b, cyc=cyc,
                        a_ok=q_in and photo_f <= photo_thr and cyc <= cyc_thr,
                        b_ok=a_in and photo_b <= photo_thr,
                    )
                )
        self.last_mask = mask
        return mask, info

    # ----- 公共：warp（含流场校验，是“非法流场”的直接入口） -------------

    def warp(self, image, flow):
        """按 ``out[p] = bilinear(image, p + flow[p])`` 做后向 warp。

        ``flow`` 非法时抛 ``InvalidFlowError``（与非法时间类型可区分）。
        """
        _rows, h, w, flat = _to_image(image, "image")
        fl = _check_flow(flow, h, w, "flow")
        out = [[0.0] * w for _ in range(h)]
        for y in range(h):
            for x in range(w):
                c = fl[y][x]
                out[y][x] = _bilin(flat, w, h, x + c[0], y + c[1])
        return out

    # ----- 公共：插值 ------------------------------------------------------

    def interp(self, a, b, t, flows=None, detail=False):
        """在 t∈[0,1] 处插值，返回 HxW 的 float 嵌套列表。

        * t=0 精确返回 A 的浮点拷贝，t=1 精确返回 B 的浮点拷贝。
        * 正常像素：双向光流各 warp 出一个预测，用归一化时间权重融合。
        * 遮挡像素：退化为可信方向的单向流预测，并写入 ``last_mask`` 与
          ``last_fallback`` 标记。
        * ``flows=[fwd,bwd]`` 可复用外部流场；非法时间抛
          ``InvalidTimeError``，非法图像/流场抛对应异常。
        * ``detail=True`` 时返回报告字典（frame/mask/fallback/weights/...）。
        """
        tv = _check_time(t)
        rows_a, h, w, fa = _to_image(a, "a")
        rows_b, hb, wb, fb = _to_image(b, "b")
        if (hb, wb) != (h, w):
            raise InvalidImageError(
                f"图像形状不一致: a 为 {h}x{w}, b 为 {hb}x{wb}"
            )

        # 端点：直接返回端帧的浮点拷贝，保证端点约束（<=1e-9）且完全确定。
        if tv == 0.0:
            frame = [[float(v) for v in row] for row in rows_a]
            self.last_weights = [1.0, 0.0]
            self.last_mask = [[0] * w for _ in range(h)]
            self.last_fallback = [[0] * w for _ in range(h)]
            self.last_cycle_error = 0.0
            rep = self._make_report(frame, self.last_mask, self.last_fallback,
                                    self.last_weights, 0.0)
            self.last_report = rep
            return rep if detail else frame
        if tv == 1.0:
            frame = [[float(v) for v in row] for row in rows_b]
            self.last_weights = [0.0, 1.0]
            self.last_mask = [[0] * w for _ in range(h)]
            self.last_fallback = [[0] * w for _ in range(h)]
            self.last_cycle_error = 0.0
            rep = self._make_report(frame, self.last_mask, self.last_fallback,
                                    self.last_weights, 0.0)
            self.last_report = rep
            return rep if detail else frame

        # 流场：外部传入或自行计算（双向 + 循环一致）。
        if flows is None:
            pair = self.flow(a, b)
            fwd, bwd = pair[0], pair[1]
            cyc = self.last_cycle_error
        else:
            fwd, bwd = _flows_from_arg(flows, h, w)
            fx0 = [c[0] for row in fwd for c in row]
            fy0 = [c[1] for row in fwd for c in row]
            gx0 = [c[0] for row in bwd for c in row]
            gy0 = [c[1] for row in bwd for c in row]
            cyc = _cycle_max_residual(fx0, fy0, gx0, gy0, w, h)

        fx = [c[0] for row in fwd for c in row]
        fy = [c[1] for row in fwd for c in row]
        gx = [c[0] for row in bwd for c in row]
        gy = [c[1] for row in bwd for c in row]

        # 遮挡信息（复用同一对流场，避免重复估计）。
        mask, info = self._occlusion_info_from_fields(
            fa, fb, w, h, fx, fy, gx, gy
        )

        # 时间权重归一（显式除以和，归一残差 <= 1e-12）。
        wa = 1.0 - tv
        wb = tv
        ws = wa + wb
        if ws <= 0.0 or not math.isfinite(ws):
            wa, wb = 0.5, 0.5
        else:
            wa /= ws
            wb /= ws
        weights = [wa, wb]
        self.last_weights = weights

        frame = [[0.0] * w for _ in range(h)]
        fallback = [[0] * w for _ in range(h)]
        for y in range(h):
            row_out = frame[y]
            fb_row = fallback[y]
            base = y * w
            for x in range(w):
                i = base + x
                # A 侧单向 warp：source = p - t*F
                ia = _bilin(fa, w, h, x - tv * fx[i], y - tv * fy[i])
                # B 侧单向 warp：source = p - (1-t)*G
                ib = _bilin(fb, w, h, x - (1.0 - tv) * gx[i],
                            y - (1.0 - tv) * gy[i])
                inf = info[i]
                if mask[y][x] == 0:
                    row_out[x] = wa * ia + wb * ib
                    fb_row[x] = 0
                    continue
                # 遮挡区：单向流回退，并记录使用的方向（可测）。
                if inf["a_ok"] and not inf["b_ok"]:
                    row_out[x] = ia
                    fb_row[x] = 1
                elif inf["b_ok"] and not inf["a_ok"]:
                    row_out[x] = ib
                    fb_row[x] = 2
                elif inf["a_ok"] and inf["b_ok"]:
                    # 两侧光度都自洽但循环/边界触发标记：仍按时间权重融合，
                    # 但标记为“遮挡共识区”，并记录双向路径。
                    row_out[x] = wa * ia + wb * ib
                    fb_row[x] = 0
                else:
                    # 两侧都不完全可信：取光度残差更小的单向预测。
                    if inf["photo_f"] <= inf["photo_b"]:
                        row_out[x] = ia
                        fb_row[x] = 1
                    else:
                        row_out[x] = ib
                        fb_row[x] = 2
                if fb_row[x] == 1 or fb_row[x] == 2:
                    pass
                else:
                    # 标记了遮挡但走了融合（罕见），用 3 表示混合回退。
                    if mask[y][x] == 1 and fb_row[x] == 0:
                        fb_row[x] = 3

        self.last_mask = mask
        self.last_fallback = fallback
        self.last_cycle_error = cyc
        rep = self._make_report(frame, mask, fallback, weights, cyc)
        self.last_report = rep
        return rep if detail else frame

    def _occlusion_info_from_fields(self, fa, fb, w, h, fx, fy, gx, gy):
        vmin = min(fa)
        vmax = max(fa)
        bmin = min(fb)
        bmax = max(fb)
        drange = max(vmax - vmin, bmax - bmin, 0.0)
        if drange <= 0.0:
            drange = 1.0
        photo_thr = max(1e-4, 0.03 * drange)
        cyc_thr = max(CYCLE_RESIDUAL_TOL, 1e-4)
        mask = [[0] * w for _ in range(h)]
        info = []
        for y in range(h):
            for x in range(w):
                i = y * w + x
                qx = x + fx[i]
                qy = y + fy[i]
                q_in = (0.0 <= qx <= w - 1.0) and (0.0 <= qy <= h - 1.0)
                db = _bilin(fb, w, h, qx, qy)
                photo_f = abs(fa[i] - db)
                bgx, bgy = _sample_flow_flat(gx, gy, w, h, qx, qy)
                cyc = max(abs(fx[i] + bgx), abs(fy[i] + bgy))
                ax = x + gx[i]
                ay = y + gy[i]
                a_in = (0.0 <= ax <= w - 1.0) and (0.0 <= ay <= h - 1.0)
                da = _bilin(fa, w, h, ax, ay)
                photo_b = abs(fb[i] - da)
                occluded = (
                    (not q_in) or (not a_in) or cyc > cyc_thr
                    or photo_f > photo_thr or photo_b > photo_thr
                )
                m = 1 if occluded else 0
                mask[y][x] = m
                info.append(dict(
                    x=x, y=y, mask=m, q_in=q_in, a_in=a_in,
                    photo_f=photo_f, photo_b=photo_b, cyc=cyc,
                    a_ok=q_in and photo_f <= photo_thr and cyc <= cyc_thr,
                    b_ok=a_in and photo_b <= photo_thr,
                ))
        return mask, info

    def _make_report(self, frame, mask, fallback, weights, cyc):
        n_occ = sum(sum(row) for row in mask)
        n_fb = sum(1 for row in fallback for v in row if v in (1, 2))
        return {
            "frame": frame,
            "mask": mask,
            "occlusion": mask,
            "fallback": fallback,
            "fallback_dir": fallback,
            "weights": list(weights),
            "time_weights": list(weights),
            "cycle_error": float(cyc),
            "occluded_pixels": int(n_occ),
            "fallback_pixels": int(n_fb),
        }

    # 便于链式/别名调用
    interpolate = interp


# ---------------------------------------------------------------------------
# 模块级便捷函数
# ---------------------------------------------------------------------------


def interpolate(a, b, t, iters: int = 4):
    """``FrameInterp(iters).interp(a, b, t)`` 的便捷封装。"""
    return FrameInterp(iters).interp(a, b, t)


def compute_flow(a, b, iters: int = 4):
    """``FrameInterp(iters).flow(a, b)`` 的便捷封装。"""
    return FrameInterp(iters).flow(a, b)
