"""shadowvariant 核心 API（仅标准库）。

阴影变体键用位掩码构造：``bits`` 个特征位产生 ``2 ** bits`` 个全组合键，
每个键是一个 ``[0, 2**bits)`` 内的整数。``cull`` 是剔除规则列表，每条规则
给出一个被剔除的位位置——只要变体键在该位上置位就被剔除。

被剔除的变体记录"原因位"：去重后的第 ``i`` 条剔除规则对应原因位 ``1 << i``，
一个变体若同时命中多条规则，其原因为各原因位的按位或。

存活变体按"共享子表达"去重分组：剔除位视为不关心位（don't-care），分组签名
为变体键在存活位上的投影（``key & ~cull_mask``）。该分组与逐位构造签名元组
的按键暴力分组在 :meth:`ShadowVariant.consistency_report` 中互相校验。
"""

import math

# 数值一致性容差（题面要求 ≤ 1e-12）。
EPS = 1e-12

# 位宽保护上限，避免误传超大位宽时尝试枚举天文数字的组合。
MAX_BITS = 24


class InvalidBitWidthError(ValueError):
    """非法位宽（bits 不是正整数或超出支持范围）。"""


class InvalidCullRuleError(ValueError):
    """非法剔除规则（cull 中的位位置越界或类型错误）。"""


def _is_real_int(x):
    """严格判定普通 int（排除 bool）。"""
    return isinstance(x, int) and not isinstance(x, bool)


def _numeric_equal(a, b, eps=EPS):
    """整数走精确相等，浮点走 ``|a-b| <= eps`` 的容差比较。"""
    if _is_real_int(a) and _is_real_int(b):
        return a == b
    return abs(float(a) - float(b)) <= eps


class ShadowVariant:
    """位掩码阴影变体集合：全组合枚举 + 规则剔除 + 共享子表达分组。"""

    def __init__(self, bits, cull):
        """构造阴影变体集合。

        Args:
            bits: 特征位宽，必须为正整数（bool 视为非法）。
            cull: 剔除规则，可迭代对象，元素为 ``[0, bits)`` 内的位位置；
                重复规则自动去重，非整数/越界位置抛 :class:`InvalidCullRuleError`。

        Raises:
            InvalidBitWidthError: 位宽非法。
            InvalidCullRuleError: 剔除规则非法，与位宽错误可区分。
        """
        # ---- 位宽校验（与剔除规则校验区分报错类型）----
        if not _is_real_int(bits):
            raise InvalidBitWidthError(
                "bits 必须为正整数，得到 %r" % (bits,)
            )
        if bits <= 0:
            raise InvalidBitWidthError(
                "bits 必须为正整数，得到 %r" % (bits,)
            )
        if bits > MAX_BITS:
            raise InvalidBitWidthError(
                "bits=%r 超出支持上限 %d" % (bits, MAX_BITS)
            )

        # ---- 剔除规则校验（去重保序）----
        try:
            cull_iter = iter(cull)
        except TypeError as exc:
            raise InvalidCullRuleError(
                "cull 必须为可迭代的位位置列表，得到 %r" % (cull,)
            ) from exc

        cull_bits = []
        seen = set()
        for rule in cull_iter:
            if not _is_real_int(rule):
                raise InvalidCullRuleError(
                    "剔除规则位位置必须为整数，得到 %r" % (rule,)
                )
            if rule < 0 or rule >= bits:
                raise InvalidCullRuleError(
                    "剔除规则位位置 %r 越界，合法范围为 [0, %d)" % (rule, bits)
                )
            if rule not in seen:
                seen.add(rule)
                cull_bits.append(rule)

        self._bits = bits
        self._cull_bits = cull_bits
        # 剔除位掩码：置位的位置代表不关心位。
        self._cull_mask = 0
        for b in cull_bits:
            self._cull_mask |= 1 << b

        self._build()
        # 构造即自洽：分组必须与暴力分组一致，计数/位宽解析式必须闭合。
        report = self.consistency_report()
        if report["max_abs_diff"] > EPS or not report["counts_closed"] \
                or not report["bitwidth_closed"]:
            raise RuntimeError("内部一致性校验失败: %r" % report)

    # ------------------------------------------------------------------ #
    # 核心构建
    # ------------------------------------------------------------------ #
    def _build(self):
        """枚举全组合，按位掩码剔除并按共享子表达分组。"""
        bits = self._bits
        cull_mask = self._cull_mask
        total = 1 << bits
        keep_mask = (total - 1) & ~cull_mask

        # 规则序号 -> 原因位（第 i 条去重规则对应 1 << i）。
        reason_bit = {b: 1 << i for i, b in enumerate(self._cull_bits)}

        surviving = []
        reasons = {}
        groups = {}

        for key in range(total):
            hit = key & cull_mask
            if hit:
                reason = 0
                for b in self._cull_bits:
                    if hit & (1 << b):
                        reason |= reason_bit[b]
                reasons[key] = reason
                continue
            surviving.append(key)
            # 共享子表达签名：剔除位清零后的存活位投影。
            sig = key & keep_mask
            bucket = groups.get(sig)
            if bucket is None:
                groups[sig] = [key]
            else:
                bucket.append(key)

        self._surviving = surviving
        self._reasons = reasons
        # 确定顺序：按签名升序，组内成员即枚举升序。
        self._groups = [(sig, groups[sig]) for sig in sorted(groups)]

    # ------------------------------------------------------------------ #
    # 公开查询 API
    # ------------------------------------------------------------------ #
    def variants(self):
        """存活变体键列表（位掩码整数，每次返回新列表）。"""
        return list(self._surviving)

    def count(self):
        """存活变体数（= 全组合数 - 剔除数）。"""
        return len(self._surviving)

    def full_count(self):
        """全组合数 ``2 ** bits``。"""
        return 1 << self._bits

    def culled_count(self):
        """被剔除的变体数。"""
        return len(self._reasons)

    def groups(self):
        """共享子表达去重分组。

        返回 ``list[dict]``，每项形如
        ``{"key": 签名掩码, "members": [变体键...], "size": 成员数}``，
        按签名升序排列；每次返回全新容器，调用方修改不影响内部状态。
        """
        return [
            {"key": sig, "members": list(members), "size": len(members)}
            for sig, members in self._groups
        ]

    def reasons(self):
        """被剔除变体的原因位映射 ``{变体键: 原因位掩码}``（新字典）。"""
        return dict(self._reasons)

    def bits(self):
        """导出特征位宽。"""
        return self._bits

    def cull_bits(self):
        """去重后的剔除位位置列表（保序副本）。"""
        return list(self._cull_bits)

    def cull_mask(self):
        """导出剔除位掩码（置位位置为不关心位）。"""
        return self._cull_mask

    def keep_mask(self):
        """导出存活位掩码。"""
        return (self.full_count() - 1) & ~self._cull_mask

    def bit_width(self):
        """导出位宽（同 :meth:`bits`，便于与解析式对照）。"""
        return self._bits

    # ------------------------------------------------------------------ #
    # 暴力参照与一致性
    # ------------------------------------------------------------------ #
    def groups_bruteforce(self):
        """按键暴力分组：逐存活位构造签名元组作为分组键。

        与 :meth:`groups` 的位掩码签名分组走完全不同的代码路径，用于交叉验证。
        """
        keep_positions = [b for b in range(self._bits)
                          if not (self._cull_mask & (1 << b))]
        buckets = {}
        order = []
        for key in self._surviving:
            sig = tuple(1 if key & (1 << b) else 0 for b in keep_positions)
            bucket = buckets.get(sig)
            if bucket is None:
                buckets[sig] = [key]
                order.append(sig)
            else:
                bucket.append(key)
        return [
            {"key": sig, "members": list(buckets[sig]), "size": len(buckets[sig])}
            for sig in order
        ]

    def consistency_report(self):
        """返回完整一致性报告（所有差值以绝对值给出，可直接对照 1e-12）。

        - ``count_*``：全组合/存活/剔除数与分组覆盖数；
        - ``counts_closed``：存活数 == 全组合数 - 剔除数，且分组恰好覆盖存活集；
        - ``bitwidth_analytic``：解析式 ``log2(全组合数)``；
        - ``bitwidth_closed``：导出位宽与解析式之差 ≤ 1e-12；
        - ``bruteforce_*``：暴力分组对照；
        - ``max_abs_diff``：两种分组在成员集合上的最大差异（0.0 即完全一致）。
        """
        full = self.full_count()
        surviving_n = len(self._surviving)
        culled_n = len(self._reasons)

        grouped_total = sum(len(members) for _, members in self._groups)
        counts_closed = (
            surviving_n == full - culled_n
            and full == surviving_n + culled_n
            and grouped_total == surviving_n
            and sorted(k for _, members in self._groups for k in members)
            == self._surviving
        )

        analytic_width = math.log2(full)
        width_diff = abs(float(self._bits) - analytic_width)
        bitwidth_closed = width_diff <= EPS

        # 位掩码分组 vs 按键暴力分组：比较每个签名桶的成员集合。
        bf = self.groups_bruteforce()
        opt_map = {sig: set(members) for sig, members in self._groups}
        # 暴力组的元组签名投影回位掩码签名后应一一对应。
        bf_map = {}
        for grp in bf:
            # 暴力组的元组签名按存活位位置投影回位掩码签名后应一一对应。
            i = 0
            key = 0
            for b in range(self._bits):
                if not (self._cull_mask & (1 << b)):
                    if grp["key"][i]:
                        key |= 1 << b
                    i += 1
            bf_map[key] = set(grp["members"])

        max_abs_diff = 0.0
        if set(opt_map.keys()) != set(bf_map.keys()):
            max_abs_diff = float("inf")
        else:
            for sig, opt_members in opt_map.items():
                if opt_members != bf_map[sig]:
                    max_abs_diff = float("inf")
                    break

        # 计数解析式差值（整数计数，差值应为精确 0）。
        count_diff = abs(surviving_n - (full - culled_n))

        return {
            "bits": self._bits,
            "full_count": full,
            "surviving_count": surviving_n,
            "culled_count": culled_n,
            "grouped_count": grouped_total,
            "group_count": len(self._groups),
            "counts_closed": counts_closed,
            "count_abs_diff": float(count_diff),
            "bitwidth_exported": self._bits,
            "bitwidth_analytic": analytic_width,
            "bitwidth_abs_diff": width_diff,
            "bitwidth_closed": bitwidth_closed,
            "bruteforce_group_count": len(bf),
            "max_abs_diff": max_abs_diff,
            "eps": EPS,
        }

    def check_consistency(self):
        """便捷布尔判定：分组/计数/位宽全部在 1e-12 容差内闭合。"""
        report = self.consistency_report()
        return (
            report["max_abs_diff"] <= EPS
            and report["counts_closed"]
            and report["bitwidth_closed"]
        )
