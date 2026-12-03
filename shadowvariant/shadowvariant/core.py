"""shadowvariant 核心 API（初始未实现，仅标准库）。"""


class ShadowVariant:
    def __init__(self, bits, cull):
        """构造"""
        raise NotImplementedError

    def variants(self):
        """变体集合"""
        raise NotImplementedError

    def groups(self):
        """分组"""
        raise NotImplementedError
