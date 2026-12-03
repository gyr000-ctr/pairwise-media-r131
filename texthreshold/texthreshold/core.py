"""texthreshold 核心 API（初始未实现，仅标准库）。"""


class TexThreshold:
    def __init__(self, block, var_thresh):
        """构造"""
        raise NotImplementedError

    def mips(self, image):
        """mip 上限"""
        raise NotImplementedError

    def apply(self, image):
        """应用"""
        raise NotImplementedError
