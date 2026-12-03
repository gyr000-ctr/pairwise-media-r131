"""frameinterp 核心 API（初始未实现，仅标准库）。"""


class FrameInterp:
    def __init__(self, iters):
        """构造"""
        raise NotImplementedError

    def flow(self, a, b):
        """双向流"""
        raise NotImplementedError

    def interp(self, a, b, t):
        """插值"""
        raise NotImplementedError
