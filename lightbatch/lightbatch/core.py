"""lightbatch 核心 API（初始未实现，仅标准库）。"""


class LightBatch:
    def __init__(self, max_batch):
        """构造"""
        raise NotImplementedError

    def pack(self, lights):
        """打包"""
        raise NotImplementedError

    def batches(self):
        """批数"""
        raise NotImplementedError
