# lightbatch

## 题面（可直接粘贴）

光源批处理（分桶 + 参数打包 + 计数裁剪）。约束：必须把光源按通道掩码分桶并打包参数，打包后参数缓冲区与逐光源顺序写入一致（≤1e-12）；每批上限可配且超出拆批但顺序不变（可测）；掩码为 0 的光源必须被剔除（可测）；批数等于分桶后批数之和（≤1e-12）；1 万光源不超过 500 ms；非法批上限与非法掩码可区分报错。 工作目录为仓库内的 lightbatch/。 验收：cd lightbatch && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd lightbatch && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图形渲染
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
