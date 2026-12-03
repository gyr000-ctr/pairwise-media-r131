# texthreshold

## 题面（可直接粘贴）

纹理阈值（分块统计 + 自适应剔除）。约束：必须按块统计方差并自适应决定 mip 上限，mip 上限与解析式 ≤1e-12；方差低于阈值的块必须整体降到 1x1（可测）；块边界不产生接缝（相邻块 mip 差 ≤1，可测）；全平坦图必须全部降到最粗级；1 万块不超过 500 ms；非法块尺寸与非法阈值可区分报错。 工作目录为仓库内的 texthreshold/。 验收：cd texthreshold && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd texthreshold && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图形渲染
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
