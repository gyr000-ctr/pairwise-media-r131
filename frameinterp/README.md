# frameinterp

## 题面（可直接粘贴）

帧插值（双向光流 + 时间权重）。约束：必须用双向光流做帧插值并做时间权重归一（≤1e-12）；插值帧在 t=0 与 t=1 时分别等于两端帧（≤1e-9）；双向流必须满足循环一致性（残差 ≤1e-6，可测）；遮挡区必须用单向流回退并标记（可测）；1 万像素不超过 900 ms；非法时间与非法流场可区分报错。 工作目录为仓库内的 frameinterp/。 验收：cd frameinterp && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd frameinterp && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图形渲染
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
