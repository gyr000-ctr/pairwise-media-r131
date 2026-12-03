# shadowvariant

## 题面（可直接粘贴）

阴影变体（位掩码组合 + 变体剔除）。约束：必须用位掩码构造阴影变体键并按共享子表达去重分组，分组与按键暴力分组一致（≤1e-12）；被剔除的变体必须记录原因位（可测）；变体总数必须等于全组合数减去剔除数（≤1e-12）；位宽可导出且与解析式 ≤1e-12；1 万变体不超过 500 ms；非法位宽与非法剔除规则可区分报错。 工作目录为仓库内的 shadowvariant/。 验收：cd shadowvariant && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd shadowvariant && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图形渲染
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
