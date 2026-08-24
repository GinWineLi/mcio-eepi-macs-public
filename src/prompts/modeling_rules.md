# Travel domain modeling contract

本文件是旅行规划领域的通用建模与输出契约。不包含具体题目、样本任务、固定实体、参考程序或评测选择逻辑。题目约束和实体值必须来自当前任务文本与运行时公开 API；领域默认值来自 `domains/travel/rules.md`。

## Model structure

保持以下变量语义；索引集合和数据内容必须从运行时公开数据构造：

```python
model.select_attr = pyo.Var(model.days, model.attractions, domain=pyo.Binary)
model.select_hotel = pyo.Var(model.accommodations, domain=pyo.Binary)
model.select_rest = pyo.Var(model.days, model.restaurants, domain=pyo.Binary)
model.trans_mode = pyo.Var(model.days, domain=pyo.Binary)
model.select_train_departure = pyo.Var(model.train_departure, domain=pyo.Binary)
model.select_train_back = pyo.Var(model.train_back, domain=pyo.Binary)
model.attr_hotel = pyo.Var(
    model.days, model.attractions, model.accommodations,
    domain=pyo.Binary, initialize=0, bounds=(0, 1),
)
```

## Required structure

除非当前任务或 `rules.md` 明确改变，模型应保持：

1. 每天选择一个景点和规定数量的餐厅；
2. 每个住宿夜选择一个酒店，并保持酒店与景点的联动关系；
3. 分别选择一个去程和一个返程跨城交通方案；
4. 遵守 `rules.md` 给出的每日时间、交通、人数、预算和最后一天规则；
5. 目标函数包含任务要求的目标分量，不凭空增加预算、阈值或惩罚；
6. 选择结果必须从求解后的变量值提取，并完整写入规定的输出结构。

## Output contract

生成的旅行计划必须严格使用以下键名和嵌套结构：

- 顶层：`budget`、`peoples`、`travel_days`、`origin_city`、`destination_city`、`start_date`、`end_date`、`daily_plans`、`departure_trains`、`back_trains`；
- 日期使用 `YYYY年MM月DD日`，日期字段保持零填充；
- `daily_plans` 是长度等于 `travel_days` 的列表；每天包含 `date`、`cost`、`cost_time`、`hotel`、`attractions`、`restaurants`、`transport`；
- 每天的 `attractions` 是单个景点对象，`restaurants` 是 `[ {"restaurant": {...}} ]` 形式的数组；
- 最后一天的 `hotel` 为字符串 `"null"`，但 `transport` 仍为非空对象；
- `transport` 是包含 `mode`、`cost`、`duration` 的对象，`mode` 只能使用运行时规则允许的值；
- `departure_trains` 和 `back_trains` 是包含车次和起终点标识的单个对象，而不是列表。

输出代码必须按 `rules.md` 指定的 marker 和 JSON 序列化方式打印计划。

## General implementation safeguards

- 点名实体、评分、价格和偏好必须依据当前任务与公开 API 数据建立；优先使用实体 ID，名称匹配只能作为输入解析辅助；
- 不要在生成器中用关键词过滤来构造可能为空的硬约束；需要软偏好时使用全索引系数或显式松弛变量；
- Pyomo 变量只能出现在符号表达式中，不得在 Python `if`、`and`、`or` 或容器成员判断中求值；
- 约束规则返回 Pyomo 表达式、`pyo.Constraint.Skip` 或 `pyo.Constraint.Feasible`，不要返回 Python 布尔值；
- 存储字典数据的 `pyo.Param` 显式声明 `within=pyo.Any`；
- API 字段可能缺失，读取字典字段时使用合理默认值并检查数值转换；
- 求解结束后先检查 termination 状态和可用解，再调用 `pyo.value` 提取结果；提取和输出失败时打印可诊断信息；
- 求解器时间上限必须遵守 `rules.md` 和运行配置，不得为了某个任务写入固定的任务专属时间值；
- 修复已有代码时保留仍由题目和 `rules.md` 要求的约束，不因重写而静默删除。
