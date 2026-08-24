# Bin Packing domain rules

# 装箱问题背景

装箱问题（Bin Packing）是物流仓储中的经典问题。仓库有若干货箱（bin），每个货箱
有最大承重（weight_cap）和最大容积（volume_cap）。需要将一批物品（item）分配到
货箱中，每个物品有重量（weight）、体积（volume）、类别（category）和优先级
（priority）。装箱的目标是在满足所有约束的前提下优化目标函数（最少货箱数或
最大化空间利用率）。

# 预定义规则（默认约束）

1. 每个物品必须完整装入某个货箱，不能拆分到多个货箱。
2. 每个物品只能放入一个货箱（恰好分配一次）。
3. 若货箱中至少有一个物品，则该货箱被标记为"已使用"；空货箱不计入货箱数。
4. 货箱之间相互独立，不存在"货箱之间的先后顺序"或"货箱之间的容量共享"。
5. 物品类别：food（食品）、electronics（电子）、glass（玻璃）、general（普通）。
6. "玻璃单独装箱"：类别为 glass 的物品不能与任何其他类别的物品放在同一货箱（硬约束）。
7. "食品电子分箱"：类别为 food 的物品与类别为 electronics 的物品不能放在同一货箱（硬约束）。
8. 区域限制：区域（zone）为 C 的货箱只能装入类别为 general 的物品；zone A/B 无类别限制。
9. 优先级含义：priority=1 的物品必须装入（硬约束，不可遗漏）；priority=2/3 的物品尽量装入（软约束，若空间不足可舍弃）。
10. "同类物品尽量放一起"是软约束（非强制），不满足不导致方案无效，但会降低约束满足评分。
11. 默认目标是最小化使用的货箱数（min_bins），除非问题描述中声明了其他目标。
12. 若问题描述中声明了事件（货箱不可用、新增物品、容量变化、目标切换），需要基于原始装箱方案做增量调整。
13. 事件发生后，已完成封闭的货箱不受影响，仅影响未开始或可调整的部分。

# 编码规则

1. 使用 OR-Tools CP-SAT 求解器建模。
2. 通过 fetch_data() 函数从 API 获取实例数据。
3. CP-SAT 变量：assign[item, bin]（0/1，物品是否放入箱子）、bin_used[bin]（0/1，箱子是否被使用）。
4. 每个物品恰好一个箱子：model.AddExactlyOne(assign[item, bin] for bin in bins)。
5. 容量约束：每个箱子的物品总重量 ≤ 该箱承重，物品总体积 ≤ 该箱容积。
6. 分箱约束使用 Add(assign[glass, bin] + assign[non_glass, bin] <= 1) 等线性约束。
7. 求解器配置：时间限制 600 秒、1 个 worker、seed 42（通过 solve_cp_model 统一管理）。
8. 最终方案必须以 schedule_json 格式输出（print("```schedule_json") + json.dumps(schedule) + print("```")）。
9. schedule 必须包含 view_id、environment_version、objective_type 字段和完整的 assignments 列表（每条含 item_id/bin_id）。

# API 调用规则

1. GET /tasks
   描述：获取全部任务列表（question_id + NL 问题描述）

2. GET /tasks/{question_id}/view（默认返回当前 v1；static 任务返回 v0）
   描述：获取该问题的实例数据（货箱列表含 bin_id/weight_cap/volume_cap/zone；物品列表含 item_id/weight/volume/category/priority）
   注意：返回的是原始数据，不包含约束的解释或拆解——约束需要从 NL 问题描述中自行提取。

3. GET /tasks/{question_id}/events
   描述：获取该问题的事件信息（若有动态事件；static 场景返回空）
   事件类型可能包括：bin_unavailable（货箱不可用）、new_items（新增物品）、
   capacity_change（货箱容量变化）、objective_switch（目标函数切换）。
API base URL is supplied by the runner through MCIO_ENV_API; candidates must call the public API rather than read local dataset files.
