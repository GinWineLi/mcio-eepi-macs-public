# Scheduling domain rules

# 作业车间调度背景

作业车间调度（Job-Shop Scheduling）是生产制造中的经典问题。车间有若干台机器，
需要加工若干工件（job），每个工件包含多道工序（operation），每道工序在指定的
机器上加工固定时长。调度的目标是为每道工序分配开始时间，在满足所有约束的前提
下优化某个目标函数。

# 预定义规则（默认约束）

1. 所有机器在时刻 0 均处于空闲可用状态。
2. 工序一旦开始不可中断，必须连续加工到完成（不允许抢占）。
3. 工序间的切换时间/准备时间为零（若问题描述中未提及）。
4. 同一工件的工序必须按照给定的顺序依次加工（前一道结束、后一道才能开始）。
5. 同一台机器同一时刻最多加工一道工序（机器容量约束）。
6. 不同工件的工序之间没有跨工件的顺序依赖（除非问题描述中声明）。
7. 默认目标是最小化 makespan（全部工件的最大完工时间），除非问题描述中声明了其他目标。
8. 若问题描述中声明了"释放时间"（release time），指该工件的第一道工序不能在释放时间之前开始。
9. 若问题描述中声明了"机器不可用"（machine unavailability），指该机器在指定时间区间内不能加工任何工序。
10. 若问题描述中声明了"截止时间"（deadline），指该工件必须在截止时间前完成全部工序（硬约束）。
11. 加权延期惩罚（weighted tardiness） = Σ weight × max(0, 完工时间 - deadline)。权重和截止时间均从问题描述中读取。
12. 若问题描述中声明了事件（如设备故障、新工件到达、目标变更），需要基于原始排程做增量调整。
13. 事件发生后，原有已完成的工序不受影响，未开始的工序需要重新安排。

# 编码规则

1. 使用 OR-Tools CP-SAT 求解器建模。
2. 通过 fetch_data() 函数从 API 获取实例数据。
3. 使用 NewIntVar / NewIntervalVar / AddNoOverlap / AddMaxEquality 等 CP-SAT API。
4. 求解器配置：时间限制 600 秒、1 个 worker、seed 42（通过 solve_cp_model 统一管理）。
5. 最终排程必须以 schedule_json 格式输出（print("```schedule_json") + json.dumps(schedule) + print("```")）。
6. schedule 必须包含 view_id、environment_version、objective_type 字段和完整的 operations 列表（每条含 job_id/operation_id/machine_id/start/duration/end）。

# API 调用规则

1. GET /tasks
   描述：获取全部任务列表（question_id + NL 问题描述）

2. GET /tasks/{question_id}/view（默认返回当前 v1；static 任务返回 v0）
   描述：获取该问题的实例数据（机器列表、工件列表、每道工序的 machine_id 和 duration）
   注意：返回的是原始数据，不包含约束的解释或拆解——约束需要从 NL 问题描述中自行提取。

3. GET /tasks/{question_id}/events
   描述：获取该问题的事件信息（若有动态事件；static 场景返回空）
   事件类型可能包括：machine_unavailability（机器不可用区间）、late_added_job（新增工件）、
   objective_change（目标函数切换）、release_time（释放时间）。
API base URL is supplied by the runner through MCIO_ENV_API; candidates must call the public API rather than read local dataset files.
