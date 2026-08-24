# Travel domain rules

# 预定义规则

1. 每日应选择一个景点(attraction)、三个餐厅(restaurant)、一个酒店(hotel)以及酒店和景点间的交通方式
2. 每天固定两次市内移动，即酒店和景点的往返
3. 最后一天无酒店，最后一天的交通为前一晚酒店与最后一天景点间的交通
4. 每日活动时间小于等于840分钟
5. 出发/返程跨城交通时间不计入每日活动时间
6. 跨城交通费用计入对应日期
7. 第一天上午出发，最后一天返程
8. 每个酒店均容纳2人，当人数超出2人时，每超出2人需增加一个酒店价格（按任务人数计算所需酒店数量）
9. transport mode若是taxi则单次可载4人
10. 忽略出发城市的市内移动过程
11. 若未提及预算，则默认不限制预算，此时抛弃 budget_rule 预算约束；若题目给出预算，则必须保留/添加 budget_rule 预算约束
12. 求解器限制为scip求解器
13. 景点名称可能是地点的简称，不应该使用"=="进行完全匹配，而应使用"in"进行包含关系匹配


# 编码规则

1. 代码应基于当前任务、运行时公开数据和本文件的领域契约编写；
2. 不允许修改数据读入、数据定义等相关代码，仅允许修改建模部分的约束、目标函数等代码
3. 必须以"print(f"```generated_plan   {plan}   ```")"的格式输出最终生成的计划
4. 必须以'```python  '与'  ```'包裹代码段


# api调用规则

1. GET  /cross-city-transport/?origin_city={origin_city}&destination_city={destination_city}
GET  /cross-city-transport/?origin_city=<origin_city>&destination_city=<destination_city>
描述：获取跨城市交通方案（火车列表）
```json
[
    {
        "origin_id": "<origin_id>",
        "destination_id": "<destination_id>",
        "train_number": "<train_number>",
        "duration": "735",
        "cost": "298",
        "origin_station": "<origin_station>",
        "destination_station": "<destination_station>"
    },
    ...
]
```

2. GET  /train?train_number={train_number}&origin_id={origin_id}&destination_id={destination_id}
GET  /train?train_number=<train_number>&origin_id=<origin_id>&destination_id=<destination_id>
描述：根据车次ID查询火车方案详情
```json
{
    "train_number": "<train_number>",
    "origin_id": "<origin_id>",
    "origin_city": "<origin_city>",
    "origin_station": "<origin_station>",
    "destination_id": "<destination_id>",
    "destination_city": "<destination_city>",
    "destination_station": "<destination_station>",
    "price": "227",
    "duration": "1153"
}
```

3. GET  /poi-data/{city_name}
GET  /poi-data/<city_name>
描述：获取城市内全量POI数据（景点、酒店、餐厅）
```json
{
    "attractions": [
        {
            "id": "<origin_id>",
            "name": "<attraction_name>",
            "cost": 30.0,
            "type": "<attraction_type>",
            "rating": 4.6,
            "duration": 120
        },
        ...
    ],
    "accommodations": [
        {
            "id": "<accommodation_id>",
            "name": "<accommodation_name>",
            "cost": 2001.0,
            "type": "<accommodation_type>",
            "rating": 4.4,
            "feature": "<features>"
        },
        ...
    ],
    "restaurants": [
        {
            "id": "<restaurant_id>",
            "name": "<restaurant_name>",
            "cost": 861.0,
            "type": "<restaurant_type>",
            "duration": 60,
            "rating": 4.3,
            "recommended_food": "<recommended_food>"
        },
        ...
    ]
}
```

4. GET  /attractions/{city_name}?limit={limit}
GET  /attractions/<city_name>?limit=10
描述：获取景点列表 (Attractions)
```json
[
    {
        "id": "<attraction_id>",
        "name": "<attraction_name>",
        "cost": 0.0,
        "type": "<attraction_type>",
        "rating": 4.6,
        "duration": 60.0
    },
    ...
]
```

5. GET  /accommodations/{city_name}?limit={limit}
GET  /accommodations/<city_name>?limit=10
描述：获取酒店列表 (Accommodations)
```json
[
    {
        "id": "<accommodation_id>",
        "name": "<accommodation_name>",
        "cost": 2001.0,
        "type": "<accommodation_type>",
        "rating": 4.4,
        "feature": "<features>"
    },
    ...
]
```

6. GET  /restaurants/{city_name}?limit={limit}
GET  /restaurants/<city_name>?limit=10
描述：获取餐厅列表 (Restaurants)
```json
[
    {
        "id": "<restaurant_id>",
        "name": "<restaurant_name>",
        "cost": 861.0,
        "type": "<restaurant_type>",
        "duration": 60.0,
        "rating": 4.3,
        "recommended_food": "<recommended_food>"
    },
    ...
]
```

7. GET  /poi/{poi_id}
GET  /poi/<poi_id>
描述：通过节点ID查询POI详情
```json
{
    "id": "<poi_id>",
    "name": "<poi_name>",
    "cost": 20.0,
    "type": "<attraction_type>",
    "rating": 4.7,
    "duration": "60",
    "city_name": "<city_name>"
}
```

8. GET  /intra-city-transport/{city_name}
GET  /intra-city-transport/<city_name>
描述：获取城市内所有交通路径（键为"起点id,终点id"，值为taxi/bus两种交通方式）
```json
{
    "<origin_id>,<origin_id>": {
        "taxi_duration": "30",
        "taxi_cost": "42.1472",
        "bus_duration": "65",
        "bus_cost": "3"
    },
    "<origin_id>,<destination_id>": {
        "taxi_duration": "11",
        "taxi_cost": "14.0",
        "bus_duration": "62",
        "bus_cost": "3"
    },
    ...
}
```

9. POST /transport-params
POST /transport-params 
(Body: {"origin_id": "<origin_id>", "destination_id": "<destination_id>"})
描述：获取两点间精准交通参数
```json
{
    "bus_duration": 65.0,
    "bus_cost": 3.0,
    "taxi_cost": 42.1472,
    "taxi_duration": 30.0
}
```

10. GET  /all-cities
GET  /all-cities
描述：获取所有已注册城市列表
```json
[
    {
        "city_code": "<city_code>",
        "city_name": "<city_name>"
    },
    ...
]
```

# Pyomo 编码禁忌（防止构建错误）

1. **禁止在约束/目标函数/Expression 的 rule 函数里用 `if model.<Var> == x`、`and/or/in` 直接判断 Pyomo 变量**——构建时变量值未知，会报 `Cannot convert non-constant Pyomo expression to bool`。
   - 需要"选中才计入"：直接乘以变量，如 `total += model.select_attr[d, a] * cost`；
   - 需要二选一：`model.trans_mode[d] * taxi_cost + (1 - model.trans_mode[d]) * bus_cost`（若 trans_mode 是 ±1 编码先转 0/1：`(var + 1) / 2`）；
   - 需要"选中才生效"的约束：big-M，如 `expr <= model.var * BIG_M`。
2. **约束 rule 必须返回 Pyomo 表达式或 `pyo.Constraint.Skip` / `pyo.Constraint.Feasible`，禁止返回 Python `True`/`False`**（否则报 `Invalid constraint expression ... trivial Boolean`）。
   - `if` 分支只允许判断索引/常量（如 `d == travel_days`、`i in subset`），不允许判断 Var。
3. 若遇到上述错误，依据 Pyomo 文档、当前代码和运行时反馈改写为合法的符号约束。
