try:
    from .utils.common_utils import load_json_file, save_json_file, truncate_to_percentage
except ImportError:  # direct ``python benchmark/evaluate/evaluate.py`` invocation
    from utils.common_utils import load_json_file, save_json_file, truncate_to_percentage
import argparse
import subprocess
import sys
import os
import json
import glob
import hashlib
from datetime import datetime, time, timedelta
import time
import ast
import requests
import random
import uuid



# P3：评估期间 API 连接级（harness）故障计数；>0 时整次评估无效（不伪装成方法零分）
_API_HARNESS_FAILURES = 0



def _harness_failure(reason: str) -> None:
    """记录一次 API 连接级（harness）故障（连接/超时/5xx/非 JSON 响应）。"""
    global _API_HARNESS_FAILURES
    _API_HARNESS_FAILURES += 1
    print(f"[HARNESS-API] {reason}")


def reset_harness_failures() -> None:
    global _API_HARNESS_FAILURES
    _API_HARNESS_FAILURES = 0


def harness_failures() -> int:
    return _API_HARNESS_FAILURES


GOLD_REQUIRED_KEYS = ("budget", "peoples", "travel_days", "start_date", "end_date",
                     "origin_city", "destination_city", "departure_trains", "back_trains")
PUBLIC_TASK_COUNT = 60
def validate_gold(gold_path: str, task_ids, expected_questions=None) -> None:
    """gold 完整性、schema 和题目文本一致性校验；失败则整次评估 invalid。"""
    gold_ids = set(os.path.basename(f)[3:-5] for f in glob.glob(f"{gold_path}/id_*.json"))
    missing_gold = sorted(set(task_ids) - gold_ids, key=lambda x: int(x))
    if missing_gold:
        raise SystemExit(f"[FATAL] gold 缺失 {len(missing_gold)} 个任务: {missing_gold}，评估运行无效")
    problems = []
    for qid in sorted(task_ids, key=lambda x: int(x)):
        p = os.path.join(gold_path, f"id_{qid}.json")
        try:
            gold = load_json_file(p)
        except Exception as e:  # noqa: BLE001
            problems.append(f"id_{qid}: malformed JSON ({e})")
            continue
        if not isinstance(gold, dict):
            problems.append(f"id_{qid}: 非对象")
            continue
        if str(gold.get("query_id")) != str(qid):
            problems.append(f"id_{qid}: query_id 不匹配 {gold.get('query_id')!r}")
            continue
        if expected_questions is not None and str(qid) in expected_questions:
            if gold.get("query") != expected_questions[str(qid)]:
                problems.append(f"id_{qid}: query 与权威任务文本不一致")
                continue
        missing_keys = [k for k in GOLD_REQUIRED_KEYS if k not in gold]
        if missing_keys:
            problems.append(f"id_{qid}: 缺关键字段 {missing_keys}")
    if problems:
        raise SystemExit(f"[FATAL] gold schema 损坏 {len(problems)} 处: {problems[:10]}，评估运行无效")


def probe_api(url: str, gold_path: str, task_ids) -> None:
    """评分前 API 健康检查：用 gold 派生的真实 id 探测三类端点；harness 故障 → FATAL。"""
    reset_harness_failures()
    first_id = str(sorted(task_ids, key=lambda x: int(x))[0])
    gold = load_json_file(os.path.join(gold_path, f"id_{first_id}.json"))
    poi_id = (gold.get("attractions") or [None])[0] or (gold.get("hotels") or [None])[0] or (gold.get("restaurants") or [None])[0]
    dep = gold.get("departure_trains") or {}
    back = gold.get("back_trains") or {}
    errors = []
    if poi_id is not None:
        _d, err = get_poi_data(url, poi_id, gold.get("destination_city", ""))
        if err != "success":
            errors.append(f"GET /poi/{poi_id}: {err}")
    if dep.get("train_number"):
        _d, err = get_train_data(url, dep["train_number"], dep.get("origin_id"), dep.get("destination_id"))
        if err != "success":
            errors.append(f"GET /train(dep): {err}")
    if back.get("train_number"):
        _d, err = get_train_data(url, back["train_number"], back.get("origin_id"), back.get("destination_id"))
        if err != "success":
            errors.append(f"GET /train(back): {err}")
    # transport-params 是 POI 间市内交通；用 gold 景点对探测（火车站 id 不适用）
    poi_a = (gold.get("attractions") or [None])[0]
    poi_b = (gold.get("attractions") or [None])[1] or (gold.get("restaurants") or [None])[0]
    if poi_a and poi_b and poi_a != poi_b:
        _d, err = get_transport_data(url, poi_a, poi_b)
        if err != "success":
            errors.append(f"POST /transport-params: {err}")
    if errors or harness_failures() > 0:
        raise SystemExit(f"[FATAL] API 健康检查失败（harness 故障，评估无效）: {errors}")
    reset_harness_failures()




def parse_parameters():
    parser = argparse.ArgumentParser(description='manual to this script')
    parser.add_argument('--pred_path', type=str, required=True, default='')
    parser.add_argument('--gold_path', type=str, default='data/travel_public_60/gold_reference')
    parser.add_argument('--save_path', type=str, default='output/evaluation')
    parser.add_argument('--mode', type=str, default='first_match', choices=('first_match', 'second_match'), help='评分模式：first_match=ER×(0.7AR+0.3ECR)（默认）；second_match=额外乘 ART')
    parser.add_argument('--url', type=str, default='http://localhost:8012')
    parser.add_argument('--tasks_path', type=str, default='data/travel_public_60/tasks.json', help='固定的 60 题公开样本，用于校验 predict 完整性')
    parser.add_argument('--strict', action='store_true', help='严格模式：predict 不完整（缺失/重复）直接终止并保存 preflight 报告（默认记零继续）')
    parser.add_argument('--overwrite', action='store_true', help='允许覆盖已存在的运行目录（默认拒绝）')
    args = parser.parse_args()
    return args


def is_equal(a, b):
    return str(a) == str(b)

def get_poi_data(url, poi_id, city):
    """从api获取所需数据"""
    try:
        response = requests.get(url + f"/poi/{poi_id}")
        response.raise_for_status()
        return response.json(), "success"
    except requests.exceptions.HTTPError as http_err:
        _status = getattr(http_err.response, "status_code", None)
        if _status is not None and _status >= 500:
            _harness_failure(f"HTTP {_status}: {http_err}")
        error = f"HTTP错误: {http_err}"
    except requests.exceptions.ConnectionError as conn_err:
        _harness_failure(f"连接错误: {conn_err}")
        error = f"连接错误: {conn_err}"
    except requests.exceptions.Timeout as timeout_err:
        _harness_failure(f"请求超时: {timeout_err}")
        error = f"请求超时: {timeout_err}"
    except requests.exceptions.RequestException as req_err:
        _harness_failure(f"请求异常: {req_err}")
        error = f"请求异常: {req_err}"
    except ValueError as json_err:
        _harness_failure(f"JSON解析错误: {json_err}")
        error = f"JSON解析错误: {json_err}"
    return {}, error


def get_train_data(url, train_number, origin_id, destination_id):
    """获取某个车次在A车站->B车站的数据 """
    try:
        response = requests.get(url + f"/train?train_number={train_number}&origin_id={origin_id}&destination_id={destination_id}")
        response.raise_for_status()
        return response.json(), "success"
    except requests.exceptions.HTTPError as http_err:
        _status = getattr(http_err.response, "status_code", None)
        if _status is not None and _status >= 500:
            _harness_failure(f"HTTP {_status}: {http_err}")
        error = f"HTTP错误: {http_err}"
    except requests.exceptions.ConnectionError as conn_err:
        _harness_failure(f"连接错误: {conn_err}")
        error = f"连接错误: {conn_err}"
    except requests.exceptions.Timeout as timeout_err:
        _harness_failure(f"请求超时: {timeout_err}")
        error = f"请求超时: {timeout_err}"
    except requests.exceptions.RequestException as req_err:
        _harness_failure(f"请求异常: {req_err}")
        error = f"请求异常: {req_err}"
    except ValueError as json_err:
        _harness_failure(f"JSON解析错误: {json_err}")
        error = f"JSON解析错误: {json_err}"
    return {}, error


def get_transport_data(url, origin_id, destination_id):
    """获取两点间公交、打车数据 """
    try:
        data = {"origin_id": origin_id, "destination_id": destination_id}
        data = json.dumps(data, indent=4, sort_keys=True, ensure_ascii=False)
        response = requests.post(url + f"/transport-params", data = data)
        response.raise_for_status()
        return response.json(), "success"
    except requests.exceptions.HTTPError as http_err:
        _status = getattr(http_err.response, "status_code", None)
        if _status is not None and _status >= 500:
            _harness_failure(f"HTTP {_status}: {http_err}")
        error = f"HTTP错误: {http_err}"
    except requests.exceptions.ConnectionError as conn_err:
        _harness_failure(f"连接错误: {conn_err}")
        error = f"连接错误: {conn_err}"
    except requests.exceptions.Timeout as timeout_err:
        _harness_failure(f"请求超时: {timeout_err}")
        error = f"请求超时: {timeout_err}"
    except requests.exceptions.RequestException as req_err:
        _harness_failure(f"请求异常: {req_err}")
        error = f"请求异常: {req_err}"
    except ValueError as json_err:
        _harness_failure(f"JSON解析错误: {json_err}")
        error = f"JSON解析错误: {json_err}"
    return {}, error



# 生成中间日期
def generate_date_range(start_date, end_date, travel_days, date_format="%Y年%m月%d日"):
    start = datetime.strptime(start_date, date_format)
    end = datetime.strptime(end_date, date_format)
    return [
        (start + timedelta(days=i)).strftime(date_format) 
        for i in range(travel_days)
    ]
    
def calculate_er(code_path):
    """新口径（2026-08-09）：代码层面可执行率。

    忽略求解器约束/目标/求解失败（infeasible），仅语法错误/import/超时算不可执行。
    返回 (er: 1|0, stdout: str, status: str)。status 含分类标签。
    """
    if not os.path.exists(code_path):
        return 0, "", "MISSING:文件不存在"
    if not code_path.endswith('.py'):
        return 0, "", "FORMAT:不是.py文件"
    # 1) py_compile 快速筛语法错误
    try:
        import py_compile as _pyc
        _pyc.compile(code_path, doraise=True)
    except Exception as e:
        return 0, "", f"SYNTAX:{str(e)[:120]}"
    # 2) 执行
    try:
        result = subprocess.run(
            [sys.executable, code_path],
            capture_output=True,
            text=True,
            timeout=300
        )
        combined = (result.stdout or "") + "\n" + (result.stderr or "")
        # 2a) import 错误
        if "ModuleNotFoundError" in (result.stderr or "") or "ImportError" in (result.stderr or ""):
            return 0, result.stdout, f"IMPORT:{_tail(result.stderr, 120)}"
        # 2b) 代码层面 Traceback（排除 infeasible——仅求解器返回）
        if result.returncode != 0 or "Traceback" in (result.stderr or ""):
            if "infeasible" in combined.lower():
                return 1, result.stdout, "OK:求解器 infeasible（代码可执行）"
            return 0, result.stdout, f"TRACEBACK:{_tail(result.stderr, 120)}"
        # 2c) exit=0：代码正常执行完
        return 1, result.stdout, "OK"
    except subprocess.TimeoutExpired:
        return 0, "", "TIMEOUT:>300s"
    except Exception as e:
        return 0, "", f"SYNTAX:{str(e)[:120]}"


def _tail(s: str, n: int = 120) -> str:
    """截取 stderr 尾部（不发全量到 status）。"""
    s = str(s or "")
    return s[-n:] if len(s) > n else s
# def extract_poi(plan):
#     """
#     提取计划中所有poi
#     """

#     # 提取火车车次
#     departure_train_number = data['departure_trains']['train_number']
#     back_train_number = data['back_trains']['train_number']
    
#     # 初始化集合存储各类型ID（用集合自动去重）
#     hotel_ids = set()
#     attraction_ids = []
#     restaurant_ids = []
    
#     # 遍历每日计划
#     for day in data['daily_plans']:
#         # 提取酒店ID
#         if 'hotel' in day and day['hotel'] and isinstance(day['hotel'], dict):
#             hotel_ids.add(day['hotel']['id'])
            
#         # 提取景点ID
#         attraction_ids.append(day['attractions']['id'])
        
#         # 提取餐厅ID
#         for meal in day['restaurants']:
#             restaurant_ids.append(meal['restaurant']['id'])
    
#     # 按JSON要求格式化结果
#     return {
#         "departure_train_number": departure_train_number,
#         "back_train_number": back_train_number,
#         "hotels": ",".join(hotel_ids),  
#         "attractions": attraction_ids,
#         "restaurants": restaurant_ids
#     }
#     return poi_set, ""

def Basic_Constrain(url, plan, gold_plan):
    """
    检查poi是否合理
    检查城市、天数、预算、人数是否一致
    检查是否有出发/返程火车,
    检查是否每天都有一个景点、三个餐饮、一个住宿（最后一天除外）以及交通方式，
    """
    total_cons = 0
    gold_cons = 0
    state = ""

    # 总开销
    total_cost = 0
    budget = gold_plan['budget']
    peoples = 1

    total_cons += 1
    try:
        # 检查预算
        if is_equal(gold_plan['budget'], plan['budget']): 
            gold_cons += 1
        else:
            state += f"预算信息错误;"
    except:
        state += f"预算字段缺失;"

    total_cons += 1
    try:
        # 检查人数
        if is_equal(gold_plan['peoples'], plan['peoples']): 
            gold_cons += 1
        else:
            state += f"人数错误;"
    except:
        state += f"人数字段缺失;"

    total_cons += 1
    try:
        # 检查日期一致性
        if is_equal(gold_plan["travel_days"], plan["travel_days"]): 
            gold_cons += 1
        else:
            state += f"计划天数错误;"
    except:
        state += f"计划天数字段缺失;"


    total_cons += 1
    try:
        if is_equal(gold_plan['start_date'] , plan['start_date']):
            gold_cons += 1
        else:
            state += f"开始日期错误;"
    except:
        state += f"开始日期字段缺失;"
    
    multi_stage = False
    if 'intermediate_date' in gold_plan.keys():
        multi_stage = True

    if multi_stage:
        total_cons += 1
        try:
            if is_equal(gold_plan['intermediate_date'] , plan['intermediate_date']):
                gold_cons += 1
            else:
                state += f"中转日期错误;"
        except:
            state += f"中转日期字段缺失;"

    total_cons += 1
    try:
        if is_equal(gold_plan['end_date'] , plan['end_date']):
            gold_cons += 1
        else:
            state += f"结束日期错误;"
    except:
        state += f"结束日期字段缺失;"

    total_cons += 1
    origin_city = gold_plan['origin_city']
    
    if multi_stage:
        intermediate_city = gold_plan['intermediate_city']

    destination_city = gold_plan['destination_city']
    try:
        # 检查城市信息
        if is_equal(origin_city , plan['origin_city']):
            gold_cons += 1
        else:
            state += f"出发城市错误;"
    except:
        state += f"出发城市字段缺失;"
        
    if multi_stage:
        total_cons += 1
        try:
            if is_equal(intermediate_city , plan['intermediate_city']):
                gold_cons += 1
            else:
                state += f"中转城市错误;"
        except:
            state += f"中转城市字段缺失;"
        
    total_cons += 1
    try:
        if is_equal(destination_city , plan['destination_city']):
            gold_cons += 1
        else:
            state += f"目的城市错误;"
    except:
        state += f"目的城市字段缺失;"
        
    # 检查火车信息
    total_cons += 1
    try:
        departure_trains = plan['departure_trains']
        train_data, stout = get_train_data(url, departure_trains['train_number'], departure_trains['origin_id'], departure_trains['destination_id'])
        if stout != 'success':
            state += f"出发火车错误;"
        else:
            if multi_stage:
                if not is_equal(train_data['origin_city'] , origin_city) or not is_equal(train_data['destination_city'] , intermediate_city):
                    stout += f"出发火车错误;"
                else:
                    total_cost += peoples * float(train_data['price'])
                    gold_cons += 1
            else:
                if not is_equal(train_data['origin_city'] , origin_city) or not is_equal(train_data['destination_city'] , destination_city):
                    stout += f"出发火车错误;"
                else:
                    total_cost += peoples * float(train_data['price'])
                    gold_cons += 1
    except:
        state += f"出发火车错误;"

    if multi_stage:
        total_cons += 1
        try:
            intermediate_trains = plan['intermediate_trains']
            train_data, stout = get_train_data(url, intermediate_trains['train_number'], intermediate_trains['origin_id'], intermediate_trains['destination_id'])
            if stout != 'success':
                state += f"中转火车错误;"
            else:
                if not is_equal(train_data['origin_city'] , intermediate_city) or not is_equal(train_data['destination_city'] , destination_city):
                    state += f"中转火车错误;"
                else:
                    total_cost += peoples * float(train_data['price'])
                    gold_cons += 1
        except:
            state += f"中转火车错误;"

    total_cons += 1
    try:
        back_trains = plan['back_trains']
        train_data, stout = get_train_data(url, back_trains['train_number'], back_trains['origin_id'], back_trains['destination_id'])
        if stout != 'success':
            state += f"返程火车信息错误;"
        else:
            if not is_equal(train_data['origin_city'] , destination_city) or not is_equal(train_data['destination_city'] , origin_city):
                state += f"返程火车id错误;"
            else:
                total_cost += peoples * float(train_data['price'])
                gold_cons += 1
    except:
        state += f"返程火车错误;"

    date = generate_date_range(gold_plan['start_date'], gold_plan['end_date'], gold_plan['travel_days'])

    total_cons += 1
    if is_equal(plan["travel_days"] , gold_plan['travel_days']):
        gold_cons += 1
    else:
        state += f"计划天数错误;"

    total_cons += 9 * int(gold_plan['travel_days'])
    try:
        # 检查每天的行程
        # 方案 A（2026-08-06）：只按 gold 期望天数评分，plan 多余天数不计（防超分）
        for i, day_plan in enumerate(plan['daily_plans'][: int(gold_plan['travel_days'])]):
            day_num = i + 1
            duration = 0

            try:
                # 检查日期
                if not day_plan.get('date') or not is_equal(day_plan['date'] , date[i]):
                    state += f"第{day_num}天日期错误;"
                else:
                    gold_cons += 1
            except:
                state +=  f"第{day_num}天日期字段缺失;"

            # 检查景点
            try:
                attr_data, stout = get_poi_data(url, day_plan['attractions']['id'], destination_city)
                if str(stout) != 'success':
                    state += str(stout)
                else:
                    total_cost += peoples * float(attr_data['cost'])
                    duration += float(attr_data['duration'])
                    gold_cons += 1
            except:
                state += f"第{day_num}天景点安排错误;"

            # 检查餐厅
            restaurants = day_plan.get('restaurants', [])
            rest_count_ok = (len(restaurants) == 3)  # 方案 A：数量≠3 时整项不计分
            if not rest_count_ok:
                state += f"第{day_num}天餐馆数量错误;"
            else:
                gold_cons += 1

            # 检查每个餐厅的有效性（方案 A：仅数量==3 时逐家计分，防多塞实体刷分）
            for j, rest in (enumerate(restaurants) if rest_count_ok else []):
                try:
                    try:
                        restaurant_id= rest['restaurant']['id']
                    except:
                        restaurant_id=rest['id']
                    rest_data, stout = get_poi_data(url, restaurant_id, destination_city)
                    if str(stout) != 'success':
                        state += str(stout)
                    else:
                        total_cost += peoples * float(rest_data['cost'])
                        duration += float(rest_data['duration'])
                        gold_cons += 1
                except:
                    state += f"第{day_num}天餐厅安排错误;"
            
            # 检查住宿（最后一天不需要）
            try:
                hotel = day_plan.get('hotel')
                if i < plan["travel_days"] - 1:
                    hotel_data, stout = get_poi_data(url, hotel['id'], destination_city)
                    if stout != 'success':
                        state += str(stout)
                    else:
                        gold_cons += 1

                        total_cost += float(hotel_data['cost'])
                else:  
                    if hotel != 'null' == hotel.strip() != '':
                        state += f"最后一天不应安排住宿;"
                    else:
                        gold_cons += 1
            except:
                state += f"第{day_num}天住宿安排错误;"

            # 检查交通
            try:
                transport = day_plan['transport']['mode']
                if i < plan["travel_days"] - 1:
                    transport_data, stout = get_transport_data(url, day_plan['attractions']['id'], day_plan['hotel']['id'])
                    last_hotel_id = day_plan['hotel']['id']
                else:
                    transport_data, stout = get_transport_data(url, day_plan['attractions']['id'], last_hotel_id)

                if stout != 'success':
                    state += stout
                else:
                    gold_cons += 1

                    if transport == 'bus':
                        total_cost += 2 * peoples * float(transport_data['bus_cost'])
                        duration += float(transport_data['bus_duration'])
                    else:
                        total_cost += 2 * float(transport_data['taxi_cost'])
                        duration += float(transport_data['taxi_duration'])
            except:
                state += f"第{day_num}天交通方式安排出错;"

            if duration > 840.0:
                state += f"第{day_num}天活动时间超过840分钟;"
            else:
                gold_cons += 1
                
    except:
        state += f"旅行规划字段缺失;"

            
    total_cons += 1
    if int(budget) != 0 and int(total_cost) != 0 and int(total_cost) > int(budget):
        state += f"总开销超过预算;"
    else:
        gold_cons += 1
    
    if state == "":
        return 1, "success"
        
    # 方案 A（2026-08-06）：防御性上限——实体项已按 gold 期望数封顶，比率不应超 1.0
    return (min(1.0, gold_cons / total_cons) if total_cons else 1.0), state


def calculate_ar(url, plan, gold_poi):
    """
    检查结果计划是否满足所有约束:
    """
    ar, info = Basic_Constrain(url, plan, gold_poi)
    return ar, info

def calculate_ecr(plan, gold_poi):
    """
    检查plan中的住宿/饭店/景点/车次是否存在于正确的poi中,返回正确的比例。
    """
    # 提取 gold_poi 中所有合法的 ID 集合
    valid_departure_train_number = gold_poi.get("departure_trains", {}).get("train_number", '')
    valid_back_train_number = gold_poi.get("back_trains", {}).get("train_number", '')
    valid_attractions = gold_poi.get("attractions", [])
    valid_restaurants = gold_poi.get("restaurants", [])
    valid_hotels = gold_poi.get("hotels", [])
    if type(valid_hotels) == str:
        valid_hotels = [valid_hotels]
    total_counts = 2 + len(valid_attractions) + len(valid_restaurants) + len(valid_hotels)
    print(f"total counts: {total_counts}")
    correct_counts = 0
    poi_set = set()
    state = ""

    # 检查火车车次
    try:
        departure_train_number = plan.get("departure_trains", {}).get("train_number", '')
        if departure_train_number == valid_departure_train_number:
            correct_counts += 1
            poi_set.add(departure_train_number)
            print(f"departure_train_number correct: {departure_train_number}")
        else:
            state += "departure_train_number 实体错误"
    except:
        state += "departure_trains字段错误"
        
    if 'intermediate_date' in gold_poi.keys():
        total_counts += 1
        valid_intermediate_train_number = gold_poi.get("intermediate_trains", {}).get("train_number", '')
        print("检测到多段行程")
        print(f"valid_intermediate_train_number: {valid_intermediate_train_number}")
        multi_stage = True
    else:
        multi_stage = False

    if multi_stage:
        try:
            intermediate_train_number = plan.get("intermediate_trains", {}).get("train_number", '')
            if intermediate_train_number == valid_intermediate_train_number:
                correct_counts += 1
                poi_set.add(intermediate_train_number)
                print(f"intermediate_train_number correct: {intermediate_train_number}")
            else:
                state += "intermediate_train_number 实体错误"
        except:
            state += "intermediate_trains 字段错误"

    try:
        back_train_number = plan.get("back_trains", {}).get("train_number", '')
        if back_train_number == valid_back_train_number:
            correct_counts += 1
            poi_set.add(back_train_number)
            print(f"back_train_number correct: {back_train_number}")
        else:
            state += "back_train_number 实体错误"
    except:
        state += "back_train_number字段错误"

    # 检查酒店（最后一天不需要）
    try:
        daily_plans = plan.get("daily_plans", [])
        days = len(daily_plans)
        for day in daily_plans[:-1]:
            try:
                hotel_id = day.get("hotel", {}).get("id", "")
                if hotel_id in valid_hotels and hotel_id not in poi_set:
                    correct_counts += 1
                    poi_set.add(hotel_id)
                    print(f"第 {day.get('date', '')} 天 hotel_id correct: {hotel_id}")
            except:
                state += f"第 {day.get('date', '')} 天hotel字段错误"
            
        # 检查景点和餐馆
        for day in daily_plans:
            # 景点
            try:
                attractions = day.get("attractions", {})
                attr_id = attractions.get("id", "")
                if attr_id in valid_attractions and attr_id not in poi_set:
                    correct_counts += 1
                    poi_set.add(attr_id)
                    print(f"第 {day.get('date', '')} 天 attr_id correct: {attr_id}")
                else:
                    state += f"第 {day.get('date', '')} 天attr_id 实体错误"
            except:
                state += f"第 {day.get('date', '')} 天attractions字段错误"

            # 餐馆
            try:
                restaurants = day.get("restaurants", [])
                for res in restaurants:
                    try:
                        rest_id = res["restaurant"]["id"]
                    except:
                        rest_id = res["id"]
                        print(f"rest_id extract using alternative way: {rest_id}")

                    if rest_id in valid_restaurants and rest_id not in poi_set:
                        correct_counts += 1
                        poi_set.add(rest_id)
                        print(f"第 {day.get('date', '')} 天 rest_id correct: {rest_id}")
                    else:
                        state += f" rest_id : {day.get('date', '')} 实体错误: {rest_id}"
            except:
                state += f"restaurants {day.get('date', '')} 字段错误"

    except:
        state += "daily_plans字段缺失"
                
    # 返回实体覆盖率
    print(f"correct counts: {correct_counts}")
    print(f"calculate: {correct_counts} / {total_counts} = {correct_counts / total_counts}")
    return correct_counts / total_counts, state


def cal_art(cost_time):
    if cost_time < 60.0:
        return 1.0
    elif cost_time < 300.0:
        return 0.6
    elif cost_time < 600.0:
        return 0.2
    else:
        return 0

def analyze_coverage(task_ids, pred_map):
    """分析预测覆盖：缺失（任务集有但预测无）、重复（同一任务多条预测）、额外（预测有但任务集无）。"""
    return {
        'expected_count': len(task_ids),
        'missing_ids': sorted(set(task_ids) - set(pred_map), key=lambda x: int(x)),
        'duplicate_ids': sorted((q for q, rows in pred_map.items() if len(rows) > 1), key=lambda x: int(x)),
        'extra_ids': sorted(set(pred_map) - set(task_ids), key=lambda x: int(x)),
    }


def git_short_hash():
    try:
        r = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True,
                           timeout=5, cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        return r.stdout.strip() or 'nogit'
    except Exception:
        return 'nogit'


def file_sha256(path):
    h = hashlib.sha256()
    try:
        with open(path, 'rb') as f:
            for chunk in iter(lambda: f.read(65536), b''):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return 'MISSING'


def dir_sha256(directory, pattern):
    files = sorted(glob.glob(os.path.join(directory, pattern)))
    if not files:
        return 'EMPTY'
    h = hashlib.sha256()
    for f in files:
        h.update(os.path.basename(f).encode())
        h.update(file_sha256(f).encode())
    return h.hexdigest()[:16]


def build_manifest(args, run_id, coverage):
    """持久化运行配置与输入快照，使结果可追溯、可复现。"""
    import platform
    scip_v = 'N/A'
    try:
        import shutil
        if shutil.which('scip'):
            scip_v = subprocess.run(['scip', '--version'], capture_output=True, text=True,
                                    timeout=5).stdout.strip().splitlines()[0]
    except Exception:
        pass
    return {
        'run_id': run_id,
        'run_time': datetime.now().isoformat(timespec='seconds'),
        'tasks_path': args.tasks_path,
        'gold_path': args.gold_path,
        'pred_path': args.pred_path,
        'mode': args.mode,
        'strict': args.strict,
        'url': args.url,
        'inputs': {
            'tasks_sha256': file_sha256(args.tasks_path),
            'predict_sha256': file_sha256(f"{args.pred_path}/predict.json"),
            'gold_dir_sha256': dir_sha256(args.gold_path, 'id_*.json'),
        },
        'git_revision': git_short_hash(),
        'python_version': platform.python_version(),
        'scip_version': scip_v,
        'coverage': coverage,
    }


def evaluate(url, pred_map, task_ids, tasks_by_id, save_plan_path, gold_path, mode, pred_path):
    """以权威任务集为主表评估（完整评估 120 题）。

    对每个任务（question_id）：
    - 恰好 1 条预测 → 正常评估
    - 0 条预测 → 记零分，status=missing_prediction（不跳过，计入分母）
    - 多条预测 → 记零分，status=duplicate_prediction（不用 best-of-N）
    - 预测里有但任务集没有的额外 ID → 仅记录在 coverage，不计入均值
    返回：score_list（恰好=任务数条）、avg_score（分母=任务数）、not_full_socre、coverage。
    """
    not_full_socre = []
    score_list = []
    coverage = analyze_coverage(task_ids, pred_map)
    if mode == 'chusai':
        avg_score = {'er': 0.0, 'ar': 0.0, 'ecr': 0.0, 'final_score': 0.0}
    else:
        avg_score = {'er': 0.0, 'ar': 0.0, 'ecr': 0.0, 'art': 0.0, 'final_score': 0.0}
    nt = len(task_ids)  # 固定分母 = 权威任务数（120）


    for qid in task_ids:  # 按权威任务 ID 顺序遍历
        print("===========================")
        print(f"评估任务 id_{qid}")
        if mode == 'first_match':
            score = {'er': 0, 'ar': 0, 'ecr': 0, 'final_score': 0, 'status': ''}
        else:
            score = {'er': 0, 'ar': 0, 'ecr': 0, 'art': 0.0, 'final_score': 0, 'status': ''}
        rows = pred_map.get(qid, [])
        sample = rows[0] if rows else None
        begin_t = time.time()
        if not rows:
            score['status'] = 'missing_prediction'
            print("缺失预测：记零分，不跳过")
        elif len(rows) > 1:
            score['status'] = f'duplicate_prediction({len(rows)} rows)'
            print(f"重复预测 {len(rows)} 条：标记无效，不执行代码（不用 best-of-N）")
        else:
            code_path = os.path.join(pred_path, sample['code_path'])
            print(code_path)
            # P3 单题隔离：候选级异常记零继续；OSError（磁盘/IO harness）上抛
            try:
                er, res, status = calculate_er(code_path)
                score['er'] = er
                if er:
                    pred_plan = res.split('```generated_plan')[1].split('```')[0].strip()
                    try:
                        plan = json.loads(pred_plan)
                    except:
                        try:
                            normalized = pred_plan.replace("'", '"')
                            plan = json.loads(normalized)
                        except json.JSONDecodeError:
                            plan = ast.literal_eval(pred_plan)
                    save_json_file(f"{save_plan_path}/id_{qid}.json", plan)
                    gold_poi = load_json_file(f"{gold_path}/id_{qid}.json")
                    ar, out = calculate_ar(url, plan, gold_poi)
                    ecr, out1 = calculate_ecr(plan, gold_poi)
                    score['ar'] = ar
                    score['status'] = f"ar_state:{out},ecr_state:{out1}"
                    score['ecr'] = ecr
                    print(ar)
                    print(ecr)
                else:
                    score['status'] = status
            except OSError:
                raise  # 磁盘/IO harness 故障：整次评估无效，不伪装成方法零分
            except Exception as e:  # noqa: BLE001
                # 候选级异常（代码崩溃/plan 解析失败/AR-ECR 形状错误）→ 记零继续
                score['er'] = 0
                score['ar'] = 0
                score['ecr'] = 0
                score['status'] = f"scoring_error: {repr(e)[:200]}"
            if harness_failures() > 0:
                raise SystemExit(f"[FATAL] 评估期间检测到 API harness 连接故障（累计 {harness_failures()} 次），运行无效；请检查 {url}")

        if mode == 'first_match':
            score['final_score'] = score['er'] * (score['ar'] * 0.7 + score['ecr'] * 0.3)
            if score['final_score'] != 1.0:
                not_full_socre.append(qid)
        else:
            if not rows or len(rows) > 1 or '执行超时' in score['status']:
                score['art'] = 0  # 缺失/重复/超时：无有效执行时间
            else:
                score['art'] = cal_art(round(time.time() - begin_t, 1))
            score['final_score'] = score['er'] * score['art'] * (score['ar'] * 0.7 + score['ecr'] * 0.3)

        # 统一累加到 avg（缺失/重复的 0 也计入，分母固定 = 任务数）
        for key in score:
            if key != 'status':
                avg_score[key] += score[key]

        score['er'] = truncate_to_percentage(score['er'])
        score['ar'] = truncate_to_percentage(score['ar'])
        score['ecr'] = truncate_to_percentage(score['ecr'])
        if mode != 'first_match':
            score['art'] = truncate_to_percentage(score['art']) if score['art'] != 0 else "0.00"
        score['final_score'] = truncate_to_percentage(score['final_score'])

        # 样本记录：以权威任务元数据为准（缺失任务也能有完整记录）
        task = tasks_by_id.get(qid, {})
        task_result = {'question_id': qid, 'question': task.get('question') or (sample or {}).get('question', ''),
                      'code_path': (sample or {}).get('code_path') or task.get('code_path'), 'score': score}
        score_list.append(task_result)
        print(f"得分：{score}")

    for key in avg_score:
        avg_score[key] /= nt
    print(f"Avg_Score:{avg_score}")
    print(f"覆盖报告：缺失 {len(coverage['missing_ids'])}，重复 {len(coverage['duplicate_ids'])}，额外 {len(coverage['extra_ids'])}")
    return score_list, avg_score, not_full_socre, coverage

def start_eval():
    begin_t = time.time()
    args = parse_parameters()
    url = args.url
    pred_data = load_json_file(f"{args.pred_path}/predict.json")
    tasks = load_json_file(args.tasks_path)  # 权威任务集（120 题）
    save_plan_path = f"{args.pred_path}/plan"
    if not os.path.exists(save_plan_path):
        os.makedirs(save_plan_path)

    # ---- 公开样本主表强校验：固定 60 行、唯一 ID、question 字段完整 ----
    if not isinstance(tasks, list) or len(tasks) != PUBLIC_TASK_COUNT:
        raise SystemExit(f"[FATAL] 公开样本任务表应为 {PUBLIC_TASK_COUNT} 行，实际 {len(tasks) if isinstance(tasks, list) else '非列表'} 行: {args.tasks_path}")
    # 每行必须是对象且 question_id 非空（避免 str(None) 静默通过）
    bad_id_rows = [i for i, t in enumerate(tasks)
                   if not isinstance(t, dict) or 'question_id' not in t or t.get('question_id') in (None, '')]
    if bad_id_rows:
        raise SystemExit(f"[FATAL] 任务主表 {len(bad_id_rows)} 行缺 question_id 或非对象: 行号 {bad_id_rows[:10]}")
    task_ids = [str(t['question_id']) for t in tasks]
    if len(set(task_ids)) != PUBLIC_TASK_COUNT:
        raise SystemExit(f"[FATAL] 任务主表 question_id 不唯一：{len(task_ids)} 行但仅 {len(set(task_ids))} 个唯一 ID")
    missing_question = [qid for t, qid in zip(tasks, task_ids) if 'question' not in t or not t.get('question')]
    if missing_question:
        raise SystemExit(f"[FATAL] 任务主表 {len(missing_question)} 个任务缺 question 字段: {missing_question[:10]}")
    tasks_by_id = {qid: t for t, qid in zip(tasks, task_ids)}

    # ---- 预测映射：question_id -> [rows]（同一任务可能出现多条）----
    pred_map = {}
    for s in pred_data:
        pred_map.setdefault(str(s['question_id']), []).append(s)

    # ---- 覆盖分析（与 evaluate() 共用同一函数）----
    coverage = analyze_coverage(task_ids, pred_map)

    # ---- 严格模式：predict 不完整 → FATAL + 退出前保存 preflight 报告 ----
    if args.strict and (coverage['missing_ids'] or coverage['duplicate_ids']):
        preflight_dir = f"{args.save_path}/preflight"
        os.makedirs(preflight_dir, exist_ok=True)
        preflight = {
            'checked_at': datetime.now().isoformat(timespec='seconds'),
            'tasks_path': args.tasks_path,
            'pred_path': args.pred_path,
            'gold_path': args.gold_path,
            'mode': args.mode,
            'strict': True,
            **coverage,
        }
        save_json_file(f'{preflight_dir}/preflight_report.json', preflight)
        raise SystemExit(
            f"[FATAL] predict 不完整（严格模式）：缺失 {len(coverage['missing_ids'])} 题 {coverage['missing_ids']}，"
            f"重复 {len(coverage['duplicate_ids'])} 题 {coverage['duplicate_ids']}。预检报告已保存: {preflight_dir}/preflight_report.json。"
            "如确认记零继续评估，去掉 --strict")

    # ---- gold 完整性 + schema 校验 + API 健康检查（P3 fail-fast）----
    validate_gold(args.gold_path, task_ids, {qid: task.get('question', '') for qid, task in tasks_by_id.items()})
    probe_api(args.url, args.gold_path, task_ids)

    # ---- 运行目录：output/evaluation/<run_id>/<mode>/（run_id = 时间戳-git短hash）----
    run_id = f"{datetime.now().strftime('%Y%m%d-%H%M%S')}-{git_short_hash()}"
    folder_path = f"{args.save_path}/{run_id}/{args.mode}"
    if os.path.exists(folder_path) and not args.overwrite:
        raise SystemExit(f"[FATAL] 运行目录已存在：{folder_path}。如确认覆盖，加 --overwrite")
    os.makedirs(folder_path, exist_ok=True)

    score_list, avg_score, error_list, coverage = evaluate(
        url, pred_map, task_ids, tasks_by_id, save_plan_path, args.gold_path, args.mode, args.pred_path)

    save_json_file(f'{folder_path}/result_samples_score.json', score_list)
    save_json_file(f'{folder_path}/result.json', avg_score)
    save_json_file(f'{folder_path}/coverage_report.json', coverage)
    save_json_file(f'{folder_path}/manifest.json', build_manifest(args, run_id, coverage))
    end_t = time.time()
    print(f"总耗时：{end_t-begin_t}")
    print(f"样本数：{len(score_list)}（应等于权威任务数 {len(task_ids)}）")
    print(f"未满分id列表：{error_list}")
    print(f"结果目录：{folder_path}")



if __name__ == "__main__":
    start_eval()