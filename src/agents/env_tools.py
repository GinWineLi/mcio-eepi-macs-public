"""环境工具：POI 数据检索（CPA/EEPI 共享的底层环境 API 封装）。

论文对应：EEPI 的 S_o（可观测环境属性）与 CPA 的"调用环境工具做细粒度约束分析"。
按 Q10 决策：初始一次性检索（城市/实体数据），不做动态数据库、不做 LLM 实体抽取补查。
"""
from __future__ import annotations

import datetime
import re
from typing import Any, Dict, List, Optional

import requests


def fetch_poi_data(base_url: str, city_name: str, timeout: int = 10) -> Dict[str, Any]:
    """GET /poi-data/{city_name}：获取城市内全量 POI（attractions/accommodations/restaurants）。"""
    try:
        r = requests.get(f"{base_url}/poi-data/{city_name}", timeout=timeout)
        r.raise_for_status()
        return r.json()
    except Exception as e:  # noqa: BLE001
        return {"error": str(e), "attractions": [], "accommodations": [], "restaurants": []}


def fetch_train(base_url: str, train_number: str, origin_id: str, destination_id: str,
                timeout: int = 10) -> Optional[Dict[str, Any]]:
    """GET /train：车次详情。"""
    try:
        r = requests.get(
            f"{base_url}/train",
            params={"train_number": train_number, "origin_id": origin_id, "destination_id": destination_id},
            timeout=timeout,
        )
        r.raise_for_status()
        return r.json()
    except Exception:
        return None


def fetch_cross_city(base_url: str, origin_city: str, destination_city: str,
                     timeout: int = 10) -> List[Dict[str, Any]]:
    """GET /cross-city-transport/：跨城火车列表。"""
    try:
        r = requests.get(
            f"{base_url}/cross-city-transport/",
            params={"origin_city": origin_city, "destination_city": destination_city},
            timeout=timeout,
        )
        r.raise_for_status()
        return r.json()
    except Exception:
        return []


def fetch_intra_city(base_url: str, city_name: str, timeout: int = 10) -> Dict[str, Any]:
    """GET /intra-city-transport/{city_name}：市内交通路径。"""
    try:
        r = requests.get(f"{base_url}/intra-city-transport/{city_name}", timeout=timeout)
        r.raise_for_status()
        return r.json()
    except Exception:
        return {}


# ---------------------------------------------------------------------------
# 城市识别（规则式，不做 LLM 抽取）
# ---------------------------------------------------------------------------
_CITY_HINTS = [
    "北京", "上海", "深圳", "广州", "成都", "杭州", "南京", "武汉", "西安", "重庆",
    "苏州", "厦门", "青岛", "三亚", "洛阳", "贵阳", "天津", "长沙", "昆明", "大连",
    "哈尔滨", "沈阳", "郑州", "济南", "福州", "合肥", "南昌", "南宁", "兰州", "太原",
    "乌鲁木齐", "呼和浩特", "银川", "西宁", "拉萨", "海口", "珠海", "无锡", "宁波",
    "温州", "泉州", "佛山", "东莞", "中山", "惠州", "烟台", "威海", "桂林", "丽江",
]


def find_cities(question: str) -> List[str]:
    """从任务文本提取城市名（规则式，支持"从X出发去Y"句式）。"""
    found: List[str] = []
    for city in _CITY_HINTS:
        if city in question:
            found.append(city)
    return found


def extract_origin_destination(question: str) -> tuple[Optional[str], Optional[str]]:
    """解析出发城市与目的地城市（基于关键词位置 + 城市词典）。

    支持句式："从X出发去Y"/"从X坐高铁去Y"/"从X前往Y"/"从X到Y"等。
    """
    city_positions = sorted(
        (m.start(), m.end(), city)
        for city in _CITY_HINTS
        for m in re.finditer(city, question)
    )
    if not city_positions:
        return None, None

    origin: Optional[str] = None
    dest: Optional[str] = None
    # 出发城市："从/由/自" 后第一个城市
    for kw in ("从", "由", "自"):
        idx = question.find(kw)
        if idx < 0:
            continue
        nxt = next((c for s, e, c in city_positions if s >= idx + 1), None)
        if nxt:
            origin = nxt
            break
    if origin is None and city_positions:
        origin = city_positions[0][2]  # fallback：首个出现的城市
    # 目的地："前往/到/去/抵达" 后第一个城市
    for kw in ("前往", "到", "去", "抵达"):
        idx = question.find(kw)
        if idx < 0:
            continue
        nxt = next((c for s, e, c in city_positions if s >= idx + 1), None)
        if nxt:
            dest = nxt
            break
    if dest is None and len(city_positions) >= 2:
        dest = city_positions[1][2]  # fallback：第二个出现的城市
    # 规范化：城市名必须带“市”后缀（API /poi-data/{city_name} 要求 xx市，如 成都市）
    origin = _normalize_city(origin)
    dest = _normalize_city(dest)
    return origin, dest


def _normalize_city(city: Optional[str]) -> Optional[str]:
    """城市名补“市”后缀（北京→北京市；已是 xx市 则不变）。"""
    if not city:
        return city
    return city if city.endswith("市") else city + "市"


def build_env_state(base_url: str, question: str, timeout: int = 10) -> Dict[str, Any]:
    """构建 EEPI 环境状态：只提取题目约束/信息/要求 + 题目提到的实体。

    原则（用户明确）：不能一次获取全部 poi-data，只提取题目约束、信息、要求。
    - S_r（需求信号）：parse_requirements 解析题目结构化约束
    - S_o（可观测属性）：题目明确提到的实体详情（从 POI 本地按名匹配，只保留少量）
    - 不保留全量 POI 列表
    """
    origin, dest = extract_origin_destination(question)
    req = parse_requirements(question)

    # 题目提到的实体名（想去/景点安排/打卡/推荐）
    mentioned_names = req.get("want_attractions", []) + req.get("recommended_restaurants", [])
    mentioned_entities: Dict[str, Any] = {}
    for city in (origin, dest):
        if city:
            poi = fetch_poi_data(base_url, city, timeout=timeout)  # 用于本地匹配，不入提示词
            mentioned_entities[city] = _match_entities(poi, mentioned_names)

    state: Dict[str, Any] = {
        "origin_city": origin,
        "destination_city": dest,
        "requirements": req,
        "mentioned_entities": mentioned_entities,
    }
    if origin and dest:
        state["cross_city_trains"] = fetch_cross_city(base_url, origin, dest, timeout=timeout)[:10]
    return state


def parse_requirements(question: str) -> Dict[str, Any]:
    """规则式解析题目约束/信息/要求（不做 LLM 抽取）。"""
    req: Dict[str, Any] = {
        "budget": None,
        "travel_days": None,
        "peoples": None,
        "min_rating": None,
        "max_price_per_night": None,
        "want_attractions": [],
        "recommended_restaurants": [],
        "hotel_requirements": [],
        "transport_pref": [],
        "keywords": [],
    }

    # 预算（7000元 / 12000 元 / 预算40000元）
    m = re.search(r"(\d+)\s*元", question)
    if m:
        req["budget"] = int(m.group(1))

    # 天数（三天两晚 / 3天2晚 / 五日四晚 / N天N晚）
    m = re.search(r"([一二三四五六七八九十两\d]+)\s*(?:天|日)\s*([一二三四五六七八九十两\d]+)\s*(?:晚|夜)", question)
    if m:
        cn = {"一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10, "两": 2}
        req["travel_days"] = cn.get(m.group(1), m.group(1) if m.group(1).isdigit() else None)
    else:
        m = re.search(r"(\d+)\s*天", question)
        if m:
            req["travel_days"] = int(m.group(1))
    # F3（2026-08-07）：日期区间推算（"4月4日至4月6日"、"2025年4月4日至4月6日"）→ 天数 = 日期差+1
    if req["travel_days"] is None:
        d1 = re.search(r"(?:(20\d{2})年)?(\d{1,2})月(\d{1,2})日", question)
        if d1:
            # 起点日期 + 结束日期（允许省略月：如 4月4日至6日 或 4月4日至5月2日）
            seg_rest = question[d1.end():]
            d2 = re.search(r"(?:至|到|~|－|—)(?:(20\d{2})年)?(\d{1,2})月(\d{1,2})日", question)
            if not d2:
                d2 = re.search(r"(?:至|到|~|－|—)(\d{1,2})日", seg_rest)
                if d2:
                    try:
                        y = int(d1.group(1) or 2025); m1 = int(d1.group(2)); dd1 = int(d1.group(3))
                        m2 = m1; dd2 = int(d2.group(1))
                        if dd2 < dd1:  # 跨月：4月28日至2日 → 5月2日
                            m2 = m1 + 1
                        req["travel_days"] = (datetime.date(y, m2, dd2) - datetime.date(y, m1, dd1)).days + 1
                    except ValueError:
                        pass
            else:
                try:
                    y = int(d1.group(1) or 2025); m1 = int(d1.group(2)); dd1 = int(d1.group(3))
                    y2 = int(d2.group(1) or y); m2 = int(d2.group(2)); dd2 = int(d2.group(3))
                    req["travel_days"] = (datetime.date(y2, m2, dd2) - datetime.date(y, m1, dd1)).days + 1
                except ValueError:
                    pass

    # 人数（一家三口 / 夫妻两人 / 我 / 朋友 / 一个人）
    for pat, val in [("一家四口", 4), ("一家三口", 3), ("夫妻两人", 2), ("夫妻二人", 2),
                     ("我和父母", 3), ("我和朋友", 2), ("两个人", 2), ("一个人", 1),
                     ("独自一人", 1), ("一位独自", 1), ("独自旅行", 1), ("一位", 1), ("独自", 1),
                     ("单身", 1), ("一人", 1), ("两人同行", 2), ("两人", 2), ("三人", 3), ("四人", 4),
                     ("我们一行", 3)]:
        if pat in question:
            req["peoples"] = val
            break
    # F3：数字式人数（"5人"、"一行5人"、"带父母共3人"）
    if req["peoples"] is None:
        m = re.search(r"([1-9]\d?)\s*人", question)
        if m:
            req["peoples"] = int(m.group(1))
    # F3：N个/位 朋友/同事/好友/大学生/同学/情侣/夫妇（"两个朋友""一对夫妇""五个好友""四位同事""情侣二人"）
    if req["peoples"] is None:
        cn2 = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
        m = re.search(r"([一二两三四五六七八九十\d]+)\s*(?:个|位|对)?\s*(?:朋友|同事|好友|大学生|同学|情侣|夫妇|夫妻|兄弟|姐妹)", question)
        if m:
            s = m.group(1)
            req["peoples"] = cn2.get(s, int(s) if s.isdigit() else None)
        else:
            m = re.search(r"(情侣|夫妇|夫妻)\s*二?\s*人", question)
            if m:
                req["peoples"] = 2
    if req["peoples"] is None and "我" in question:
        req["peoples"] = 1

    # 评分要求（4.5以上 / 不低于4.5 / 评分4.8以上）
    m = re.search(r"(\d\.\d)\s*分?以上|不低于\s*(\d\.\d)|评分\s*(\d\.\d)", question)
    if m:
        req["min_rating"] = float(next((g for g in m.groups() if g), 0))

    # 价格上限（低于800元 / 不超1200元 / 价格低于N元）
    m = re.search(r"(?:低于|不超过|不超|以内|低于|小于)\s*(\d+)\s*元", question)
    if m:
        req["max_price_per_night"] = int(m.group(1))

    # 想去景点 / 景点安排 / 打卡（顿号/逗号分隔列表）
    _attr_kws = ("想去", "景点安排", "行程安排", "打卡", "游览", "游玩", "参观", "景点包括", "包括")
    _junk_attr = ("推荐", "吃饭", "排队", "交通", "想要", "希望", "预算", "花", "选择",
                  "游玩", "饭店", "住宿", "酒店", "餐厅", "美食", "评分", "体验", "时间", "尽量")
    for kw in _attr_kws:
        idx = 0
        while True:
            idx = question.find(kw, idx)
            if idx < 0:
                break
            seg = re.split(r"[。；;！!？?]", question[idx + len(kw): idx + len(kw) + 80])[0]
            names = re.split(r"[、，,及和与等]", seg)
            cleaned = [n.strip() for n in names
                       if 2 <= len(n.strip()) <= 12 and not any(j in n for j in _junk_attr)]
            req["want_attractions"].extend(cleaned)
            idx += len(kw)
    # 去重（保序）
    _seen = set()
    req["want_attractions"] = [n for n in req["want_attractions"] if not (n in _seen or _seen.add(n))][:8]

    # 推荐餐厅/菜（推荐X、Y 或 推荐菜A、B）
    # 2026-08-09：不 break，多关键词收集
    _junk_rest = ("排队", "交通", "想要", "希望", "预算", "选择", "人均", "景点", "酒店", "住宿")
    for kw in ("推荐餐厅", "推荐菜", "推荐"):
        idx = 0
        while True:
            idx = question.find(kw, idx)
            if idx < 0:
                break
            seg = re.split(r"[。；;！!？?]", question[idx + len(kw): idx + len(kw) + 80])[0]
            names = re.split(r"[、，,及和与等]", seg)
            cleaned = [n.strip() for n in names if 2 <= len(n.strip()) <= 12 and not any(j in n for j in _junk_rest)]
            req["recommended_restaurants"].extend(cleaned)
            idx += len(kw)
    _seen2 = set()
    req["recommended_restaurants"] = [n for n in req["recommended_restaurants"] if not (n in _seen2 or _seen2.add(n))][:8]

    # 酒店要求（含早餐/连锁/位置/高品质）
    for pat in ("含早餐", "连锁", "位置好", "位置便利", "高品质", "精品", "民宿", "别墅", "星级"):
        if pat in question:
            req["hotel_requirements"].append(pat)

    # 交通偏好（地铁/公交/打车/高铁/动车）
    for pat in ("地铁", "公交", "打车", "出租车", "高铁", "动车", "火车"):
        if pat in question:
            req["transport_pref"].append(pat)

    # 关键意图词
    for pat in ("性价比", "深度体验", "花光预算", "花完预算", "降低开销", "减少通勤", "减少排队", "慢生活"):
        if pat in question:
            req["keywords"].append(pat)

    return req


def _match_score(name: str, ename: str) -> int:
    """按名匹配质量分（2026-08-09）：0=不匹配，越大越精确。
    - 完整子串（name in ename 或 ename in name）: 高分
    - 分词匹配（4 字词段 > 3 字 > 2 字）: 递减
    """
    if not name or not ename:
        return 0
    if name in ename or ename in name:
        return 100
    for ln in (4, 3, 2):
        for i in range(len(name) - ln + 1):
            seg = name[i:i + ln]
            if seg in ename:
                return {4: 60, 3: 40, 2: 20}[ln]
    return 0


def _name_match(name: str, ename: str) -> bool:
    """按名匹配（2026-08-09 子串容错）：

    "大熊猫繁育基地" vs "成都大熊猫繁育研究基地" 这类插入词的场景：
    1) 完全子串：name in ename 或 ename in name
    2) 分词容错：把 name 按常见词拆分（大熊猫/繁育/基地），任一段在 ename 中
       （避免 "大熊猫繁育基地" 因 "研究" 插入而匹配失败）
    """
    if not name or not ename:
        return False
    if name in ename or ename in name:
        return True
    # 分词：先试完整多字词（4 字优先），再 3 字、2 字——匹配更长的词段优先
    # 避免 "大熊猫繁育基地" 因 "大熊猫" 先匹配到 "天府熊猫塔"
    for ln in (4, 3, 2):
        for i in range(len(name) - ln + 1):
            seg = name[i:i + ln]
            if seg in ename:
                return True
    return False


def _match_entities(poi: Dict[str, Any], names: List[str]) -> Dict[str, Any]:
    """在 POI 数据里按名匹配题目提到的实体（本地匹配，不额外调 API/LLM）。"""
    result: Dict[str, Any] = {"attractions": [], "accommodations": [], "restaurants": [], "unmatched": []}
    for name in names:
        found = False
        best = None  # (质量分, 实体)——质量高者优先（精确子串 > 分词）
        for cat in ("attractions", "accommodations", "restaurants"):
            for ent in poi.get(cat, []):
                ename = ent.get("name", "")
                score = _match_score(name, ename)
                if score > 0:
                    if best is None or score > best[0]:
                        best = (score, cat, ent)
                    found = True
        if best is not None:
            _cat, _ent = best[1], best[2]
            if not any(e.get("id") == _ent.get("id") for e in result[_cat]):
                result[_cat].append(_ent)
        else:
            result["unmatched"].append(name)
    return result
