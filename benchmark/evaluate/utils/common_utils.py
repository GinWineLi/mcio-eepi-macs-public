import json
def load_json_file(path):
    with open(path, 'r', encoding='utf-8') as f:
        data = f.read()
        data = json.loads(data)
    return data

def save_json_file(path,data):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=4, ensure_ascii=False)
    


def truncate_to_percentage(value, decimal_places=2):
    """
    将浮点数转换为百分比数
    """
    value = float(value)
    truncated = round(float(value) * 100, decimal_places)
    return f"{truncated:.{decimal_places}f}"