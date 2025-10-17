
import json
import csv
import pandas as pd

def read_json(
        src_file: str
) -> list:
    with open(
        src_file,
        mode='r',
        encoding='utf-8'
    ) as f:
        return json.load(f)

def read_json_line(
        src_file: str
) -> list:
    with open(
        src_file,
        mode='r',
        encoding='utf-8'
    ) as f:
        lines = f.readlines()
        res = []
        for line in lines:
            try:
                res.append(json.loads(line))
            except:
                print(line)
        return res

def save_json(
        data: list,
        save_path: str
) -> None:
    with open(save_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=4)

def read_csv(
        src_file: str
) -> list:
    data = []
    with open(src_file, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        for row in reader:
            data.append(row)
        return data

def read_xlsx(path: str) -> list:
    """
    读取excel文件，中文，返回list
    
    Args:
        path (str): Excel文件路径
        
    Returns:
        list: 包含所有行数据的列表，每行是一个列表
    """
    try:
        # 读取Excel文件
        df = pd.read_excel(path)
        
        # 将DataFrame转换为列表格式
        # 包含表头
        result = []
        
        # 添加表头
        result.append(df.columns.tolist())
        
        # 添加数据行
        for _, row in df.iterrows():
            # 处理NaN值，转换为空字符串
            row_data = [str(val) if pd.notna(val) else '' for val in row.tolist()]
            result.append(row_data)
            
        return result
        
    except Exception as e:
        print(f"读取Excel文件时出错: {e}")
        return []


def save_xlsx(data: list, path: str) -> None:
    """
    保存数据到excel文件
    
    Args:
        data (list): 数据列表
        path (str): Excel文件路径
    """
    df = pd.DataFrame(data)
    df.to_excel(path, index=False)

def jsonl2csv(jsonl):

    dic_keys = list(jsonl[0].keys())
    dic_keys.sort()
    res = [dic_keys]
    for line in jsonl:
        one_line = []
        for key in dic_keys:
            one_line.append(str(line[key]))
        res.append(one_line)
    return res