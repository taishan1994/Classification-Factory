# from transformers import pipeline
#
# classifier = pipeline("text-classification", model="./my_awesome_model/checkpoint-294")
#
# from train import load_test_data
# data = load_test_data()
# for d in data:
#     text = d["text"]
#     label = d["label"]
#     print(text, label)
#     # 添加truncation和max_length参数，确保输入长度不超过512
#     print(classifier(text, truncation=True, max_length=512))
#     print("="*100)

import os
from statistics import quantiles
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
import json
import random
import pandas as pd
from transformers import pipeline
from train_multi_label import (
    load_multilabel_data,
)

# 设置随机种子以确保结果可复现
random.seed(42)

# 加载模型
classifier1 = pipeline(
    "text-classification",
    # model="./my_awesome_model_v2/checkpoint-752",
    # model="./my_awesome_model/checkpoint-294",
    model="./my_awesome_model_v3/checkpoint-392",
    # model="./my_awesome_model_jishu/checkpoint-392",
    device=0  # 使用 GPU (CUDA)
)

classifier2 = pipeline(
    "text-classification",
    # model="./my_awesome_model_v2/checkpoint-752",
    # model="./my_awesome_model/checkpoint-294",
    # model="./my_awesome_model_v3/checkpoint-392",
    model="./my_awesome_model_jishu/checkpoint-392",
    device=0  # 使用 GPU (CUDA)
)

def load_multi_label_data_v2():
    """
    加载多标签训练或测试数据
    假设 Excel 中包含如下列：
        title, summary, is_algorithm, is_chip, is_ai_product, is_other
    或者统一在一个列中如 labels_json="[\"algorithm\", \"chip\"]"
    这里我们假设使用分开的 0/1 列
    """
    with open(f"lm_multi_data/train_1015.json", "r") as f:
        data = json.load(f)
    return data


def load_multi_label_data_v3():
    """
    加载多标签训练或测试数据
    假设 Excel 中包含如下列：
        title, summary, is_algorithm, is_chip, is_ai_product, is_other
    或者统一在一个列中如 labels_json="[\"algorithm\", \"chip\"]"
    这里我们假设使用分开的 0/1 列
    """
    with open(f"kfold_results/detailed_results_lm.json", "r") as f:
        data = json.load(f)
    tmp_data = []
    for d in data:
        text = d["text"]
        labels = d["true_labels"]
        is_correct = d["is_correct"]
        if is_correct:
            tmp_data.append({
                "text": text,
                "labels": labels
            })
    return tmp_data

def split_data_by_categories():
    """
    从训练数据中按照前4个类别（算法、芯片、AI产品、其它）每个类抽取50条数据作为测试集，其余作为训练集
    """
    # 加载原始训练数据
    with open(f"lm_multi_data/train_补充两类标签.json", "r") as f:
        all_data = json.load(f)
    
    print(f"加载了 {len(all_data)} 条训练数据")
    
    # 前4个类别的名称
    category_names = ["算法", "芯片", "AI产品", "其它"]
    
    # 为每个类别收集数据
    category_data = {i: [] for i in range(4)}
    
    for item in all_data:
        # 检查前4个标签中的每个标签
        for i in range(4):
            if item["labels"][i] == 1.0 and item["labels"][4] == 1.0:
                category_data[i].append(item)
                # 如果一个样本属于多个类别，我们仍然只保留一次
                break  # 只将样本分配到第一个匹配的类别

    count_qt = 0
    for item in all_data:
        if float(item["labels"][4]) == 1.0 and float(item["labels"][3]) == 1.0: 
            count_qt += 1
    print(count_qt)
    
    # 打印每个类别的样本数量
    for i in range(4):
        print(f"类别 {category_names[i]} 有 {len(category_data[i])} 条样本")
    
    # 从每个类别中抽取50条数据作为测试集
    test_data = []
    train_data = []
    
    # 用于跟踪已经选择的样本索引，避免重复
    selected_indices = set()
    
    for i in range(4):
        # 打乱数据
        random.shuffle(category_data[i])
        
        # 抽取最多50条数据

        num_samples = min(30, len(category_data[i]))
        test_samples = category_data[i][:num_samples]
        
        # 添加到测试集
        test_data.extend(test_samples)
        
        # 其余数据添加到训练集
        train_samples = category_data[i][num_samples:]
        train_data.extend(train_samples)
    
    # 对于那些不属于任何前4个类别的样本，也添加到训练集
    # 首先找出所有已分配的样本
    assigned_texts = set(item["text"] for item in test_data + train_data)
    
    # 添加未分配的样本到训练集
    for item in all_data:
        if item["text"] not in assigned_texts:
            train_data.append(item)
    
    # 再次打乱训练集和测试集，确保随机性
    random.shuffle(train_data)
    random.shuffle(test_data)
    
    print(f"最终训练集大小: {len(train_data)}")
    print(f"最终测试集大小: {len(test_data)}")
    
    # 保存分割后的数据
    # with open(f"lm_multi_data/train_split.json", "w") as f:
    #     json.dump(train_data, f, ensure_ascii=False, indent=2)
    
    # with open(f"lm_multi_data/test_split.json", "w") as f:
    #     json.dump(test_data, f, ensure_ascii=False, indent=2)
    
    print("数据已成功分割并保存!")
    
    return train_data, test_data

def predict(split):
    # 加载数据
    # 获取罗茂的数据
    data = load_multi_label_data_v2()
    # data = load_multi_label_data_v3()
    print("总共有数据：", len(data))
    texts = [d["text"] for d in data]
    labels = [d["labels"] for d in data]

    # 批量预测（关键！）
    predictions1 = classifier1(texts, truncation=True, max_length=512, batch_size=16)
    predictions2 = classifier2(texts, truncation=True, max_length=512, batch_size=16)

    # 输出结果
    count = 0
    total = len(texts)

    res = []

    for i, (text, label, pred1, pred2) in enumerate(zip(texts, labels, predictions1, predictions2)):
        pred1 = pred1["label"]
        if pred1 == "POSITIVE":
            pred1 = 1.0
        else:
            pred1 = 0.0
        pred2 = pred2["label"]
        if pred2 == "POSITIVE":
            pred2 = 1.0
        else:
            pred2 = 0.0
        
        # 如果不是我们所需要的，那么，将前四类都设置成0
        # if pred1 == 0.0:
        #    label = [0.0, 0.0, 0.0, 0.0]

        res.append({
            "text": text,
            "labels": label[:4] + [pred1, pred2]
        })

    print(count, total, (total-count) / total)
    with open(f"lm_multi_data/{split}_补充两类标签.json", "w") as f:
        json.dump(res, f, ensure_ascii=False, indent=4)


def export_categories_to_excel():
    """
    将每个类别的数据导出到单独的Excel文件中
    """
    # 加载分割后的训练数据和测试数据
    with open(f"lm_multi_data/train_split.json", "r") as f:
        train_data = json.load(f)
    
    with open(f"lm_multi_data/test_split.json", "r") as f:
        test_data = json.load(f)
    
    # 合并训练集和测试集
    all_data = train_data + test_data
    
    # 前4个类别的名称
    category_names = ["算法", "芯片", "AI产品", "其它"]
    
    # 为每个类别创建数据框
    category_dfs = {name: [] for name in category_names}
    
    # 按照类别将数据分组
    for item in all_data:
        text = item["text"]
        labels = item["labels"]
        
        # 创建数据记录
        record = {"文本": text}
        for i, name in enumerate(category_names):
            record[f"标签_{name}"] = labels[i]
        
        # 将记录添加到对应类别的数据列表中
        # 只考虑前4个标签
        for i, name in enumerate(category_names):
            if labels[i] == 1.0:
                category_dfs[name].append(record)
                # 如果一个样本属于多个类别，我们仍然只保留一次
                break  # 只将样本分配到第一个匹配的类别
    
    # 创建输出目录（如果不存在）
    output_dir = "lm_multi_data/category_excels"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # 将每个类别的数据导出到Excel文件
    for name, data_list in category_dfs.items():
        if data_list:
            df = pd.DataFrame(data_list)
            excel_path = os.path.join(output_dir, f"{name}.xlsx")
            df.to_excel(excel_path, index=False)
            print(f"已将 {name} 类别的 {len(data_list)} 条数据导出到 {excel_path}")
        else:
            print(f"{name} 类别没有数据")
    
    # 也可以将所有类别的数据导出到一个Excel文件的不同sheet中
    all_categories_excel = os.path.join(output_dir, "所有类别数据.xlsx")
    with pd.ExcelWriter(all_categories_excel) as writer:
        for name, data_list in category_dfs.items():
            if data_list:
                df = pd.DataFrame(data_list)
                df.to_excel(writer, sheet_name=name, index=False)
    
    print(f"已将所有类别的数据导出到 {all_categories_excel}")
    

if __name__ == '__main__':
    # 执行数据分割
    split_data_by_categories()
    
    # 将每个类别的数据导出到Excel文件
    # export_categories_to_excel()
    
    # 如果需要执行预测
    # split = "train"
    # predict(split)
    # split = "test"
    # predict(split)