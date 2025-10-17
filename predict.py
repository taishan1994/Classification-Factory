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
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
import json
from transformers import pipeline
from train import (
    load_test_data, 
    load_train_data, 
    load_train_data_v2,
    load_test_data_jishu,
)

# 加载模型
classifier = pipeline(
    "text-classification",
    # model="./my_awesome_model_v2/checkpoint-752",
    # model="./my_awesome_model/checkpoint-294",
    # model="./my_awesome_model_v3/checkpoint-392",
    model="./my_awesome_model_jishu/checkpoint-392",
    device=0  # 使用 GPU (CUDA)
)

def predict_test():
    # 加载数据
    data = load_test_data_jishu()
    texts = [d["text"] for d in data]
    labels = [d["label"] for d in data]

    # 批量预测（关键！）
    predictions = classifier(texts, truncation=True, max_length=512, batch_size=16)

    # 输出结果
    count = 0
    total = len(texts)

    for i, (text, label, pred) in enumerate(zip(texts, labels, predictions)):
        ori_pred = pred
        pred = pred["label"]
        if pred == "POSITIVE":
            pred = 1
        else:
            pred = 0
        if pred != int(label):
            print(f"文本: {text}")
            print(f"真实标签: {label}")
            print(f"预测: {pred}")
            print(f"原始预测: {ori_pred}")
            print("="*100)
            count += 1

    print(count, total, (total-count) / total)


def predict_train():
    # 加载数据
    data = load_train_data()
    texts = [d["text"] for d in data]
    labels = [d["label"] for d in data]

    # 批量预测（关键！）
    predictions = classifier(texts, truncation=True, max_length=512, batch_size=16)

    # 输出结果
    count = 0
    total = len(texts)
    # 将训练数据中，模型预测错误的数据分离开来重新标注
    trues = []
    falses = []
    for i, (text, label, pred) in enumerate(zip(texts, labels, predictions)):
        ori_pred = pred
        pred = pred["label"]
        if pred == "POSITIVE":
            pred = 0
        else:
            pred = 1
        if pred != int(label):
            print(f"文本: {text}")
            print(f"真实标签: {label}")
            print(f"预测: {pred}")
            print(f"原始预测: {ori_pred}")
            print("=" * 100)
            count += 1
            falses.append({"text": text, "label": label})
        else:
            trues.append({"text": text, "label": label})

    print(count, total, (total - count) / total)
    # with open("data/train_true.json", "w") as fp:
    #     fp.write(json.dumps(trues, ensure_ascii=False, indent=2))
    # with open("data/train_false.json", "w") as fp:
    #     fp.write(json.dumps(falses, ensure_ascii=False, indent=2))



if __name__ == '__main__':
    # predict_train()
    predict_test()