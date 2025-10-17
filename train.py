import json
import os
# 设置NCCL环境变量以解决RTX 4000系列GPU的通信问题
os.environ["NCCL_P2P_DISABLE"] = "1"
os.environ["NCCL_IB_DISABLE"] = "1"


from transformers import AutoTokenizer
from pathlib import Path
import pandas as pd
import numpy as np
import datasets
"""
{
    "label": 0,
    "text": "I love sci-fi and am willing to put up with a lot. Sci-fi movies/TV are usually underfunded, under-appreciated and misunderstood. I tried to like this, I really did, but it is to good TV sci-fi as Babylon 5 is to Star Trek (the original). Silly prosthetics, cheap cardboard sets, stilted dialogues, CG that doesn't match the background, and painfully one-dimensional characters cannot be overcome with a 'sci-fi' setting. (I'm sure there are those of you out there who think Babylon 5 is good sci-fi TV. It's not. It's clichéd and uninspiring.) While US viewers might like emotion and character development, sci-fi is a genre that does not take itself seriously (cf. Star Trek). It may treat important issues, yet not as a serious philosophy. It's really difficult to care about the characters here as they are not simply foolish, just missing a spark of life. Their actions and reactions are wooden and predictable, often painful to watch. The makers of Earth KNOW it's rubbish as they have to always say \"Gene Roddenberry's Earth...\" otherwise people would not continue watching. Roddenberry's ashes must be turning in their orbit as this dull, cheap, poorly edited (watching it without advert breaks really brings this home) trudging Trabant of a show lumbers into space. Spoiler. So, kill off a main character. And then bring him back as another actor. Jeeez! Dallas all over again.",
}
"""
def load_train_data():
    # 获取当前文件所在目录
    current_dir = Path(__file__).parent
    # 构建数据目录的绝对路径
    data_path = current_dir / "datav2"
    
    # 获取所有xlsx文件，但排除test开头的文件
    all_files = list(data_path.glob("*.xlsx"))
    train_files = [file for file in all_files if not file.name.startswith("test_")]
    
    print(f"找到{len(train_files)}个训练数据文件：")
    for file in train_files:
        print(f"  - {file.name}")
        
    data = []
    for file in train_files:
        # 直接使用文件对象作为路径
        d = pd.read_excel(file)
        for _, row in d.iterrows():
            try:
                label = row["label"]
                # 确保标签是整数类型
                label = int(label) if pd.notna(label) else 0
                if label != 1:
                    label = 0
                label = int(label)
                text = row["title"] + "\n" + row["summary"]
                data.append({
                    "label": label,
                    "text": text
                })
            except Exception as e:
                print(f"处理文件 {file.name} 时出错：{e}")
    return data


def load_train_data_jishu():
    # 获取当前文件所在目录
    current_dir = Path(__file__).parent
    # 构建数据目录的绝对路径
    data_path = current_dir / "datav2"
    
    # 获取所有xlsx文件，但排除test开头的文件
    all_files = list(data_path.glob("*.xlsx"))
    train_files = [file for file in all_files if not file.name.startswith("test_")]
    
    print(f"找到{len(train_files)}个训练数据文件：")
    for file in train_files:
        print(f"  - {file.name}")
        
    data = []
    for file in train_files:
        # 直接使用文件对象作为路径
        d = pd.read_excel(file)
        for _, row in d.iterrows():
            try:
                label = row["is_tech"]
                # 确保标签是整数类型
                label = int(label) if pd.notna(label) else 0
                if label != 1:
                    label = 0
                label = int(label)
                text = row["title"] + "\n" + row["summary"]
                data.append({
                    "label": label,
                    "text": text
                })
            except Exception as e:
                print(f"处理文件 {file.name} 时出错：{e}")
    return data


def load_train_data_v2():
    with open("data/train_true.json", "r") as fp:
        d1 = json.load(fp)
    with open("data/train_true.json", "r") as fp:
        d2 = json.load(fp)

    return d1 + d2


def load_test_data():
    # 获取当前文件所在目录
    current_dir = Path(__file__).parent
    # 构建数据目录的绝对路径
    data_path = current_dir / "datav2"
    
    # 获取所有test开头的xlsx文件
    test_files = list(data_path.glob("test_*.xlsx"))
    
    print(f"找到{len(test_files)}个测试数据文件：")
    for file in test_files:
        print(f"  - {file.name}")
        
    data = []
    for file in test_files:
        # 直接使用文件对象作为路径
        d = pd.read_excel(file)
        for _, row in d.iterrows():
            try:
                label = row["label"]
                label = int(label) if pd.notna(label) else 0
                if label != 1:
                    label = 0
                label = int(label)
                text = row["title"] + "\n" + row["summary"]
                data.append({
                    "label": label,
                    "text": text
                })
            except Exception as e:
                print(f"处理文件 {file.name} 时出错：{e}")
    return data

def load_test_data_jishu():
    # 获取当前文件所在目录
    current_dir = Path(__file__).parent
    # 构建数据目录的绝对路径
    data_path = current_dir / "datav2"
    
    # 获取所有test开头的xlsx文件
    test_files = list(data_path.glob("test_*.xlsx"))
    
    print(f"找到{len(test_files)}个测试数据文件：")
    for file in test_files:
        print(f"  - {file.name}")
        
    data = []
    for file in test_files:
        # 直接使用文件对象作为路径
        d = pd.read_excel(file)
        for _, row in d.iterrows():
            try:
                label = row["is_tech"]
                label = int(label) if pd.notna(label) else 0
                if label != 1:
                    label = 0
                label = int(label)
                text = row["title"] + "\n" + row["summary"]
                data.append({
                    "label": label,
                    "text": text
                })
            except Exception as e:
                print(f"处理文件 {file.name} 时出错：{e}")
    return data

# 加载原始数据
train_data = load_train_data_jishu()
# train_data = load_train_data_v2()
test_data = load_test_data_jishu()

# 将数据转换为datasets格式
train_dataset = datasets.Dataset.from_list(train_data)
test_dataset = datasets.Dataset.from_list(test_data)

# 创建DatasetDict来组织数据
dataset_dict = datasets.DatasetDict({
    "train": train_dataset,
    "test": test_dataset
})

print("转换后的数据集结构：")
print(dataset_dict)
print("训练数据示例：", dataset_dict["train"][0])
print("测试数据示例：", dataset_dict["test"][0])

model_path = "/nfs/FM/gongoubo/checkpoints/dienstag/chinese-roberta-wwm-ext"
tokenizer = AutoTokenizer.from_pretrained(model_path)
def preprocess_function(examples):
    # 添加max_length参数，限制序列长度为模型支持的最大长度
    return tokenizer(examples["text"], truncation=True, max_length=512, padding="max_length")

train_data = dataset_dict["train"].map(preprocess_function, batched=True)
test_data = dataset_dict["test"].map(preprocess_function, batched=True)

print(train_data[0])

from transformers import DataCollatorWithPadding

data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
import evaluate

accuracy = evaluate.load("accuracy")
import numpy as np


def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=1)
    return accuracy.compute(predictions=predictions, references=labels)

# id2label = {0: "POSITIVE", 1: "NEGATIVE"}
# label2id = {"POSITIVE": 0, "NEGATIVE": 1}

id2label = {0: "NEGATIVE", 1: "POSITIVE"}
label2id = {"NEGATIVE": 0, "POSITIVE": 1}

from transformers import AutoModelForSequenceClassification, TrainingArguments, Trainer

model = AutoModelForSequenceClassification.from_pretrained(
    model_path, num_labels=2, id2label=id2label, label2id=label2id
)
training_args = TrainingArguments(
    output_dir="./my_awesome_model_jishu",
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    num_train_epochs=4,
    weight_decay=0.01,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    push_to_hub=False,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_data,
    eval_dataset=test_data,
    processing_class=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
)

if __name__ == "__main__":
    # 只有当train.py作为主程序运行时才执行训练
    trainer.train()

