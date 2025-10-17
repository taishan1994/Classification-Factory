import json
import os
import numpy as np
import pandas as pd
import datasets
import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score
from pathlib import Path
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
)
import evaluate

# 设置NCCL环境变量
os.environ["NCCL_P2P_DISABLE"] = "1"
os.environ["NCCL_IB_DISABLE"] = "1"

# 标签定义
LABELS = ["算法", "芯片", "AI产品", "其它", "是否有用", "是否技术"]
ID2LABEL = {i: label for i, label in enumerate(LABELS)}
LABEL2ID = {label: i for i, label in enumerate(LABELS)}

# 数据路径
DATA_DIR = Path(__file__).parent / "lm_multi_data"


def load_multilabel_data(split="train"):
    """
    加载多标签训练或测试数据
    假设 Excel 中包含如下列：
        title, summary, is_algorithm, is_chip, is_ai_product, is_other
    或者统一在一个列中如 labels_json="[\"algorithm\", \"chip\"]"
    这里我们假设使用分开的 0/1 列
    """
    if split == "train":
        files = list(DATA_DIR.glob("*.xlsx"))
        files = [f for f in files if not f.name.startswith("test_")]
    else:
        files = list(DATA_DIR.glob("test_*.xlsx"))

    print(f"找到 {len(files)} 个{split}文件：")
    for f in files:
        print(f"  - {f.name}")

    data = []
    for file in files:
        df = pd.read_excel(file)
        for _, row in df.iterrows():
            try:
                # 提取每个标签（假设存在这些列）
                label1 = row["算法"]
                label2 = row["芯片"]
                label3 = row["AI产品"]
                label4 = row["其它"]
                label_vec = [
                    float(label1) if pd.notna(label1) else 0.0,
                    float(label2) if pd.notna(label2) else 0.0,
                    float(label3) if pd.notna(label3) else 0.0,
                    float(label4) if pd.notna(label4) else 0.0,
                ]

                # print(label_vec)

                # 可加入校验：至少有一个标签为1
                # if sum(label_vec) == 0:
                #     print(f"警告：样本无标签，跳过：{row['title']}")
                #     continue

                text = f"{row['title']}\n{row['summary']}"

                data.append({
                    "text": text,
                    "labels": label_vec  # 多标签 binary vector
                })
            except Exception as e:
                print(f"处理行时出错：{e}")
    return data


def load_multi_label_data_v3(split="train"):
    """
    加载多标签训练或测试数据
    假设 Excel 中包含如下列：
        title, summary, is_algorithm, is_chip, is_ai_product, is_other
    或者统一在一个列中如 labels_json="[\"algorithm\", \"chip\"]"
    这里我们假设使用分开的 0/1 列
    """
    with open(f"lm_multi_data/{split}_补充两类标签.json", "r") as f:
        data = json.load(f)
    return data

def load_multi_label_data_v2(split="train"):
    """
    加载多标签训练或测试数据
    假设 Excel 中包含如下列：
        title, summary, is_algorithm, is_chip, is_ai_product, is_other
    或者统一在一个列中如 labels_json="[\"algorithm\", \"chip\"]"
    这里我们假设使用分开的 0/1 列
    """
    with open(f"multi_data/{split}.json", "r") as f:
        data = json.load(f)
    return data


def train():
    # === 加载数据 ===
    train_data = load_multi_label_data_v3("train")
    test_data = load_multi_label_data_v2("test")

    # 转换为 Hugging Face Dataset
    train_dataset = datasets.Dataset.from_list(train_data)
    test_dataset = datasets.DatasetDict({"train": train_dataset})

    if test_data:
        test_dataset["test"] = datasets.Dataset.from_list(test_data)

    print("数据集结构：", test_dataset)
    print("示例：", test_dataset["train"][0])

    model_path = "/nfs/FM/gongoubo/checkpoints/dienstag/chinese-roberta-wwm-ext"
    tokenizer = AutoTokenizer.from_pretrained(model_path)

    def preprocess_function(examples):
        texts = examples["text"]
        result = tokenizer(
            texts,
            truncation=True,
            max_length=512,
            padding="max_length",
            return_tensors=None  # 返回普通list即可
        )
        # 保留 labels
        result["labels"] = examples["labels"]
        return result

    # 批量映射
    encoded_train = test_dataset["train"].map(preprocess_function, batched=True)
    encoded_test = test_dataset["test"].map(preprocess_function, batched=True) if "test" in test_dataset else None

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    # 加载模型：多标签分类，num_labels=4，使用 sigmoid 而非 softmax
    model = AutoModelForSequenceClassification.from_pretrained(
        model_path,
        num_labels=len(LABELS),
        problem_type="multi_label_classification",  # 关键！告诉模型这是多标签任务
        id2label=ID2LABEL,
        label2id=LABEL2ID
    )

    def compute_metrics(eval_pred):
        logits, labels = eval_pred  # labels shape: (batch_size, num_labels)
        
        # 应用 sigmoid 得到概率
        probabilities = 1 / (1 + np.exp(-logits))
        predictions = (probabilities > 0.5).astype(int)  # 转为 0/1
        
        # 注意：labels 可能是 float32，先转为 int
        labels = labels.astype(int)

        # 计算每个类别的指标
        f1_per_class = f1_score(labels, predictions, average=None, zero_division=0)
        precision_per_class = precision_score(labels, predictions, average=None, zero_division=0)
        recall_per_class = recall_score(labels, predictions, average=None, zero_division=0)
        
        # 计算 macro 和 micro 平均
        f1_macro = f1_score(labels, predictions, average='macro', zero_division=0)
        f1_micro = f1_score(labels, predictions, average='micro', zero_division=0)
        precision_macro = precision_score(labels, predictions, average='macro', zero_division=0)
        recall_macro = recall_score(labels, predictions, average='macro', zero_division=0)
        
        # 获取类别数量
        num_labels = labels.shape[1]
        
        # 构造返回字典
        metrics = {
            "f1_macro": f1_macro,
            "f1_micro": f1_micro,
            "precision_macro": precision_macro,
            "recall_macro": recall_macro,
        }
        
        # 添加每个类别的指标
        for i in range(num_labels):
            metrics.update({
                f"f1_class_{i}": f1_per_class[i],
                f"precision_class_{i}": precision_per_class[i],
                f"recall_class_{i}": recall_per_class[i]
            })
        
        return metrics

    training_args = TrainingArguments(
        output_dir="./my_awesome_model_multilabel_v4",
        learning_rate=2e-5,
        per_device_train_batch_size=8,   # 多标签可能需要稍小 batch
        per_device_eval_batch_size=8,
        num_train_epochs=6,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",  # 以 macro F1 为准
        greater_is_better=True,
        logging_dir="./logs",
        report_to="none",  # 如不想上传至 wandb/hub
    )

    # 初始化 Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=encoded_train,
        eval_dataset=encoded_test,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    trainer.train()

    # 可选：保存模型
    model.save_pretrained("./my_awesome_model_multilabel_v4/final")
    tokenizer.save_pretrained("./my_awesome_model_multilabel_v4/final")


# 开始训练
if __name__ == "__main__":
    train()
    # train_data = load_multilabel_data("train")
    # test_data = load_multilabel_data("test")
