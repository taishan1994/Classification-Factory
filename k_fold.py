from dataclasses import dataclass
import json
import os
import numpy as np
import pandas as pd
import datasets
from sklearn.model_selection import KFold
from pathlib import Path
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
)
import torch

# 设置NCCL环境变量
os.environ["NCCL_P2P_DISABLE"] = "1"
os.environ["NCCL_IB_DISABLE"] = "1"

# 标签定义
# LABELS = ["算法", "芯片", "AI产品", "其它", "是否有用", "是否技术"]
LABELS = ["算法", "芯片", "AI产品", "其它"]
ID2LABEL = {i: label for i, label in enumerate(LABELS)}
LABEL2ID = {label: i for i, label in enumerate(LABELS)}

# 数据路径
DATA_DIR = Path(__file__).parent / "multi_data"

# 设置随机种子以确保结果可复现
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

# 配置参数
KFOLD_SPLITS = 5
THRESHOLD_MODELS = 3  # 超过3个模型预测一致则标记为正确样本
OUTPUT_DIR = Path("kfold_results")
OUTPUT_DIR.mkdir(exist_ok=True)


def load_multi_label_data(split="train"):
    """
    加载多标签训练或测试数据
    """
    with open(DATA_DIR / f"{split}_v2.json", "r") as f:
        data = json.load(f)
    return data

def post_process(data):
    tmp_data = []
    for d in data:
        text = d["text"]
        labels = d["labels"][:4]
        tmp_data.append({
            "text": text,
            "labels": labels
        })
    return tmp_data


def preprocess_function(examples, tokenizer):
    """
    预处理函数，用于对文本进行tokenize
    """
    texts = examples["text"]
    result = tokenizer(
        texts,
        truncation=True,
        max_length=512,
        padding="max_length",
        return_tensors=None  # 返回普通list即可
    )
    # 保留 labels
    if "labels" in examples:
        result["labels"] = examples["labels"]
    return result


def compute_metrics(eval_pred):
    """
    计算评估指标
    """
    from sklearn.metrics import f1_score, precision_score, recall_score
    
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
    
    # 构造返回字典
    metrics = {
        "f1_macro": f1_macro,
        "f1_micro": f1_micro,
    }
    
    # 添加每个类别的指标
    for i in range(len(LABELS)):
        metrics.update({
            f"f1_class_{i}": f1_per_class[i],
            f"precision_class_{i}": precision_per_class[i],
            f"recall_class_{i}": recall_per_class[i]
        })
    
    return metrics


def train_fold_model(train_dataset, val_dataset, fold_num):
    """
    训练单个fold的模型
    """
    print(f"开始训练第 {fold_num} 折模型")
    
    # 模型和分词器路径
    model_path = "/nfs/FM/gongoubo/checkpoints/dienstag/chinese-roberta-wwm-ext"
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    
    # 预处理数据
    encoded_train = train_dataset.map(
        lambda examples: preprocess_function(examples, tokenizer), 
        batched=True
    )
    encoded_val = val_dataset.map(
        lambda examples: preprocess_function(examples, tokenizer), 
        batched=True
    )
    
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
    
    # 加载模型
    model = AutoModelForSequenceClassification.from_pretrained(
        model_path,
        num_labels=len(LABELS),
        problem_type="multi_label_classification",
        id2label=ID2LABEL,
        label2id=LABEL2ID
    )
    
    # 训练参数
    output_dir = OUTPUT_DIR / f"model_fold_{fold_num}"
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        learning_rate=2e-5,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        num_train_epochs=2, 
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        logging_dir=str(OUTPUT_DIR / "logs"),
        report_to="none",
    )
    
    # 初始化 Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=encoded_train,
        eval_dataset=encoded_val,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )
    
    # 训练模型
    trainer.train()
    
    # 保存模型
    model.save_pretrained(str(output_dir / "final"))
    tokenizer.save_pretrained(str(output_dir / "final"))
    
    print(f"第 {fold_num} 折模型训练完成")
    
    return model, tokenizer, output_dir


def predict_with_model(model, tokenizer, dataset):
    """
    使用模型进行预测
    """
    # 预处理数据
    encoded_dataset = dataset.map(
        lambda examples: preprocess_function(examples, tokenizer), 
        batched=True
    )
    
    # 创建Trainer用于预测
    trainer = Trainer(model=model, tokenizer=tokenizer)
    
    # 获取预测结果
    predictions = trainer.predict(encoded_dataset)
    
    # 应用sigmoid得到概率并转换为预测标签
    logits = predictions.predictions
    probabilities = 1 / (1 + np.exp(-logits))
    pred_labels = (probabilities > 0.5).astype(int)
    
    return pred_labels, probabilities


def detect_noisy_samples(all_predictions, true_labels):
    """
    检测噪声样本
    如果超过三个模型的预测标签和真实标签一致，则标记为正确样本
    否则标记为噪声样本
    """
    # 计算每个样本在各个模型上的预测与真实标签的匹配情况
    sample_matches = []
    
    for i in range(len(true_labels)):
        # 统计每个模型预测正确的标签数量
        model_matches = []
        for model_pred in all_predictions:
            # 计算当前模型对该样本的预测与真实标签的匹配程度
            # 对于多标签分类，我们认为预测与真实标签在某个类别上都为1或都为0才算匹配
            matches = np.sum(model_pred[i] == np.array(true_labels[i]).astype(int))
            # 如果所有标签都匹配，则认为模型预测正确
            if matches == len(LABELS):
                model_matches.append(1)
            else:
                model_matches.append(0)
        
        # 计算有多少个模型预测正确
        correct_models = sum(model_matches)
        
        # 判断是否为噪声样本
        is_correct = 1 if correct_models >= THRESHOLD_MODELS else 0
        
        sample_matches.append({
            "sample_index": i,
            "correct_models": correct_models,
            "is_correct": is_correct
        })
    
    return sample_matches


def kfold_validation():
    """
    执行k-fold交叉验证并检测噪声样本
    """
    # 加载数据
    train_data = load_multi_label_data("train")
    train_data = post_process(train_data)
    print(f"总训练样本数: {len(train_data)}")
    
    # 创建KFold分割器
    kf = KFold(n_splits=KFOLD_SPLITS, shuffle=True, random_state=SEED)
    
    # 存储每个fold的模型预测结果
    all_predictions = []
    
    # 原始数据中的文本和标签
    original_texts = [item["text"] for item in train_data]
    true_labels = [item["labels"] for item in train_data]
    
    # 执行k-fold交叉验证
    for fold_num, (train_indices, val_indices) in enumerate(kf.split(train_data)):
        # 分割数据
        train_fold_data = [train_data[i] for i in train_indices]
        val_fold_data = [train_data[i] for i in val_indices]
        
        print(f"\n第 {fold_num+1} 折:")
        print(f"  训练样本数: {len(train_fold_data)}")
        print(f"  验证样本数: {len(val_fold_data)}")
        
        # 转换为Hugging Face Dataset
        train_dataset = datasets.Dataset.from_list(train_fold_data)
        val_dataset = datasets.Dataset.from_list(val_fold_data)

        
        # 训练当前fold的模型
        model, tokenizer, _ = train_fold_model(train_dataset, val_dataset, fold_num+1)
        
        # 使用当前模型对整个训练集进行预测
        # 创建包含所有训练样本的Dataset
        full_train_dataset = datasets.Dataset.from_list(train_data)
        
        # 获取预测结果
        pred_labels, _ = predict_with_model(model, tokenizer, full_train_dataset)
        
        # 存储预测结果
        all_predictions.append(pred_labels)
        
        # 释放内存
        del model
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
    
    # 检测噪声样本
    print("\n开始检测噪声样本...")
    sample_results = detect_noisy_samples(all_predictions, true_labels)
    
    # 构建结果数据框
    results_df = pd.DataFrame({
        "text": original_texts,
        "true_labels": [str(labels) for labels in true_labels]
    })
    
    # 添加每个模型的预测结果
    for i in range(KFOLD_SPLITS):
        results_df[f"model_{i+1}_pred"] = [str(list(pred)) for pred in all_predictions[i]]
    
    # 添加噪声检测结果
    results_df["correct_models"] = [r["correct_models"] for r in sample_results]
    results_df["is_correct"] = [r["is_correct"] for r in sample_results]
    results_df["is_noisy"] = results_df["is_correct"].apply(lambda x: 1 - x)
    
    # 保存结果到Excel
    output_excel = OUTPUT_DIR / "kfold_validation_results_ori.xlsx"
    results_df.to_excel(output_excel, index=False)
    print(f"\n结果已保存至: {output_excel}")
    
    # 统计结果
    correct_count = results_df["is_correct"].sum()
    noisy_count = results_df["is_noisy"].sum()
    
    print(f"\n统计结果:")
    print(f"  总样本数: {len(results_df)}")
    print(f"  正确标注样本数: {correct_count} ({correct_count/len(results_df)*100:.2f}%)")
    print(f"  噪声样本数: {noisy_count} ({noisy_count/len(results_df)*100:.2f}%)")
    
    # 保存详细的预测结果和噪声检测结果
    detailed_results = []
    for i, row in results_df.iterrows():
        detailed_results.append({
            "text": row["text"],
            "true_labels": eval(row["true_labels"]),
            "predictions": {
                f"model_{j+1}": eval(row[f"model_{j+1}_pred"])
                for j in range(KFOLD_SPLITS)
            },
            "correct_models": row["correct_models"],
            "is_correct": bool(row["is_correct"]),
            "is_noisy": bool(row["is_noisy"])
        })
    
    with open(OUTPUT_DIR / "detailed_results_ori.json", "w", encoding="utf-8") as f:
        json.dump(detailed_results, f, ensure_ascii=False, indent=2)
    

if __name__ == "__main__":
    kfold_validation()