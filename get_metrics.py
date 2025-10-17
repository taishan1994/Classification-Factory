
import torch
from tqdm import tqdm
import utils
import numpy as np
from sklearn.metrics import precision_recall_fscore_support,classification_report

# 标签定义
LABELS = ["算法", "芯片", "AI产品", "其它", "是否有用", "是否技术"]
LABELS_MAP = {"算法":0, "芯片":1, "AI产品":2, "其它":3, "业界":3}
ID2LABEL = {i: label for i, label in enumerate(LABELS)}
LABEL2ID = {label: i for i, label in enumerate(LABELS)}


def predict(text: str, model, tokenizer):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512, padding=True).to(model.device)
    outputs = model(**inputs)
    probs = torch.sigmoid(outputs.logits).cpu().detach().numpy()[0]
    preds = (probs > 0.5).astype(int)
    result = {}
    for i, label in ID2LABEL.items():
        result[label] = float(probs[i])
    return result, preds

# 示例
from transformers import (
    pipeline, 
    AutoTokenizer,
    AutoModelForSequenceClassification,
)
# model_dir = "./my_awesome_model_multilabel_v3/checkpoint-2634"
model_dir = "./my_awesome_model_multilabel_v2/checkpoint-1240"
# model_dir = "./my_awesome_model_multilabel_v4/final"
tokenizer = AutoTokenizer.from_pretrained(model_dir)
model = AutoModelForSequenceClassification.from_pretrained(
    model_dir, 
    problem_type="multi_label_classification"  # ✅ 正确位置
)
pipe = pipeline("text-classification", model=model, 
tokenizer=tokenizer)
text = """"- 雷军在2025年9月24日微博发文称，小米在造车和重启造芯两个项目上几乎同时决策，并将前十年积累的全部资金投入其中，形容为“同时供家里两个孩子上大学”，压力巨大，其年度演讲将于9月25日晚7点举行，主题为《改变》，将揭秘小米玄戒芯片和小米汽车背后的故事。
- 阿里巴巴宣布与英伟达在Physical AI领域展开合作，阿里云人工智能平台PAI将集成英伟达Physical AI软件栈，提供从数据预处理、仿真生成到模型训练评估、机器人强化学习等全链路服务，显著缩短具身智能与辅助驾驶等应用的开发周期。
- 阿里夸克于2025年9月24日发布全新AI创作平台“造点”，集成AI生图与AI生视频能力，率先接入通义万相Wan2.5，成为国内首个支持音画同步视频生成的平台，推动AI内容创作效率提升。
- 理想汽车CEO李想宣布，理想i6将标配AD Max高阶辅助驾驶系统，并永久免除使用费用，强调高阶辅助驾驶不应收费，旨在让更多消费者体验中国人工智能带来的便利。
- 百度入选《财富》2025年“改变世界”企业榜单，因其“萝卜快跑”自动驾驶项目在安全性与影响力方面表现突出，这是百度继2019年后再度上榜。

"
"""
res = pipe(text)
print(res)

res, pred = predict(text, model, tokenizer)
print(res)
print(pred)


def load_v3_test():
    path = "./lm_multi_data/online_test_final.xlsx"
    lines = utils.read_xlsx(path)[1:]
    datas = []
    
    
    for line in lines:
        label_id = [0,0,0,0]
        for label in line[3].split(','):
            label_id[LABELS_MAP[label]] = 1
        datas.append({
            "text": line[0],
            "label": label_id,
        })
    print(datas[0])
    return datas

def load_v3_train():
    path = "/nfs/FM/luomao/program/bert_cls/multi_data/train_1014.json"
    lines = utils.read_json(path)
    datas = []

    for line in lines:
        label_id = line['labels'][:4]
        label_id = [int(i) for i in label_id]

        datas.append({
            "text": line["text"],
            "label": label_id,
        })
    return datas

def metrix(pred_total, label_total):
    pred_total = np.array(pred_total)
    label_total = np.array(label_total)
    res = classification_report(label_total, pred_total, target_names=["算法", "芯片", "AI产品", "其它"])
    print(res)

def run_v3_test():
    data = load_v3_test()
    pred_total = []
    label_total = []
    for d in tqdm(data):
        res, pred = predict(d["text"], model, tokenizer)
        pred_total.append(pred[:4])
        label_total.append(d["label"])

        pred_content = []
        for i, p in enumerate(pred[:4]):
            if p == 1:
                pred_content.append(LABELS[i])
        d['pred_content'] = ','.join(pred_content)

        label_content = []
        for i, l in enumerate(d["label"]):
            if l == 1:
                label_content.append(LABELS[i])
        d['label'] = ','.join(label_content)

        if d['pred_content'] != d['label']:
            print(d['text'], d['pred_content'] , d['label'], pred[4])
            print("="*100)
    # utils.save_json(data, "/nfs/FM/luomao/program/bert_cls/multi_data/train_1014_pred_v3.json")
    # utils.save_xlsx(utils.jsonl2csv(data), "/nfs/FM/luomao/program/bert_cls/multi_data/train_1014_pred_v3.xlsx")

    metrix(pred_total, label_total)
    


if __name__ == "__main__":
    run_v3_test()