
import torch

# 标签定义
LABELS = ["算法", "芯片", "AI产品", "其它", "是否有用", "是否技术"]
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
model_dir = "./my_awesome_model_multilabel_v3/final"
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

text = """- 2026年1月20日至21日，新加坡博览中心将举办AAAI 2026联合会议“大语言模型中的深度逻辑推理”，由清华大学、北京大学、斯坦福大学、卡内基梅隆大学、墨尔本大学、奥克兰大学、艾伦人工智能研究所等机构学者共同组织。  
- 会议聚焦大语言模型在逻辑与符号推理方面的缺陷，旨在提升其在演绎、归纳与溯因推理任务中的能力，解决模型在复杂逻辑问题中出现自相矛盾回答的问题。  
- 征稿主题涵盖LLM逻辑问答、思维链推理、外部工具调用、逻辑一致性、符号表达与多智能体推理等，鼓励跨学科研究。  
- 截稿日期为2025年10月31日和12月5日，采用OpenReview平台投稿，论文格式遵循AAAI标准，审稿为单盲制，优秀论文将获口头报告及奖项。  
- 会议设特邀报告、专题讨论、口头展示与海报展示环节，会议主席包括刘奋荣、迈克尔·威特布鲁克、李昊轩、宫明明、张坤、彼得·克拉克、范丙申和林宙辰。

"""
res = pipe(text)
print(res)

res, pred = predict(text, model, tokenizer)
print(res)
print(pred)