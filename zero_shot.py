# zero_shot_test.py
import torch
import numpy as np
from transformers import AutoTokenizer, AutoModel
from sklearn.metrics.pairwise import cosine_similarity

# MODEL_ID  = "/home/shaoyu/claw_machine/models/mmbert-base"
MODEL_ID = "/home/shaoyu/claw_machine/checkpoints/best_model"
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model     = AutoModel.from_pretrained(MODEL_ID, dtype=torch.float32).cuda().eval()

# 每個類別的「原型句子」
PROTOTYPES = {
    "forward_small":   ["往前一點", "向前稍微移動", "前進一下"],
    "forward_medium":  ["往前移動", "向前走", "前進"],
    "forward_large":   ["往前很多", "向前大幅移動", "前進很遠"],
    "backward_small":  ["往後一點", "向後稍微", "後退一下"],
    "backward_medium": ["往後移動", "向後走", "後退"],
    "backward_large":  ["往後很多", "向後大幅", "後退很遠"],
    "left_small":      ["往左一點", "向左稍微", "左移一下"],
    "left_medium":     ["往左移動", "向左走", "左移"],
    "left_large":      ["往左很多", "向左大幅", "左移很遠"],
    "right_small":     ["往右一點", "向右稍微", "右移一下"],
    "right_medium":    ["往右移動", "向右走", "右移"],
    "right_large":     ["往右很多", "向右大幅", "右移很遠"],
    "grab":            ["夾取", "抓起來", "夾住", "抓"],
    "release":         ["放開", "鬆手", "放掉", "釋放"],
    "none":            ["好的", "謝謝", "今天天氣好", "沒事"],
}

# 測試句子
TEST_CASES = [
    ("稍微往右",         "right_small"),
    ("向左走很遠",       "left_large"),
    ("抓住它",           "grab"),
    ("放開手",           "release"),
    ("前進一大步",       "forward_large"),
    ("你好嗎",           "none"),
    ("往後退一點點",     "backward_small"),
    ("移動到右邊",       "right_medium"),
]

def get_embedding(texts):
    inputs = tokenizer(texts, return_tensors="pt", padding=True,
                       truncation=True, max_length=64)
    inputs = {k: v.cuda() for k, v in inputs.items()}
    with torch.no_grad():
        out = model(**inputs)
    return out.last_hidden_state[:, 0, :].cpu().numpy()

# 計算每個類別的原型向量（取平均）
print("計算類別原型向量...")
proto_vecs  = {}
proto_names = []
proto_matrix = []
for label, sentences in PROTOTYPES.items():
    emb = get_embedding(sentences).mean(axis=0)
    proto_vecs[label]  = emb
    proto_names.append(label)
    proto_matrix.append(emb)
proto_matrix = np.array(proto_matrix)

# 測試
print("\n" + "="*60)
print(f"  {'輸入句子':<20} {'預測':<20} {'正確':<20} {'✓'}")
print("="*60)

correct = 0
for text, true_label in TEST_CASES:
    emb   = get_embedding([text])
    sims  = cosine_similarity(emb, proto_matrix)[0]
    pred  = proto_names[sims.argmax()]
    ok    = "✅" if pred == true_label else "❌"
    if pred == true_label:
        correct += 1
    print(f"  {text:<20} {pred:<20} {true_label:<20} {ok}")

print("="*60)
print(f"  零樣本準確率: {correct}/{len(TEST_CASES)} = {correct/len(TEST_CASES)*100:.0f}%")
print("="*60)