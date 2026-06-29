# bert_parser.py - mmBERT 推論模組（取代 llm_parser.py）
# 15 類分類器 → 標準 JSON 指令
#
# 使用方式：
#   from bert_parser import parse_to_json

import time
import logging
import torch
import torch.nn as nn
from pathlib import Path
from transformers import AutoTokenizer, AutoModel

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────
#  設定
# ──────────────────────────────────────────

CKPT_DIR = Path("/home/shaoyu/claw_machine/checkpoints/best_model")
MAX_LEN  = 64
DROPOUT  = 0.1

# 15 個類別
LABELS = [
    "forward_small",  "forward_medium",  "forward_large",
    "backward_small", "backward_medium", "backward_large",
    "left_small",     "left_medium",     "left_large",
    "right_small",    "right_medium",    "right_large",
    "grab", "release", "none",
]
ID2LABEL = {i: l for i, l in enumerate(LABELS)}

# 幅度 → 距離（mm）對應
DISTANCE_MAP = {
    "small":  10,
    "medium": 30,
    "large":  80,
}

# 方向 → EPSON 軸向
DIRECTION_MAP = {
    "forward":  "+Y",
    "backward": "-Y",
    "left":     "-X",
    "right":    "+X",
}


# ──────────────────────────────────────────
#  模型架構（與 train.py 一致）
# ──────────────────────────────────────────

class CommandClassifier(nn.Module):
    def __init__(self, model_id: str, num_labels: int = 15, dropout: float = 0.1):
        super().__init__()
        self.encoder    = AutoModel.from_pretrained(model_id)
        hidden          = self.encoder.config.hidden_size
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, num_labels),
        )

    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        return self.classifier(out.last_hidden_state[:, 0, :])


# ──────────────────────────────────────────
#  類別 → JSON 指令轉換
# ──────────────────────────────────────────

def label_to_command(label: str) -> dict | None:
    """
    把 15 類標籤轉成 tcp_adapter 需要的 JSON 格式

    輸出格式：
        {"direction": "right", "distance": 10, "action": "move"}
        {"direction": "forward", "distance": 0, "action": "grab"}
        {"direction": "forward", "distance": 0, "action": "release"}
        None  ← none 類，不送出指令
    """
    if label == "none":
        return None

    if label == "grab":
        return {"direction": "forward", "distance": 0, "action": "grab"}

    if label == "release":
        return {"direction": "forward", "distance": 0, "action": "release"}

    # 方向_幅度（例：forward_small）
    parts = label.rsplit("_", 1)
    if len(parts) != 2:
        logger.warning(f"無法解析標籤: {label}")
        return None

    direction, magnitude = parts
    if direction not in DIRECTION_MAP:
        logger.warning(f"未知方向: {direction}")
        return None

    distance = DISTANCE_MAP.get(magnitude, 10)
    return {
        "direction": direction,
        "distance":  distance,
        "action":    "move",
    }


# ──────────────────────────────────────────
#  推論器（單例模式，只載入一次）
# ──────────────────────────────────────────

class BertParser:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def _init(self):
        if self._initialized:
            return

        logger.info(f"載入 mmBERT 分類器: {CKPT_DIR}")
        t0 = time.perf_counter()

        self.device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(str(CKPT_DIR))
        self.model     = CommandClassifier(str(CKPT_DIR)).to(self.device)
        self.model.classifier.load_state_dict(
            torch.load(CKPT_DIR / "classifier.pt", map_location=self.device, weights_only=True)
        )
        self.model.eval()

        elapsed = time.perf_counter() - t0
        logger.info(f"mmBERT 載入完成（{elapsed:.2f}s）| 裝置: {self.device}")
        self._initialized = True

    def predict(self, text: str) -> tuple[str, float]:
        """
        回傳 (label, confidence)
        """
        self._init()

        inputs = self.tokenizer(
            text,
            max_length=MAX_LEN,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            logits = self.model(inputs["input_ids"], inputs["attention_mask"])
            probs  = torch.softmax(logits, dim=-1)[0]
            pred   = probs.argmax().item()

        label      = ID2LABEL[pred]
        confidence = probs[pred].item()
        return label, confidence


# 全域單例
_parser = BertParser()


# ──────────────────────────────────────────
#  對外介面（與 llm_parser.py 相容）
# ──────────────────────────────────────────

def parse_to_json(text: str) -> dict | None:
    """
    輸入：ASR 辨識文字
    輸出：{"direction": ..., "distance": ..., "action": ...} 或 None

    與 llm_parser.parse_to_json 介面相容，可直接替換。
    """
    if not text or not text.strip():
        return None

    t0 = time.perf_counter()

    label, confidence = _parser.predict(text)
    elapsed_ms = (time.perf_counter() - t0) * 1000

    logger.info(f"⏱️  BERT: {elapsed_ms:.1f}ms | {text!r} → {label} ({confidence:.3f})")

    # 信心度太低（< 40%）視為 none
    if confidence < 0.4:
        logger.warning(f"信心度過低 ({confidence:.3f})，忽略指令: {text!r}")
        return None

    command = label_to_command(label)

    if command:
        logger.info(f"指令: {command}")
    else:
        logger.info(f"無效指令（none 類），忽略")

    return command


def parse_partial(text: str) -> dict | None:
    """
    Streaming partial 辨識用（與 llm_parser.parse_partial 介面相容）
    BERT 推論速度夠快，直接用完整推論即可
    """
    return parse_to_json(text)


# ──────────────────────────────────────────
#  快速測試（直接執行此檔案）
# ──────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")

    test_cases = [
        ("往右移動一點",    "right_small"),
        ("往前走很多",      "forward_large"),
        ("夾起來",         "grab"),
        ("放開",           "release"),
        ("你好嗎",         "none"),
        ("go back a bit",  "backward_small"),
        ("left 大幅移動",   "left_large"),
        ("move right",     "right_medium"),
        ("往後退",         "backward_medium"),
        ("抓住它",         "grab"),
    ]

    print("\n" + "="*65)
    print("  mmBERT 推論測試")
    print("="*65)
    print(f"  {'輸入':<25} {'預測標籤':<20} {'信心度':<8} {'指令 JSON'}")
    print(f"  {'─'*25} {'─'*20} {'─'*8} {'─'*20}")

    correct = 0
    for text, expected_label in test_cases:
        label, conf = _parser.predict(text)
        command     = label_to_command(label)
        ok          = "✅" if label == expected_label else "❌"
        cmd_str     = str(command) if command else "（無動作）"
        print(f"  {ok} {text:<23} {label:<20} {conf:.3f}   {cmd_str}")
        if label == expected_label:
            correct += 1

    print(f"\n  準確率: {correct}/{len(test_cases)} = {correct/len(test_cases)*100:.0f}%")
    print("="*65)