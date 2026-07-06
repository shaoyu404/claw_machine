# bert_api.py - mmBERT 分類器 REST API
# 輸入文字字串，回傳分類標籤與信心度
#
# 安裝依賴：
#   pip install fastapi uvicorn --break-system-packages
#
# 啟動：
#   python bert_api.py
#   或
#   uvicorn bert_api:app --host 0.0.0.0 --port 8080

import time
import logging
import torch
import torch.nn as nn
from pathlib import Path
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModel

# ──────────────────────────────────────────
#  設定
# ──────────────────────────────────────────

CKPT_DIR = Path("/home/shaoyu/claw_machine/checkpoints/best_model")
MAX_LEN  = 64
DROPOUT  = 0.1
HOST     = "0.0.0.0"
PORT     = 8080

LABELS = [
    "forward_small",  "forward_medium",  "forward_large",
    "backward_small", "backward_medium", "backward_large",
    "left_small",     "left_medium",     "left_large",
    "right_small",    "right_medium",    "right_large",
    "grab", "release", "none",
]
ID2LABEL = {i: l for i, l in enumerate(LABELS)}

DISTANCE_MAP  = {"small": 10, "medium": 30, "large": 80}
DIRECTION_MAP = {"forward": "+Y", "backward": "-Y", "left": "-X", "right": "+X"}

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# ──────────────────────────────────────────
#  模型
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
#  全域模型（在 lifespan 裡載入）
# ──────────────────────────────────────────

model_state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """啟動時載入模型，關閉時釋放"""
    logger.info(f"載入模型: {CKPT_DIR}")
    t0 = time.perf_counter()

    device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(str(CKPT_DIR))
    model     = CommandClassifier(str(CKPT_DIR)).to(device)
    model.classifier.load_state_dict(
        torch.load(CKPT_DIR / "classifier.pt", map_location=device, weights_only=True)
    )
    model.eval()

    model_state["model"]     = model
    model_state["tokenizer"] = tokenizer
    model_state["device"]    = device

    logger.info(f"模型載入完成（{time.perf_counter()-t0:.2f}s）| 裝置: {device}")
    yield
    logger.info("關閉 API server")


# ──────────────────────────────────────────
#  FastAPI app
# ──────────────────────────────────────────

app = FastAPI(
    title="mmBERT 夾娃娃機指令分類 API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ──────────────────────────────────────────
#  Request / Response Schema
# ──────────────────────────────────────────

class PredictRequest(BaseModel):
    text: str

    model_config = {"json_schema_extra": {"example": {"text": "往右移動一點"}}}


class PredictResponse(BaseModel):
    text:        str
    label:       str
    confidence:  float
    command:     Optional[dict]
    latency_ms:  float


class BatchRequest(BaseModel):
    texts: list[str]

    model_config = {"json_schema_extra": {"example": {"texts": ["往右一點", "夾起來", "你好"]}}}


class BatchResponse(BaseModel):
    results:    list[PredictResponse]
    latency_ms: float


# ──────────────────────────────────────────
#  輔助函數
# ──────────────────────────────────────────

def label_to_command(label: str) -> dict | None:
    if label == "none":
        return None
    if label == "grab":
        return {"direction": "forward", "distance": 0, "action": "grab"}
    if label == "release":
        return {"direction": "forward", "distance": 0, "action": "release"}
    parts = label.rsplit("_", 1)
    if len(parts) != 2:
        return None
    direction, magnitude = parts
    return {
        "direction": direction,
        "distance":  DISTANCE_MAP.get(magnitude, 10),
        "action":    "move",
    }


@torch.no_grad()
def predict_batch(texts: list[str]) -> list[tuple[str, float]]:
    """批次推論，回傳 [(label, confidence), ...]"""
    tokenizer = model_state["tokenizer"]
    model     = model_state["model"]
    device    = model_state["device"]

    inputs = tokenizer(
        texts,
        max_length=MAX_LEN,
        padding=True,
        truncation=True,
        return_tensors="pt",
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.amp.autocast("cuda" if device.type == "cuda" else "cpu"):
        logits = model(inputs["input_ids"], inputs["attention_mask"])

    probs = torch.softmax(logits, dim=-1)
    preds = probs.argmax(dim=-1)

    return [
        (ID2LABEL[preds[i].item()], probs[i][preds[i]].item())
        for i in range(len(texts))
    ]


# ──────────────────────────────────────────
#  Endpoints
# ──────────────────────────────────────────

@app.get("/health")
def health():
    """確認 API 是否正常運行"""
    return {
        "status":  "ok",
        "device":  str(model_state.get("device", "not loaded")),
        "model":   str(CKPT_DIR),
    }


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    """單筆文字分類"""
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="text 不能為空")

    t0 = time.perf_counter()
    [(label, confidence)] = predict_batch([req.text])
    latency_ms = (time.perf_counter() - t0) * 1000

    logger.info(f"⏱️ {latency_ms:.1f}ms | {req.text!r} → {label} ({confidence:.3f})")

    return PredictResponse(
        text=req.text,
        label=label,
        confidence=round(confidence, 4),
        command=label_to_command(label),
        latency_ms=round(latency_ms, 2),
    )


@app.post("/predict/batch", response_model=BatchResponse)
def predict_batch_endpoint(req: BatchRequest):
    """批次文字分類（一次送多筆）"""
    if not req.texts:
        raise HTTPException(status_code=400, detail="texts 不能為空")
    if len(req.texts) > 64:
        raise HTTPException(status_code=400, detail="單次最多 64 筆")

    t0      = time.perf_counter()
    results = predict_batch(req.texts)
    total_ms = (time.perf_counter() - t0) * 1000

    responses = []
    for text, (label, confidence) in zip(req.texts, results):
        responses.append(PredictResponse(
            text=text,
            label=label,
            confidence=round(confidence, 4),
            command=label_to_command(label),
            latency_ms=round(total_ms / len(req.texts), 2),
        ))

    return BatchResponse(results=responses, latency_ms=round(total_ms, 2))


# ──────────────────────────────────────────
#  啟動
# ──────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("bert_api:app", host=HOST, port=PORT, reload=False)