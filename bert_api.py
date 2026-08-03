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

import time                                             # 用於計算程式執行的時間（例如計算模型推理花了多少毫秒）
import logging                                          # 用於在終端機列印標準日誌（Log），方便追蹤程式運行狀態或排查錯誤
import torch                                            # PyTorch 核心套件，用來處理張量（Tensor）、GPU 加速以及模型運算                       
import torch.nn as nn                                   # PyTorch 的神經網路模組（Neural Network），用來搭建客製化的分類器結構
from pathlib import Path                                # 用於處理檔案與資料夾路徑，比舊的 os.path 更直覺、更好用
from contextlib import asynccontextmanager              # 用於管理非同步資源的生命週期（這裡用來控制 API 啟動時加載模型、關閉時釋放）
from typing import Optional                             # 用於型態標註（Type Hinting），表示某個變數可以是特定型態或 None

from fastapi import FastAPI, HTTPException              # FastAPI 是核心 Web 框架；HTTPException 用於回傳錯誤訊息（如 400 Bad Request）
from fastapi.middleware.cors import CORSMiddleware      # 解決跨來源資源共享（CORS）問題，允許前端（網頁）跨網域呼叫這個 API
from pydantic import BaseModel                          # 用於定義 API 的資料結構（Schema），會自動驗證前端傳進來的 JSON 欄位與型態是否正確
from transformers import AutoTokenizer, AutoModel       # AutoTokenizer 用於將人類文字轉成電腦懂的數字（Token）
                                                        # AutoModel 用於載入預訓練的 BERT 語言模型（這裡指的是 mmBERT）

import subprocess                                                        

# ──────────────────────────────────────────
#  設定
# ──────────────────────────────────────────

# 【模型權重路徑】：指定 AI 模型檔案存放的資料夾（Checkpoint）。
# ⚠️ 注意：如果換電腦執行、或者使用者名稱不是 shaoyu，一定要修改此處路徑！
CKPT_DIR = Path("/home/shaoyu/claw_machine/checkpoints/best_model")
MAX_LEN  = 64               # 【最大文字長度】：限制輸入的句子最多只吃 64 個字（Token），超出的部分會被切斷，確保模型運算速度。
DROPOUT  = 0.1              # 【失活率】：深度學習中用來防止模型過擬合（Overfitting）的參數，這裡設定為 10%。
HOST     = "0.0.0.0"        # 【伺服器 IP 設定】：設為 "0.0.0.0" 代表綁定本機所有網路介面，允許同個區域網路或外網的所有設備連線過來。
PORT     = 8080             # 【伺服器連接埠】：指定 API 服務對外開放的 Port 號為 8080。

# 【大腦認知標籤】：定義 AI 模型唯一認得的 15 種行為類別。
# 不論使用者說什麼話，AI 都必須從這 15 個標籤中挑出一個最接近的。
LABELS = [
    "forward_small",  "forward_medium",  "forward_large",
    "backward_small", "backward_medium", "backward_large",
    "left_small",     "left_medium",     "left_large",
    "right_small",    "right_medium",    "right_large",
    "grab", "release", "none",
]

# 【ID 轉標籤字典】：利用字典生成式，把數字索引（0~14）與文字標籤做對應（如 {0: "forward_small", 12: "grab"}）。
# 因為 AI 數學運算只認得數字，這用於最後將 AI 輸出的數字還原成人類看得懂的動作文字。
ID2LABEL = {i: l for i, l in enumerate(LABELS)}
# 【距離映射表】：將語意上的程度（小、中、大），量化轉換為真實機台硬體看得懂的物理控制數值。
DISTANCE_MAP  = {"small": 10, "medium": 30, "large": 80}
# 【方向映射表】：將前後左右的移動方向，對應到夾娃娃機內部爪子的二維數學座標軸（X 軸與 Y 軸）。
DIRECTION_MAP = {"forward": "+Y", "backward": "-Y", "left": "-X", "right": "+X"}
# 【日誌基本設定】：配置後端終端機（小黑窗）列印訊息的規則。
# level=logging.INFO 代表只印出一般重要資訊、警告或錯誤；format 則規範了每條日誌都必須包含時間、等級與訊息。
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
# 【日誌物件宣告】：初始化目前這個檔案的 logger 物件，後續程式呼叫 `logger.info("...")` 就會依上方格式印出狀態。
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
#  全域模型（在 lifespan 裡載入）、初始化
# ──────────────────────────────────────────

model_state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """啟動時載入模型，關閉時釋放"""
    logger.info(f"載入模型: {CKPT_DIR}")
    t0 = time.perf_counter()

    device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")                # 1. 偵測有沒有顯示卡 (GPU) 可以加速，沒有就用 CPU
    tokenizer = AutoTokenizer.from_pretrained(str(CKPT_DIR))                                # 2. 載入文字斷詞器 (Tokenizer)，負責把人類文字轉成數字
    model     = CommandClassifier(str(CKPT_DIR)).to(device)                                 # 3. 初始化 AI 分類器模型結構，並搬移到指定的運算裝置 (GPU/CPU)
    model.classifier.load_state_dict(                                                       #------------------------------------------
        torch.load(CKPT_DIR / "classifier.pt", map_location=device, weights_only=True)      # 4. 載入訓練好的大腦權重檔案 (classifier.pt)
    )                                                                                       #------------------------------------------
    model.eval() #[cite: 5]                                                                 # 5. 將模型切換至「評估/推論模式」（關閉 Dropout，確保預測結果穩定）

    # ──────────────────────────────────────────────────────────
    # 🚀 這裡加入：在背景啟動你的獨立 .py 程式
    # ──────────────────────────────────────────────────────────
    #(取消註解)logger.info("正在啟動背景常駐程式...")
    
    #(取消註解)bg_process = subprocess.Popen(["python", "my_background_script.py"])          # 假設檔名叫做 my_background_script.py

    model_state["model"]     = model                                                        #------------------------------------------
    model_state["tokenizer"] = tokenizer                                                    #6. 把初始化完的資源通通存入「全域字典」model_state 裡，讓後續的 API 接口隨時取用
    model_state["device"]    = device                                                       
    model_state["background_process"] = bg_process

    logger.info(f"模型載入完成（{time.perf_counter()-t0:.2f}s）| 裝置: {device}")
    yield                                                                                   # 🚀 【分界點】到這裡初始化正式結束！接著 API 開始對外開放提供服務
    logger.info("關閉 API server")#[cite: 6]
    #(取消註解)
    #if "background_process" in model_state:
    #        logger.info("偵測到運作中的背景程式，正在進行安全強制關閉...")
    #        model_state["background_process"].terminate()  # 發送關閉訊號給背景程式
    #        model_state["background_process"].wait()       # 等待它完全釋放資源結束
    #        logger.info("背景常駐程式已成功關閉。")
    #(取消註解)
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