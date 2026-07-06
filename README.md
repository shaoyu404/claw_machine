# 🎮 Claw Machine Voice Control System

**聲控夾娃娃機控制系統** — 用嘴巴控制機器手臂，夾娃娃不再是手動時代。

![Gradio UI](https://img.shields.io/badge/UI-Gradio-brightgreen)
![ASR](https://img.shields.io/badge/ASR-faster--whisper-orange)
![LLM](https://img.shields.io/badge/LLM-Ollama+-informational)
![Model](https://img.shields.io/badge/Classifier-mmBERT-blue)

## 🌟 Features

- 🎙️ **語音指令控制** — 瀏覽器麥克風錄音，自動轉語音辨識
- 🗣️ **語音檔案上傳** — 支援 wav / mp3 / m4a / flac 後處理
- 🧠 **雙模式語意解析** — mmBERT 分類器（快速）或 LLM（靈活）
- 🦾 **EPSON 機器手臂控制** — TCP 傳輸 EPSON RC+ 7.0 遠端協定
- 🎛️ **Gradio Web UI** — 瀏覽器操作，零安裝客戶端

## 📐 Architecture

```
[麥克風 / 音訊檔案]
       ↓
  faster-whisper (ASR)
       ↓
    辨識文字
       ↓
┌──────────────┐
│  mmBERT 分類器 │  ← 15 類即時分類（推薦，< 50ms）
│  或 Ollama LLM │  ← 語意解析（靈活，需 Ollama）
└──────────────┘
       ↓
   JSON 指令
       ↓
  TCP → EPSON RC+ 7.0
       ↓
   機器手臂動作
```

## 🚀 Quick Start

### 1. 安裝依賴

```bash
cd claw_machine
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. 準備模型

**ASR 模型** — 首次運行自動下載 (faster-whisper)

```
# config.py 中設定：
ASR_MODEL_SIZE = "base"   # tiny / base / small / medium / large-v3
```

**mmBERT 分類器** — checkpoints/best_model 需自行訓練或放入

```bash
# 或下載預訓練 base 模型
# (需要訓練好的 checkpoints)
```

**LLM (備用)** — 需要 Ollama

```bash
# 安裝 Ollama 後載入模型
ollama pull qwen3.6:27b
```

### 3. 啟動 Mock 手臂伺服器（測試用）

```bash
python mock_arm_server.py
```

### 4. 啟動系統

```bash
python app.py
```

Gradio UI 會在 `http://localhost:7860` 啟動。

## ⚙️ Configuration

所有設定在 `config.py`：

| 設定 | 說明 | 預設值 |
|------|------|--------|
| `ASR_MODEL_SIZE` | Whisper 模型大小 | `"base"` |
| `ASR_DEVICE` | 運算裝置 | `"auto"` |
| `ASR_LANG` | 辨識語言 | `"zh"` |
| `LLM_MODEL` | Ollama 模型 | `"qwen3.6:27b"` |
| `TCP_HOST` | 手臂 IP | `"127.0.0.1"` |
| `TCP_PORT` | 手臂 Port | `9999` |
| `GRADIO_SERVER_PORT` | UI Port | `7860` |

## 📋 15 類指令分類

| 類別 | 範例指令 | 移動距離 |
|------|----------|----------|
| `forward_small` | 往前一點 | 10mm |
| `forward_medium` | 往前移動 | 30mm |
| `forward_large` | 往前很多 | 80mm |
| `backward_small` | 往後一點 | 10mm |
| `backward_medium` | 往後移動 | 30mm |
| `backward_large` | 往後很多 | 80mm |
| `left_small` | 往左一點 | 10mm |
| `left_medium` | 往左移動 | 30mm |
| `left_large` | 往左很多 | 80mm |
| `right_small` | 往右一點 | 10mm |
| `right_medium` | 往右移動 | 30mm |
| `right_large` | 往右很多 | 80mm |
| `grab` | 夾起來 / 抓 | - |
| `release` | 放開 / 鬆手 | - |
| `none` | 你好嗎 / 謝謝 | 無動作 |

## 📁 Project Structure

```
claw_machine/
├── app.py              # 主程式，Gradio UI
├── config.py           # 設定檔
├── bert_parser.py      # mmBERT 15類分類器
├── llm_parser.py       # Ollama LLM 語意解析（備用）
├── tcp_adapter.py      # EPSON TCP 協定封裝
├── zero_shot.py        # 零樣本測試腳本
├── mock_arm_server.py  # EPSON 模擬伺服器
├── requirements.txt    # Python 依賴
├── checkpoints/        # 訓練好的分類器模型
│   ├── best_model/
│   └── final_model/
├── models/             # 預訓練 mmBERT base
│   └── mmbert-base/
└── README.md
```

## 🧪 Testing

```bash
# mmBERT 分類器測試
python bert_parser.py

# zero-shot 測試
python zero_shot.py
```

## ⚡ Performance

- **mmBERT**: < 50ms 推論（CPU），即時分類
- **LLM**: ~1-3s 推理（依賴 Ollama 模型大小）
- **ASR**: ~1-5s 語音辨識（取決於語音長度）

## 🛠️ Hardware Integration

實際連接 EPSON 機器手臂時，只需修改 `config.py`：

```python
TCP_HOST = "192.168.1.100"   # EPSON 控制器的實際 IP
TCP_PORT = 9999               # EPSON RC+ 遠端 Port
```

並確認防火牆允許 TCP 連線。

## 📝 License

Private Project — Peter

## 🤝 Contributing

This is a personal project. Feel free to fork and experiment!

---

Built with ❤️ using faster-whisper, mmBERT, Ollama, Gradio & EPSON RC+
