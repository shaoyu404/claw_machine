# ============================================================
# config.py - Unified configuration for claw_machine project
# ============================================================

# --- Model Settings ---
# ASR 建議換 NVIDIA Nemotron Speech Streaming（小參數 + streaming 支援）
# 目前仍用 faster-whisper，可後續替換為 nemo-speech
ASR_MODEL_SIZE = "base"               # "tiny" | "base" | "small" | "medium" | "large-v3"
ASR_DEVICE = "auto"                   # "cpu" | "cuda" | "auto"
ASR_COMPUTE_TYPE = "int8"             # "int8" | "int8_float16" | "float16" | "default"
ASR_LANG = "zh"           
ASR_ENGINE = "sensevoice"       # 改回 "whisper" 就切回原本的 faster-whisper
SENSEVOICE_DEVICE = "cuda:0"             # Source language: "zh" or None for auto-detect

# LLM 模型選擇（三個可用選項）：
#   qwen3.6:27b  → 17GB，平衡型
#   qwen3:8b     → 5GB，小模型高速推理
#   qwen3.6:35b  → 24GB，原模型（預設）
LLM_MODEL = "qwen3.6:27b"            # 預設換成 27b（17GB vs 原 24GB）
LLM_MODEL_BAK = "qwen3:8b"           # 備用小模型（5GB）
LLM_HOST = "http://127.0.0.1:11434"  # Ollama API endpoint
LLM_TEMPERATURE = 0.0                 # Deterministic output
LLM_MAX_TOKENS = 128                  # Max tokens for JSON output

# --- TCP / Hardware Settings ---
TCP_HOST = "127.0.0.1"               # 測試用 mock server；換真實手臂時改這裡
TCP_PORT = 9999                       #  等對方確認真實 Port
TCP_TIMEOUT = 5.0                     # Socket timeout (seconds)

# --- Gradio UI Settings ---
GRADIO_SERVER_HOST = "0.0.0.0"
GRADIO_SERVER_PORT = 7860

# --- Direction & Action ---
DIRECTIONS = ["forward", "backward", "left", "right", "up", "down"]
ACTIONS    = ["grab", "release"]      # 從 DIRECTIONS 分離出來

# --- Distance Settings（取代舊的 DURATION）---
DISTANCE_MIN = 1      # mm，最小移動距離
DISTANCE_MAX = 500    # mm，最大移動距離  等Charlie確認實際行程範圍