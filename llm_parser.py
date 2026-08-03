# llm_parser.py - JSON parser with streaming support

import json
import ollama
from config import (
    LLM_MODEL,
    LLM_MAX_TOKENS,
    DIRECTIONS,
    ACTIONS,
    DISTANCE_MIN,
    DISTANCE_MAX,
    LLM_MODEL_BAK,
)

OLLAMA_TEMPERATURE = 0.5

SYSTEM_PROMPT = """You are a STRICT JSON parser for a claw machine control system.
Convert Chinese voice commands to JSON with EXACTLY these fields:
- direction: must be ONE of [forward, backward, left, right, up, down]
- distance: integer between {DISTANCE_MIN} and {DISTANCE_MAX} in mm (default 10)
- action: must be ONE of [grab, release, move]

RULES:
- Output ONLY raw JSON. NO markdown. NO backticks. NO extra text.
- Use 'move' as default action if only direction is mentioned
- 'grab' = 夾/抓/捏/夾取, 'release' = 放開/鬆手/放掉/釋放, 'move' = 移動/前進/往某處
- Distance: 一點/一下 = 10, 一些 = 20, 很多/很遠 = 50, 具體數字直接用

Examples:
往右移動十毫米  -> {{"direction": "right",    "distance": 10, "action": "move"}}
往左移動二十    -> {{"direction": "left",     "distance": 20, "action": "move"}}
往前一點然後夾  -> {{"direction": "forward",  "distance": 10, "action": "grab"}}
往後退五十      -> {{"direction": "backward", "distance": 50, "action": "move"}}
往上移動        -> {{"direction": "up",       "distance": 10, "action": "move"}}
直接夾          -> {{"direction": "forward",  "distance": 0,  "action": "grab"}}
放開            -> {{"direction": "forward",  "distance": 0,  "action": "release"}}
""".format(DISTANCE_MIN=DISTANCE_MIN, DISTANCE_MAX=DISTANCE_MAX)


def build_messages(transcript: str) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": transcript},
    ]


def parse_to_json(transcript: str) -> dict | None:
    """一次性解析（用於完整語音段落）"""
    messages = build_messages(transcript)
    try:
        response = ollama.chat(
            model=LLM_MODEL,
            messages=messages,
            format="json",
            think=False,
            options={
                "num_predict": LLM_MAX_TOKENS,
                "temperature": OLLAMA_TEMPERATURE,
            },
        )
        raw_text = response["message"]["content"].strip()
        return _parse_raw(raw_text)
    except Exception as e:
        print(f"[LLM Parser] 主模型 {LLM_MODEL} 錯誤: {e}，嘗試備用模型 {LLM_MODEL_BAK}")
        return _parse_with_fallback(transcript)


def parse_partial(transcript: str) -> dict | None:
    """增量解析（用於 streaming 模式，輸入可能不完整）"""
    messages = build_messages(transcript)
    try:
        response = ollama.chat(
            model=LLM_MODEL,
            messages=messages,
            format="json",
            think=False,
            options={
                "num_predict": LLM_MAX_TOKENS,
                "temperature": 0.3,  # 降低溫度讓輸出更穩定（不完整輸入容易出現幻覺）
            },
        )
        raw_text = response["message"]["content"].strip()
        return _parse_raw(raw_text)
    except Exception:
        return _parse_with_fallback(transcript)


# ──────────────────────────────────────────
#  內部輔助函數
# ──────────────────────────────────────────

def _parse_raw(raw_text: str) -> dict | None:
    """解析 raw JSON text，清除可能的 markdown 格式"""
    try:
        if raw_text.startswith("```"):
            lines    = raw_text.split("\n")
            raw_text = "\n".join(
                l.replace("```json", "").replace("```", "").strip()
                for l in lines
            )
        raw_text = raw_text.strip()
        data     = json.loads(raw_text)
        return _validate(data)
    except json.JSONDecodeError as e:
        print(f"[LLM Parser] JSON 解析錯誤: {e}, raw: {raw_text!r}")
        return None


def _parse_with_fallback(transcript: str) -> dict | None:
    """主模型失敗時使用備用模型"""
    messages = build_messages(transcript)
    try:
        response = ollama.chat(
            model=LLM_MODEL_BAK,
            messages=messages,
            format="json",
            think=False,
            options={
                "num_predict": LLM_MAX_TOKENS,
                "temperature": OLLAMA_TEMPERATURE,
            },
        )
        raw_text = response["message"]["content"].strip()
        return _parse_raw(raw_text)
    except Exception as e2:
        print(f"[LLM Parser] 備用模型也失敗: {e2}")
        return None


def _validate(data: dict) -> dict | None:
    """驗證 JSON 欄位型別與值範圍"""
    required = {"direction", "distance", "action"}
    if not required.issubset(set(data.keys())):
        print(f"[LLM Parser] 缺少欄位: 需要 {required}，得到 {set(data.keys())}")
        return None

    if data["direction"] not in DIRECTIONS:
        print(f"[LLM Parser] 無效方向: {data['direction']}")
        return None

    if data["action"] not in ACTIONS + ["move"]:
        print(f"[LLM Parser] 無效動作: {data['action']}")
        return None

    # distance 超出範圍時自動夾回合法值，不讓整個指令失效
    distance = int(data["distance"])
    if not (DISTANCE_MIN <= distance <= DISTANCE_MAX):
        print(f"[LLM Parser] distance 超出範圍: {distance}，已自動修正")
        distance = max(DISTANCE_MIN, min(distance, DISTANCE_MAX))

    data["distance"] = distance
    return data