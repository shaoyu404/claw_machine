# app.py - Main entry point
# 整合 ASR（faster-whisper）、指令解析（mmBERT）、EPSON TCP、Gradio UI
# 音訊輸入：瀏覽器麥克風（串流 + VAD 自動斷句，不需按停止鍵）

import logging
import json
import os
import time

import numpy as np
import gradio as gr
from faster_whisper import WhisperModel

import config
from bert_parser import parse_to_json
from tcp_adapter import TcpAdapter

# funasr（SenseVoice）為選用依賴，沒裝也不影響 faster-whisper 路徑
try:
    from funasr import AutoModel as FunASRAutoModel
    from funasr.utils.postprocess_utils import rich_transcription_postprocess
    _FUNASR_AVAILABLE = True
except ImportError:
    _FUNASR_AVAILABLE = False

# ──────────────────────────────────────────
#  Logging
# ──────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("claw_machine")


# ──────────────────────────────────────────
#  可調參數（可在 config.py 覆寫，沒設就用預設值）
# ──────────────────────────────────────────
STREAM_EVERY    = getattr(config, "STREAM_EVERY", 0.5)      # 每隔幾秒收一個 chunk
SILENCE_CHUNKS  = getattr(config, "SILENCE_CHUNKS", 2)      # 連續幾個靜音 chunk 視為講完
MIN_SPEECH_SEC  = getattr(config, "MIN_SPEECH_SEC", 0.4)    # 短於此長度不送辨識
MAX_SPEECH_SEC  = getattr(config, "MAX_SPEECH_SEC", 10.0)   # 超過此長度強制送出（防卡死）
VAD_THRESHOLD   = getattr(config, "VAD_THRESHOLD", 0.02)    # 能量式 VAD 的 RMS 門檻
USE_SILERO      = getattr(config, "USE_SILERO", True)       # 有裝 silero-vad 就優先用

# ASR 引擎切換："whisper"（預設，faster-whisper）或 "sensevoice"（FunASR SenseVoice-Small）
ASR_ENGINE       = getattr(config, "ASR_ENGINE", "whisper").lower()
SENSEVOICE_DEVICE = getattr(config, "SENSEVOICE_DEVICE", "cuda:0")

SAMPLE_RATE = 16000


# ──────────────────────────────────────────
#  Global State
# ──────────────────────────────────────────
asr_model     = None
asr_engine    = ASR_ENGINE    # 實際生效的引擎（若 sensevoice 載入失敗會退回 whisper）
vad_model     = None          # None 代表退回能量式 VAD
tcp_adapter   = TcpAdapter()
latest_json   = None
latest_text   = ""
latest_status = "Standby — 直接說話即可"


# ──────────────────────────────────────────
#  初始化
# ──────────────────────────────────────────

def init_asr():
    """依 config.ASR_ENGINE 載入對應的 ASR 模型"""
    global asr_engine

    if ASR_ENGINE == "sensevoice":
        if not _FUNASR_AVAILABLE:
            logger.warning("ASR_ENGINE=sensevoice 但未安裝 funasr，改用 faster-whisper")
            logger.warning("安裝方式: pip install funasr")
            asr_engine = "whisper"
            _init_asr_whisper()
            return

        ok = _init_asr_sensevoice()
        if not ok:
            logger.warning("SenseVoice 載入失敗，改用 faster-whisper 備援")
            asr_engine = "whisper"
            _init_asr_whisper()
        return

    asr_engine = "whisper"
    _init_asr_whisper()


def _init_asr_whisper():
    """載入 faster-whisper 模型"""
    global asr_model
    logger.info(
        f"載入 ASR 模型 (faster-whisper): {config.ASR_MODEL_SIZE} / "
        f"{config.ASR_DEVICE} / {config.ASR_COMPUTE_TYPE}"
    )
    try:
        asr_model = WhisperModel(
            config.ASR_MODEL_SIZE,
            device=config.ASR_DEVICE,
            compute_type=config.ASR_COMPUTE_TYPE,
        )
        logger.info("faster-whisper 載入成功")
    except Exception as e:
        logger.warning(f"faster-whisper 載入失敗: {e}")
        asr_model = None


def _init_asr_sensevoice():
    """
    載入 SenseVoice-Small（FunASR）。成功回傳 True，失敗回傳 False

    走 HuggingFace hub：這台機器對 hf-mirror.com 的連線實測比 ModelScope 穩定快速。
    注意 repo ID 是 FunAudioLLM/SenseVoiceSmall（HF 命名），
    不是 iic/SenseVoiceSmall（那是 ModelScope 的命名）。
    """
    global asr_model
    logger.info(f"載入 ASR 模型 (SenseVoice-Small, HuggingFace): device={SENSEVOICE_DEVICE}")
    try:
        asr_model = FunASRAutoModel(
            model="FunAudioLLM/SenseVoiceSmall",
            hub="hf",
            device=SENSEVOICE_DEVICE,
            disable_update=True,
        )
        logger.info("SenseVoice-Small 載入成功")
        return True
    except Exception as e:
        logger.warning(f"SenseVoice-Small 載入失敗: {e}")
        asr_model = None
        return False


def init_vad():
    """
    載入 VAD。優先用 silero-vad（較準），沒裝就退回能量式 VAD。
    能量式 VAD 不需任何額外套件，對安靜環境 + 指向性麥克風已經夠用。
    """
    global vad_model

    if not USE_SILERO:
        logger.info("VAD: 使用能量式（設定停用 silero）")
        vad_model = None
        return

    try:
        from silero_vad import load_silero_vad
        vad_model = load_silero_vad()
        logger.info("VAD: 使用 silero-vad")
    except Exception as e:
        logger.info(f"VAD: 未載入 silero-vad（{e}），改用能量式 VAD")
        vad_model = None


# ──────────────────────────────────────────
#  音訊工具
# ──────────────────────────────────────────

def _to_mono_16k(sr, y):
    """轉單聲道 float32 並重採樣到 16kHz。不做音量正規化（VAD 需要原始音量資訊）"""
    if y.ndim > 1:
        y = y.mean(axis=1)

    y = y.astype(np.float32)

    # int16 → float32 [-1, 1]
    if np.max(np.abs(y)) > 1.5:
        y = y / 32768.0

    if sr != SAMPLE_RATE:
        from scipy.signal import resample
        y = resample(y, int(len(y) * SAMPLE_RATE / sr)).astype(np.float32)

    return y


def _rms(y):
    if len(y) == 0:
        return 0.0
    return float(np.sqrt(np.mean(y ** 2)))


def _has_speech(y):
    """判斷這段音訊裡有沒有人聲"""
    if vad_model is not None:
        try:
            from silero_vad import get_speech_timestamps
            vad_model.reset_states()
            ts = get_speech_timestamps(y, vad_model, sampling_rate=SAMPLE_RATE)
            return len(ts) > 0
        except Exception as e:
            logger.debug(f"silero VAD 失敗，改用能量判斷: {e}")

    return _rms(y) > VAD_THRESHOLD


def _normalize(y):
    """送進 ASR 前才做音量正規化"""
    peak = np.max(np.abs(y)) if len(y) else 0.0
    if peak > 0:
        y = y / peak
    return y.astype(np.float32)


# ──────────────────────────────────────────
#  ASR 統一介面（依 asr_engine 分流）
# ──────────────────────────────────────────

def _transcribe(source):
    """
    source 可以是 numpy 陣列（16kHz 單聲道 float32）或音訊檔案路徑。
    回傳辨識出的文字（已去除頭尾空白）。
    """
    if asr_engine == "sensevoice":
        return _transcribe_sensevoice(source)
    return _transcribe_whisper(source)


def _transcribe_whisper(source):
    segments, _ = asr_model.transcribe(
        source,
        language=config.ASR_LANG,
        beam_size=1,                       # 短指令用 greedy，省掉束搜索開銷
        vad_filter=False,                  # 外層已經做過 VAD 斷句，這裡不重複做
        condition_on_previous_text=False,
    )
    return "".join(seg.text for seg in segments).strip()


def _transcribe_sensevoice(source):
    result = asr_model.generate(
        input=source,
        language="zh",       # 鎖定中文，跳過語言自動偵測
        use_itn=True,        # 數字/標點反正規化，例如「三」→「3」
        batch_size_s=60,
    )
    raw = result[0]["text"]
    return rich_transcription_postprocess(raw).strip()


# ──────────────────────────────────────────
#  核心管線：ASR → 指令解析 → TCP
# ──────────────────────────────────────────

def _run_pipeline(source, label=""):
    """
    source 可以是 numpy 陣列（16kHz 單聲道）或音訊檔案路徑。
    回傳 (status_text, json_text)
    """
    global latest_json, latest_text, latest_status

    if asr_model is None:
        latest_status = "⚠️ ASR 模型未載入"
        return latest_status, _get_json_text()

    prefix   = f"{label}\n" if label else ""
    asr_time = 0.0
    llm_time = 0.0
    t_total  = time.perf_counter()

    try:
        # ── ASR ──
        t_asr    = time.perf_counter()
        text     = _transcribe(source)
        asr_time = time.perf_counter() - t_asr
        logger.info(f"⏱️  ASR[{asr_engine}]: {asr_time:.3f}s | {text!r}")

        if not text:
            latest_status = f"{prefix}⚠️ 沒聽清楚，請再說一次"
            return latest_status, _get_json_text()

        latest_text   = text
        latest_status = f"{prefix}🗣️ 聽到: {text}"

        # ── 指令解析（mmBERT）──
        t_llm    = time.perf_counter()
        result   = parse_to_json(text)
        llm_time = time.perf_counter() - t_llm
        logger.info(f"⏱️  LLM: {llm_time:.3f}s | {result}")

        if not result:
            latest_json    = None
            latest_status += "\n❌ 語意解析失敗"
            return latest_status, _get_json_text()

        latest_json    = result
        latest_status += "\n✅ 指令解析成功"

        # ── TCP ──
        if not tcp_adapter.connected:
            try:
                tcp_adapter.connect()          # 斷線時嘗試重連一次
            except Exception as e:
                logger.debug(f"TCP 重連失敗: {e}")

        if tcp_adapter.connected:
            t_tcp    = time.perf_counter()
            success  = tcp_adapter.send(result)
            tcp_time = time.perf_counter() - t_tcp
            logger.info(f"⏱️  TCP: {tcp_time:.3f}s")
            latest_status += "\n📡 已傳送至機器手臂" if success else "\n❌ 傳送失敗"
        else:
            latest_status += "\n⚠️ 未連線至機器手臂"

    except Exception as e:
        logger.error(f"處理錯誤: {e}", exc_info=True)
        latest_status = f"{prefix}❌ 錯誤: {e}"

    finally:
        total_time = time.perf_counter() - t_total
        logger.info("=" * 40)
        logger.info(f"⏱️  總耗時: {total_time:.3f}s")
        logger.info("=" * 40)
        latest_status += (
            f"\n\n⏱️ ASR: {asr_time:.2f}s | LLM: {llm_time:.2f}s | 總計: {total_time:.2f}s"
        )

    return latest_status, _get_json_text()


# ──────────────────────────────────────────
#  串流麥克風：VAD 自動斷句
# ──────────────────────────────────────────

def _new_state():
    return {
        "buffer":  np.zeros(0, dtype=np.float32),
        "silence": 0,
        "spoke":   False,
    }


def on_chunk(chunk, state):
    """
    每 STREAM_EVERY 秒被呼叫一次，chunk = (sample_rate, np.ndarray)
    偵測到「講過話 + 連續靜音」就自動送出辨識。
    """
    if state is None:
        state = _new_state()

    if chunk is None:
        return latest_status, _get_json_text(), "等待語音...", state

    try:
        sr, y = chunk
        y = _to_mono_16k(sr, y)
    except Exception as e:
        logger.debug(f"chunk 解析失敗: {e}")
        return latest_status, _get_json_text(), "等待語音...", state

    level    = _rms(y)
    speaking = _has_speech(y)

    # 一律先進 buffer，避免頭尾被切掉
    state["buffer"] = np.concatenate([state["buffer"], y])
    buf_sec = len(state["buffer"]) / SAMPLE_RATE

    if speaking:
        state["silence"] = 0
        state["spoke"]   = True
        mic_msg = f"🎤 聆聽中... ({buf_sec:.1f}s, level {level:.3f})"

        # 超長保護：講太久強制送出
        if buf_sec >= MAX_SPEECH_SEC:
            audio = _normalize(state["buffer"])
            state = _new_state()
            status, js = _run_pipeline(audio)
            return status, js, "⏱️ 語音過長，已送出辨識", state

        return latest_status, _get_json_text(), mic_msg, state

    # ── 靜音 ──
    if not state["spoke"]:
        # 還沒開口，buffer 不要無限長大，只留最後一小段當前置緩衝
        keep = int(SAMPLE_RATE * STREAM_EVERY)
        state["buffer"] = state["buffer"][-keep:]
        return latest_status, _get_json_text(), f"等待語音... (level {level:.3f})", state

    state["silence"] += 1

    if state["silence"] < SILENCE_CHUNKS:
        return latest_status, _get_json_text(), "…", state

    # 判定講完了
    audio = state["buffer"]
    state = _new_state()

    if len(audio) / SAMPLE_RATE < MIN_SPEECH_SEC:
        return latest_status, _get_json_text(), "（太短，忽略）", state

    status, js = _run_pipeline(_normalize(audio))
    return status, js, "✅ 已辨識，可以繼續說話", state


def on_stream_end(state):
    """使用者關掉麥克風時清空狀態"""
    return "麥克風已關閉", _new_state()


# ──────────────────────────────────────────
#  檔案上傳
# ──────────────────────────────────────────

def process_file_upload(file):
    if file is None:
        return latest_status, _get_json_text()

    file_path = file.name if hasattr(file, "name") else file
    file_name = os.path.basename(file_path)
    logger.info(f"上傳音訊檔案: {file_name}")

    # faster-whisper 直接吃檔案路徑，由 ffmpeg 解碼
    return _run_pipeline(file_path, label=f"📂 {file_name}")


# ──────────────────────────────────────────
#  UI 輔助
# ──────────────────────────────────────────

def _get_json_text():
    if latest_json:
        return json.dumps(latest_json, ensure_ascii=False, indent=2)
    return "等待辨識..."


# ──────────────────────────────────────────
#  Gradio UI
# ──────────────────────────────────────────

def create_ui():
    with gr.Blocks(title="聲控夾娃娃機控制系統") as app:
        gr.Markdown("# 🎮 聲控夾娃娃機控制系統")
        gr.Markdown("---")

        with gr.Row():
            # ── 左欄：輸出結果 ──
            with gr.Column(scale=2):
                status_text = gr.Textbox(
                    label="系統狀態",
                    value=latest_status,
                    lines=8,
                    interactive=False,
                )
                json_text = gr.Textbox(
                    label="AI 輸出 JSON",
                    value="等待辨識...",
                    lines=6,
                    interactive=False,
                )

            # ── 右欄：操作說明 ──
            with gr.Column(scale=1):
                gr.Markdown("### 操作說明")
                gr.Markdown(
                    "- 按一次 🔴 開啟麥克風後**保持開著**\n"
                    "- 直接說指令，**停頓約 1 秒就自動辨識**\n"
                    "- 不需要按停止鍵，可以連續下指令\n"
                    "- 或用「📂 上傳檔案」離線測試"
                )
                asr_desc = (
                    f"SenseVoice-Small ({SENSEVOICE_DEVICE})"
                    if asr_engine == "sensevoice"
                    else f"{config.ASR_MODEL_SIZE} ({config.ASR_DEVICE})"
                )
                gr.Markdown(
                    f"**連線**: `{tcp_adapter.host}:{tcp_adapter.port}`\n\n"
                    f"**ASR**: `{asr_desc}`\n\n"
                    f"**VAD**: `{'silero' if vad_model is not None else 'energy'}`"
                )

        # ── 音訊輸入區 ──
        gr.Markdown("---")
        with gr.Tabs():

            # Tab 1：串流麥克風
            with gr.TabItem("🎙️ 麥克風（自動斷句）"):
                gr.Markdown("開啟後持續聆聽，**講完停頓一下就自動送出**")
                mic_audio = gr.Audio(
                    label="點 🔴 開啟麥克風後直接說話",
                    sources=["microphone"],
                    type="numpy",
                    streaming=True,
                )
                mic_status = gr.Textbox(
                    label="即時狀態",
                    value="等待語音...",
                    lines=1,
                    interactive=False,
                )
                vad_state = gr.State(None)

            # Tab 2：上傳檔案
            with gr.TabItem("📂 上傳音訊檔案"):
                gr.Markdown("支援 wav / mp3 / m4a / flac，上傳後點「辨識」")
                file_input      = gr.File(label="上傳音訊檔案", type="filepath")
                file_submit_btn = gr.Button("📂 開始辨識", variant="primary")

        # ── 事件綁定 ──
        mic_audio.stream(
            fn=on_chunk,
            inputs=[mic_audio, vad_state],
            outputs=[status_text, json_text, mic_status, vad_state],
            stream_every=STREAM_EVERY,
            show_progress="hidden",
        )
        mic_audio.stop_recording(
            fn=on_stream_end,
            inputs=[vad_state],
            outputs=[mic_status, vad_state],
        )

        file_submit_btn.click(
            fn=process_file_upload,
            inputs=[file_input],
            outputs=[status_text, json_text],
        )

    return app


# ──────────────────────────────────────────
#  Entry Point
# ──────────────────────────────────────────

def main():
    logger.info("=" * 60)
    logger.info("聲控夾娃娃機控制系統啟動")
    logger.info("=" * 60)

    init_asr()
    init_vad()

    if tcp_adapter.connect():
        logger.info("已連線至手臂 TCP server")
    else:
        logger.warning("無法連線至手臂，送出指令時會再重試")
        tcp_adapter.connected = False

    app = create_ui()
    logger.info(f"Gradio UI: http://{config.GRADIO_SERVER_HOST}:{config.GRADIO_SERVER_PORT}")
    app.launch(
        server_name=config.GRADIO_SERVER_HOST,
        server_port=config.GRADIO_SERVER_PORT,
        share=False,
        theme=gr.themes.Soft(),
    )


if __name__ == "__main__":
    main()