# app.py - Main entry point
# 整合 ASR（faster-whisper）、LLM（Qwen）、EPSON TCP、Gradio UI
# 音訊輸入：瀏覽器麥克風（不需要 SPARK 接麥克風）

import logging
import json
import time

import numpy as np
import gradio as gr
from faster_whisper import WhisperModel

import config
from bert_parser import parse_to_json
from tcp_adapter import TcpAdapter

# ──────────────────────────────────────────
#  Logging
# ──────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("claw_machine")

# ──────────────────────────────────────────
#  Global State
# ──────────────────────────────────────────
asr_model     = None
tcp_adapter   = TcpAdapter()
latest_json   = None
latest_text   = ""
latest_status = "Standby — 請按錄音鍵說話"


# ──────────────────────────────────────────
#  ASR 初始化
# ──────────────────────────────────────────

def init_asr():
    """載入 Whisper 模型"""
    global asr_model
    logger.info(f"載入 ASR 模型: {config.ASR_MODEL_SIZE} / {config.ASR_DEVICE} / {config.ASR_COMPUTE_TYPE}")
    try:
        asr_model = WhisperModel(
            config.ASR_MODEL_SIZE,
            device=config.ASR_DEVICE,
            compute_type=config.ASR_COMPUTE_TYPE,
        )
        logger.info("ASR 模型載入成功")
    except Exception as e:
        logger.warning(f"ASR 模型載入失敗: {e}")
        asr_model = None


# ──────────────────────────────────────────
#  音訊處理（瀏覽器麥克風 + 檔案上傳共用）
# ──────────────────────────────────────────

def process_audio(audio_data):
    """
    處理音訊輸入（瀏覽器麥克風或檔案上傳）
    Gradio Audio type="numpy" 回傳 (sample_rate, numpy_array)
    """
    global latest_json, latest_text, latest_status

    if audio_data is None:
        return latest_status, _get_json_text()

    if asr_model is None:
        latest_status = "⚠️ ASR 模型未載入"
        return latest_status, _get_json_text()

    sr, y = audio_data

    # 轉單聲道 + float32
    if y.ndim > 1:
        y = y.mean(axis=1)
    y = y.astype(np.float32)

    # 音量正規化
    peak = np.max(np.abs(y))
    if peak > 0:
        y = y / peak

    # 重採樣到 16kHz（Whisper 期望格式）
    if sr != 16000:
        from scipy.signal import resample
        y  = resample(y, int(len(y) * 16000 / sr))
        sr = 16000

    latest_status = "⏳ 辨識中..."
    t_total = time.perf_counter()

    try:
        # ── ASR ──
        t_asr = time.perf_counter()
        segments, _ = asr_model.transcribe(
            y,
            language=config.ASR_LANG,
            beam_size=5,
            vad_filter=True,
        )
        text     = "".join(seg.text for seg in segments).strip()
        asr_time = time.perf_counter() - t_asr
        logger.info(f"⏱️  ASR: {asr_time:.3f}s | {text!r}")

        if not text:
            latest_status = "⚠️ 沒聽清楚，請再錄一次"
            return latest_status, _get_json_text()

        latest_text   = text
        latest_status = f"🗣️ 聽到: {text}"

        # ── LLM ──
        t_llm    = time.perf_counter()
        result   = parse_to_json(text)
        llm_time = time.perf_counter() - t_llm
        logger.info(f"⏱️  LLM: {llm_time:.3f}s | {result}")

        if result:
            latest_json    = result
            latest_status += "\n✅ 指令解析成功"

            # ── TCP ──
            if tcp_adapter.connected:
                t_tcp     = time.perf_counter()
                success   = tcp_adapter.send(result)
                tcp_time  = time.perf_counter() - t_tcp
                logger.info(f"⏱️  TCP: {tcp_time:.3f}s")
                latest_status += "\n📡 已傳送至機器手臂" if success else "\n❌ 傳送失敗"
            else:
                latest_status += "\n⚠️ 未連線至機器手臂"
        else:
            latest_json    = None
            latest_status += "\n❌ 語意解析失敗"

    except Exception as e:
        logger.error(f"音訊處理錯誤: {e}")
        latest_status = f"❌ 錯誤: {e}"

    finally:
        total_time = time.perf_counter() - t_total
        logger.info("=" * 40)
        logger.info(f"⏱️  總耗時: {total_time:.3f}s")
        logger.info("=" * 40)
        latest_status += f"\n\n⏱️ ASR: {asr_time:.2f}s | LLM: {llm_time:.2f}s | 總計: {total_time:.2f}s"

    return latest_status, _get_json_text()


def process_file_upload(file):
    """處理音訊檔案上傳（wav/mp3/m4a/flac）"""
    global latest_json, latest_text, latest_status

    if file is None:
        return latest_status, _get_json_text()

    if asr_model is None:
        latest_status = "⚠️ ASR 模型未載入"
        return latest_status, _get_json_text()

    import os
    file_path = file.name if hasattr(file, 'name') else file
    file_name = os.path.basename(file_path)
    logger.info(f"上傳音訊檔案: {file_name}")
    latest_status = f"📂 {file_name}\n⏳ 辨識中..."

    t_total = time.perf_counter()
    asr_time = llm_time = 0.0

    try:
        # faster-whisper 直接接受檔案路徑，ffmpeg 處理解碼
        t_asr = time.perf_counter()
        segments, _ = asr_model.transcribe(
            file_path,
            language=config.ASR_LANG,
            beam_size=5,
            vad_filter=True,
        )
        text     = "".join(seg.text for seg in segments).strip()
        asr_time = time.perf_counter() - t_asr
        logger.info(f"⏱️  ASR: {asr_time:.3f}s | {text!r}")

        if not text:
            latest_status = f"📂 {file_name}\n⚠️ 沒有聽清楚"
            return latest_status, _get_json_text()

        latest_text   = text
        latest_status = f"📂 {file_name}\n🗣️ 聽到: {text}"

        t_llm    = time.perf_counter()
        result   = parse_to_json(text)
        llm_time = time.perf_counter() - t_llm
        logger.info(f"⏱️  LLM: {llm_time:.3f}s | {result}")

        if result:
            latest_json    = result
            latest_status += "\n✅ 指令解析成功"
            if tcp_adapter.connected:
                t_tcp    = time.perf_counter()
                success  = tcp_adapter.send(result)
                tcp_time = time.perf_counter() - t_tcp
                logger.info(f"⏱️  TCP: {tcp_time:.3f}s")
                latest_status += "\n📡 已傳送至機器手臂" if success else "\n❌ 傳送失敗"
            else:
                latest_status += "\n⚠️ 未連線至機器手臂"
        else:
            latest_json    = None
            latest_status += "\n❌ 語意解析失敗"

    except Exception as e:
        logger.error(f"檔案處理錯誤: {e}")
        latest_status = f"❌ 檔案處理錯誤: {e}"

    finally:
        total_time = time.perf_counter() - t_total
        logger.info("=" * 40)
        logger.info(f"⏱️  總耗時: {total_time:.3f}s")
        logger.info("=" * 40)
        latest_status += f"\n\n⏱️ ASR: {asr_time:.2f}s | LLM: {llm_time:.2f}s | 總計: {total_time:.2f}s"

    return latest_status, _get_json_text()


# ──────────────────────────────────────────
#  UI 輔助函數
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
                gr.Markdown("""
- 在「🎙️ 麥克風」頁籤按 🔴 開始錄音
- 說完指令後按 ⏹ 停止，**自動送出辨識**
- 或使用「📂 上傳檔案」測試
- 麥克風需在瀏覽器允許存取
                """)
                gr.Markdown(
                    f"**連線**: `{tcp_adapter.host}:{tcp_adapter.port}`\n\n"
                    f"**ASR**: `{config.ASR_MODEL_SIZE}` / `{config.ASR_DEVICE}`\n\n"
                    f"**LLM**: `{config.LLM_MODEL}`"
                )

        # ── 音訊輸入區 ──
        gr.Markdown("---")
        with gr.Tabs():

            # Tab 1：麥克風（瀏覽器錄音）
            with gr.TabItem("🎙️ 麥克風"):
                gr.Markdown("錄音結束後**自動送出辨識**，不需要按按鈕")
                mic_audio = gr.Audio(
                    label="點 🔴 開始錄音，⏹ 停止後自動辨識",
                    sources=["microphone"],
                    type="numpy",
                )
                mic_status = gr.Textbox(
                    label="辨識狀態",
                    value="等待錄音...",
                    lines=1,
                    interactive=False,
                )

            # Tab 2：上傳檔案
            with gr.TabItem("📂 上傳音訊檔案"):
                gr.Markdown("支援 wav / mp3 / m4a / flac，上傳後點「辨識」")
                file_input      = gr.File(
                    label="上傳音訊檔案",
                    type="filepath",
                )
                file_submit_btn = gr.Button("📂 開始辨識", variant="primary")

        # ── 事件綁定 ──

        # 麥克風：停止錄音後自動送出
        mic_audio.stop_recording(
            fn=process_audio,
            inputs=[mic_audio],
            outputs=[status_text, json_text],
        )
        # 也在 Tab 內顯示簡短狀態
        mic_audio.stop_recording(
            fn=lambda: "✅ 錄音完成，辨識中...",
            outputs=[mic_status],
        )

        # 檔案上傳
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
        share=True,
        theme=gr.themes.Soft(),
    )


if __name__ == "__main__":
    main()