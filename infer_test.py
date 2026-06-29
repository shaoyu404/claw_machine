# infer_test.py - mmBERT 推論時間測試（torchao 版本）
# 支援 GB10 ARM 架構
#
# 安裝依賴：
#   pip install transformers torch torchao bitsandbytes accelerate --break-system-packages
#
# 執行：
#   python infer_test.py

import time
import statistics
import torch
from transformers import AutoTokenizer, AutoModel, BitsAndBytesConfig

MODEL_ID = "/home/shaoyu/claw_machine/models/mmbert-base"
WARMUP   = 3
RUNS     = 20

TEST_SENTENCES = [
    "往右移動十毫米",
    "直接夾起來",
    "放開",
    "往前移動二十然後夾",
    "向上移動一點",
    "往左五十毫米然後放開",
    "往下",
    "夾取",
]


def get_device_info():
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        mem  = torch.cuda.get_device_properties(0).total_memory / 1024**3
        return "cuda", f"CUDA: {name} ({mem:.1f} GB)"
    return "cpu", "CPU"


def run_benchmark(model, tokenizer, label: str, device: str):
    print(f"\n{'─'*50}")
    print(f"  測試模式: {label}")
    print(f"{'─'*50}")

    model.eval()
    latencies = []

    with torch.no_grad():
        for i in range(WARMUP + RUNS):
            sentence = TEST_SENTENCES[i % len(TEST_SENTENCES)]
            inputs   = tokenizer(
                sentence,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=64,
            )
            if device == "cuda":
                inputs = {k: v.cuda() for k, v in inputs.items()}
                torch.cuda.synchronize()

            t0      = time.perf_counter()
            outputs = model(**inputs)
            _       = outputs.last_hidden_state[:, 0, :]

            if device == "cuda":
                torch.cuda.synchronize()

            elapsed_ms = (time.perf_counter() - t0) * 1000

            if i >= WARMUP:
                latencies.append(elapsed_ms)

            if i < WARMUP:
                print(f"  [熱身 {i+1}/{WARMUP}] {sentence!r} → {elapsed_ms:.1f}ms")
            elif i == WARMUP:
                print(f"  開始正式計時...")

    avg    = statistics.mean(latencies)
    median = statistics.median(latencies)
    p95    = sorted(latencies)[int(len(latencies) * 0.95)]

    print(f"\n  📊 結果（{RUNS} 次）")
    print(f"  平均:   {avg:.2f} ms")
    print(f"  中位數: {median:.2f} ms")
    print(f"  P95:    {p95:.2f} ms")
    print(f"  最快:   {min(latencies):.2f} ms")
    print(f"  最慢:   {max(latencies):.2f} ms")

    return {"label": label, "avg": avg, "median": median, "p95": p95}


def main():
    device, device_info = get_device_info()

    print("=" * 50)
    print("  mmBERT 推論時間測試（torchao 版）")
    print("=" * 50)
    print(f"  模型:  {MODEL_ID}")
    print(f"  裝置:  {device_info}")
    print("=" * 50)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    results   = []

    # ══════════════════════════════════════
    #  模式 A：FP32 baseline
    # ══════════════════════════════════════
    print("\n載入 FP32 模型...")
    model_fp32 = AutoModel.from_pretrained(MODEL_ID, dtype=torch.float32)
    if device == "cuda":
        model_fp32 = model_fp32.cuda()

    results.append(run_benchmark(model_fp32, tokenizer, "FP32 (baseline)", device))
    del model_fp32
    if device == "cuda":
        torch.cuda.empty_cache()

    # ══════════════════════════════════════
    #  模式 B：INT8（torchao）
    # ══════════════════════════════════════
    print("\n載入 INT8 模型（torchao）...")
    try:
        from torchao.quantization import quantize_, int8_dynamic_activation_int8_weight

        model_int8 = AutoModel.from_pretrained(MODEL_ID, dtype=torch.float32)
        if device == "cuda":
            model_int8 = model_int8.cuda()

        quantize_(model_int8, int8_dynamic_activation_int8_weight())
        results.append(run_benchmark(model_int8, tokenizer, "INT8 (torchao)", device))
        del model_int8
        if device == "cuda":
            torch.cuda.empty_cache()

    except Exception as e:
        print(f"  ⚠️  INT8 失敗: {e}")

    # ══════════════════════════════════════
    #  模式 C：INT4（torchao）
    # ══════════════════════════════════════
    print("\n載入 INT4 模型（torchao）...")
    try:
        from torchao.quantization import quantize_, int4_weight_only

        model_int4 = AutoModel.from_pretrained(MODEL_ID, dtype=torch.float32)
        if device == "cuda":
            model_int4 = model_int4.cuda()

        quantize_(model_int4, int4_weight_only())
        results.append(run_benchmark(model_int4, tokenizer, "INT4 (torchao)", device))
        del model_int4
        if device == "cuda":
            torch.cuda.empty_cache()

    except Exception as e:
        print(f"  ⚠️  INT4 失敗: {e}")

    # ══════════════════════════════════════
    #  模式 D：INT4 NF4（bitsandbytes）
    # ══════════════════════════════════════
    if device == "cuda":
        print("\n載入 INT4 NF4 模型（bitsandbytes）...")
        try:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
            )
            model_bnb = AutoModel.from_pretrained(
                MODEL_ID,
                quantization_config=bnb_config,
                device_map="auto",
            )
            results.append(run_benchmark(model_bnb, tokenizer, "INT4 NF4 (bitsandbytes)", device))
            del model_bnb
            torch.cuda.empty_cache()

        except Exception as e:
            print(f"  ⚠️  INT4 NF4 失敗: {e}")

    # ══════════════════════════════════════
    #  總結
    # ══════════════════════════════════════
    print("\n" + "=" * 58)
    print("  📊 總結")
    print("=" * 58)
    print(f"  {'模式':<30} {'平均(ms)':<10} {'P95(ms)':<10} {'加速'}")
    print(f"  {'─'*30} {'─'*10} {'─'*10} {'─'*8}")

    baseline = results[0]["avg"] if results else 1
    for r in results:
        speedup = f"{baseline/r['avg']:.1f}x" if r["avg"] != baseline else "baseline"
        print(f"  {r['label']:<30} {r['avg']:<10.2f} {r['p95']:<10.2f} {speedup}")

    print("\n  💡 結論：")
    if results:
        best = min(results, key=lambda x: x["avg"])
        print(f"  最快模式: {best['label']} @ {best['avg']:.2f}ms")
        print(f"  vs 原本 LLM ~10000ms → 快了約 {10000/best['avg']:.0f} 倍")
    print("=" * 58)


if __name__ == "__main__":
    main()