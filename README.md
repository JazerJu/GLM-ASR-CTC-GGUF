# GLM-ASR-CTC-GGUF

把 [GLM-ASR-Nano-2512](https://huggingface.co/zai-org/GLM-ASR-Nano-2512) 与我们
训练的 CTC 头转成本地高效运行的格式，实现**准确、快速的离线语音识别**。
编码器与 CTC 走 ONNX Runtime，LLM 解码器走
[llama.cpp](https://github.com/ggml-org/llama.cpp) 的 GGUF。

结构参照 [Fun-ASR-GGUF](https://github.com/HaujetZhao/Fun-ASR-GGUF)。

### 核心特性

- ✅ **纯本地运行** — 无需网络
- ✅ **三档精度** — 每个 ONNX 都产出 `fp32` / `fp16` / `q4`(int4)，按硬件选
- ✅ **两遍架构** — CTC 首遍出粗识别与时间戳，LLM 二遍纠错并加标点
- ✅ **热词** — CTC 粗识别 + pypinyin 音素模糊匹配，命中的热词作为提示喂给 LLM
- ✅ **字级时间戳** — CTC 帧位置对齐，50 fps（20 ms/帧）
- ✅ **运行时不依赖 PyTorch** — ONNX + llama.cpp，装不下 torch 的机器也能跑

| 产物 | fp32 | fp16 | q4 / q5_k_m |
|---|---|---|---|
| Encoder（635 M 参数） | 2540 MB | 1270 MB | **360 MB** |
| Projector | — | 58.7 MB | — |
| CTC 头（40.0 M，59,264 类） | 160 MB | 80 MB | **21.8 MB** |
| LLM Decoder | — | 3190 MB | **1141 MB** (q5_k_m) |

---

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

> `ffmpeg` 需系统安装。GPU 推理把 `onnxruntime` 换成 `onnxruntime-gpu`。
> LLM 解码需要 llama.cpp 的动态库放进 `glm_asr_ctc/bin/`。

### 2. 准备输入

```bash
huggingface-cli download zai-org/GLM-ASR-Nano-2512 --local-dir ./glm-asr
export GLM_ASR_MODEL_DIR=$PWD/glm-asr
huggingface-cli download JazerJu/glm-asr-ctc --local-dir ./ctc-trained
```

路径集中在 [`export_config.py`](export_config.py)，可用环境变量覆盖
（`GLM_ASR_MODEL_DIR` / `LLAMA_CPP_DIR` / `BENCH_CUDNN_LIB`）。

### 3. 导出与量化（6 步走）

```bash
python 01-Export-ONNX-FP32.py        # 编码器 + 投影器 + CTC -> fp32；生成 tokens
python 02-Optimize-ONNX.py           # ORT 算子融合（DirectML 提速）
python 03-Quantize-ONNX.py           # -> fp16 / q4
python 04-Export-Decoder-GGUF-FP16.py  # LLM -> fp16 GGUF
python 05-Quantize-Decoder-GGUF.py   # -> q5_k_m GGUF
python 06-Inference.py input.mp3     # 端到端验证
```

### 4. 运行识别

```bash
python 06-Inference.py input.mp3 --srt out.srt
python 06-Inference.py clip.wav --cpu --int4        # int4 CTC 头
```

热词写进 `hot.txt`（每行一个），CTC 首遍后做音素模糊匹配，命中的作为提示给 LLM。

---

## 工作原理

```
音频输入
    ↓
  mel 特征 128×T（WhisperFeatureExtractor）
    ↓
┌─────────────────────────────────────────────────┐
│  Encoder (ONNX)      -> [T/2, 1280]  50 fps      │
│  ├─ CTC 头 (ONNX)    -> 粗识别 + 时间戳           │
│  └─ 4 帧堆叠 -> Projector (ONNX) -> [T/8, 2048]  │
└─────────────────────────────────────────────────┘
    ↓                    ↓                ↓
  音频嵌入            粗识别文本        热词候选
    ↓                    ↓                ↓
┌─────────────────────────────────────────────────┐
│  构建 Prompt（前缀 + 音频嵌入 + 热词 + 后缀）      │
│  LLM Decoder (GGUF q5_k_m, llama.cpp)           │
└─────────────────────────────────────────────────┘
    ↓
  最终文本 -> 与 CTC 时间戳对齐 -> SRT
```

---

## 三个坑

### ① 投影器吃的是**堆叠后**的特征

编码器输出 1280 维，投影器的输入是 **5120 = 1280 × 4**：4 个连续帧拼成一个。
直接把 1280 维喂进去会报
`Got invalid dimensions for input: enc_output ... Got: 1280 Expected: 5120`。
`GLMAudioEncoder._stack_frames()` 按投影器的实际输入维自动推出堆叠倍数。

### ② 特征提取器**必须**拿到，退到手写 mel 会静默出空结果

官方快照里只有 `processor_config.json`，**没有** `preprocessor_config.json`，
所以 `AutoProcessor.from_pretrained` 会失败。代码里做了三级回退
（AutoProcessor → `WhisperFeatureExtractor.from_pretrained` → 显式构造），
最后才是手写 librosa。

手写那条的归一化必须是 Whisper 的口径：

```python
mel = np.log10(np.maximum(mel, 1e-10))
mel = np.maximum(mel, mel.max() - 8.0)   # 80 dB 动态范围钳位
mel = (mel + 4.0) / 4.0
```

少了钳位、偏移写成 `-1.0`，特征分布会变成 [-0.25, 0.21]（官方是 [-0.54, 1.46]），
离训练分布太远，**CTC 会整段输出 blank、转写变成空串，而且不报任何错**。
这个 bug 在仓库里真实存在过。

### ③ 运行时不应依赖 PyTorch

`glm_asr_ctc` 的 ONNX 路径是纯 numpy 的。`inference.py`（PyTorch 参考实现）
在 `__init__.py` 里改成了惰性导入，`ctc_decoder.py` 的 log_softmax + top-k
也换成了 numpy。**别为了图省事把 torch 加回运行时导入链** —— 导出 ONNX
的意义正是运行时不需要它。

---

## 识别率参考

CTC 首遍（贪心解码，无 LLM 二遍），PyTorch 侧实测：

| 测试集 | 指标 | GLM-ASR-CTC |
|---|---|---|
| AISHELL-1 test | CER | **4.71%** |
| AISHELL-1 dev | CER | **4.09%** |
| LibriSpeech test-clean | WER | **4.88%** |
| LibriSpeech test-other | WER | **9.99%** |
| ASCEND test（中英混说） | MER | **11.84%** |

同数据、同超参训练的 Qwen3-ASR-CTC 在这五个集上分别是
5.31 / 4.37 / 6.93 / 12.40 / 14.53%（v1），GLM 全面领先，
按句配对自举 2000 次八次对比全部 100.0%、无一 CI 沾 0。
详见 [Qwen3-ASR-CTC-GGUF](https://github.com/JazerJu/Qwen3-ASR-CTC-GGUF)。

> **「按句配对自举」和「95% CI」是什么**
>
> 测试集就固定那几千句，万一恰好抽到的这批句子对某个模型友好呢？**自举**就是
> 模拟「换一批句子会怎样」：从原测试集里**有放回**地随机抽同样多的句子，组成一个
> 「平行世界的测试集」，算一遍错误率，重复 2000 次，看这 2000 个结果的散布。
>
> **按句**而不是按字 —— 错误在句子内部是聚集的（一句崩了往往连着错十几个字），
> 按字当独立样本会把有效样本量高估好几倍，置信区间算得过窄。
>
> **配对** —— 每次抽出的那批句子，**两个模型都在同一批上算**。这样「这批句子难不难」
> 对两边影响相同，做差时抵消掉，剩下的才是模型的真实差异。实测在 aishell1_test 上
> 配对能把 CI 宽度压到非配对的一半（0.263pp vs 0.529pp），同一个真实差值
> +0.208pp，配对能下结论、非配对跨 0 判不出方向。
>
> **95% CI**（置信区间）就是这 2000 个差值排序后中间 95% 的范围。**不含 0** 表示
> 换哪批句子结论都一样，差异是稳的；**跨 0** 表示有些平行世界甲更好、有些乙更好，
> 方向判不出来，只能当噪声。
>
> 实现见 [glm-asr-ctc-train](https://github.com/JazerJu/glm-asr-ctc-train) 的
> `scripts/bootstrap_compare.py`。


FLEURS 全量官方 test split（7,876 条，int4，CUDA EP）对 Fun-ASR-Nano
是 **8 胜 3 负**，详见 [bench-asr-ctc](https://github.com/JazerJu/bench-asr-ctc)。

---

## 许可

代码 Apache-2.0。模型权重按各自上游许可。
