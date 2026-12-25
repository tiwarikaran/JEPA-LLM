# Lyka-39M: Hybrid Text-JEPA Language & Embedding Model

> **TL;DR (for folks with low attention — pun intended):**
> **Lyka-39M** jointly trains a 39.1M-parameter Transformer on next-word prediction and 32-token latent future prediction (JEPA). Trained from scratch on WikiText-103, TinyStories, and *Meditations*, it exports to **~38 MB (INT8 ONNX)** for client-side browser inference.

![Figure 1: Lyka-39M Architecture](assets/lyka_arch_v2.png)

### Architecture Legend

| Component / Term | Size | What It Does |
| :--- | :---: | :--- |
| **Context Encoder** | `30.2M` | 10-layer Transformer (\(d=512\), RoPE + SwiGLU) that reads visible text; **kept for browser inference**. |
| **Tied LM Head** | `4.2M` | Shares weights with input token embeddings (`8,192` BPE vocab) to predict the exact next word. |
| **Bottleneck Predictor** | `4.7M` | Narrow 4-layer Transformer (\(d=256\)) that forecasts the latent vectors of the 32 hidden future tokens. |
| **EMA Teacher** | `0` *(frozen)* | Exponential Moving Average copy (`0.996 → 1.0`) with **stop-gradient**; prevents representation collapse. |

## Method

Given a 512-token sequence split into a visible prefix (\(x_{1:480}\)) and a masked future span (\(x_{481:512}\)), the Context Encoder and Predictor minimize a joint objective:

\[\mathcal{L}_{\text{total}} = 2.0 \cdot \Big(1 - \cos\big(\hat{z}_{481:512},\, z^{\text{EMA}}_{481:512}\big)\Big) + 1.0 \cdot \mathcal{L}_{\text{CE}}\]

- **Active Inference Size:** `34.39M` parameters (`~38 MB` in INT8 ONNX) after discarding the Predictor and EMA Teacher.
- **Training:** 6,000 steps (~393M tokens), AdamW (\(\text{lr} = 3 \times 10^{-4}\)), cosine schedule, on `2× NVIDIA T4`.

## Training & Representation Diagnostics

| Causal LM Loss | Held-Out Perplexity |
| :---: | :---: |
| ![Causal LM Loss](assets/curve_lm_loss.png) | ![Held-Out Perplexity](assets/curve_perplexity.png) |
| **JEPA Future-Span Cosine Similarity** | **Embedding Effective Rank** |
| ![JEPA Cosine Similarity](assets/curve_jepa_cos.png) | ![Embedding Effective Rank](assets/curve_eff_rank.png) |

## Evaluation (Step 5999)

| Benchmark | Metric | Lyka-39M | Random |
| :--- | :--- | :---: | :---: |
| **BLiMP** (15 linguistic minimal-pair tasks) | Zero-Shot Acc. | **56.77%** | 50.0% |
| **WikiText-103** (`validation`) | Perplexity | **253.94** | ~8,192 |
| **Future-Passage Retrieval** (100 candidates, Context) | Recall@1 / Recall@5 | **19.0% / 55.0%** | 1.0% / 5.0% |
| **JEPA Trajectory Retrieval** (100 candidates, Predictor) | Recall@1 / Recall@5 | **15.0% / 53.0%** | 1.0% / 5.0% |

## Usage

```bash
pip install -q datasets tokenizers onnx onnxruntime
python prepare_data.py
torchrun --nproc_per_node=2 train.py
python eval_benchmark.py
python export_onnx.py
```

```python
import numpy as np, onnxruntime as ort
from tokenizers import Tokenizer

sess = ort.InferenceSession("lyka-39m-int8.onnx")
tok = Tokenizer.from_file("tokenizer.json")
ids = np.array([tok.encode("<bos>When you wake up in the morning, tell yourself:").ids], dtype=np.int64)
logits, embeddings = sess.run(None, {"input_ids": ids})
```
