# Lyka-39M — Hybrid Text-JEPA Language & Embedding Model

> **TL;DR (for folks with low attention — pun intended):**
> Most tiny LLMs only learn by guessing the *exact next word*. **Lyka-39M** plays two games at once: guessing the next word **AND** forecasting the *big-picture meaning* of the next 32 words in latent space (JEPA). The result is a **39.1M-parameter model** trained from scratch on WikiText, TinyStories, and Marcus Aurelius's *Meditations* that shrinks to **~38 MB (INT8 ONNX)**, runs **100% inside a web browser with \$0 server cost**, and hits **55.0% Recall@5** on unseen future-passage retrieval (11× random).

---

## How Lyka Works (ELI5 / Vibe-Coder Edition)

![How Lyka Thinks](assets/lyka_eli5_3b1b.gif)

---

## Technical Architecture

![Lyka Technical Architecture](assets/lyka_architecture_3b1b.gif)

Instead of relying solely on discrete next-token cross-entropy, Lyka pairs a modern Transformer backbone (**34.4M inference params**) with a **4.7M bottleneck JEPA predictor**:

| Component | Specifications | Active Params | Role |
| :--- | :--- | :---: | :--- |
| **Token Embeddings** | Custom BPE (`vocab_size = 8,192`, `dim = 512`, weight-tied) | ~4.19M | Compact vocabulary tailored to the training corpus |
| **Context Encoder** | 10 layers, `dim = 512`, 8 heads, RoPE, SwiGLU, RMSNorm | ~30.20M | Primary backbone kept for browser/CPU inference |
| **Narrow Predictor** | 4 layers, `dim = 256`, 4 heads (bottlenecked width) | ~4.74M | Forecasts latent vectors of masked 32-token future spans |
| **Target Encoder** | EMA copy of Context Encoder (`momentum: 0.996 → 1.0`) | *(0 trainable)* | Gradient-free teacher producing L2-normalized target vectors |
| **Tied LM Head** | Shares weights with input token embeddings | *(0 extra)* | Grounds latent representations in fluent English generation |
| **Total Trainable** | — | **39.13M** | **34.39M active at inference (~38 MB INT8 ONNX)** |

### How Lyka Learns (Plain-English Training Formula)
For every 512-token passage, Lyka hides the final 32 tokens and optimizes two objectives simultaneously:

```text
Total Loss = (2.0 × Meaning Forecast Error) + (1.0 × Next-Word Prediction Error)
```

1. **Meaning Forecast Error (JEPA Loss):** Measures how far Lyka's predicted 32-token future vectors are from the Target Encoder's actual future vectors (`1 - Cosine Similarity`). Instead of penalizing synonyms, it rewards capturing the right upcoming idea.
2. **Next-Word Prediction Error (Causal LM Loss):** Standard cross-entropy loss on predicting the exact next token, ensuring Lyka writes grammatical English.

- **Why a Narrow Predictor (`256-d` vs. `512-d`)?** Bottlenecking the predictor forces the main Context Encoder to plan ahead conceptually rather than letting the predictor do all the work.
- **Why a Moving-Average Teacher (EMA)?** Updating the Target Encoder slowly (`99.6%` old weights + `0.4%` new weights) with gradients turned off prevents representation collapse.

---

## Training Setup & Diagnostics

- **Hardware:** Kaggle `2× NVIDIA T4` (PyTorch DistributedDataParallel, `FP16` mixed precision)
- **Training Budget:** 6,000 steps (`batch_size = 128`, `seq_len = 512`, ~393M tokens) at ~38.8k tokens/sec (~2.2 hours total)
- **Optimization:** AdamW (`lr = 3e-4`, cosine decay, 300-step linear warmup, `weight_decay = 0.1`)
- **Convergence:** Causal LM loss dropped from `9.10` (~random guessing across 8,192 tokens) to `3.31`; JEPA future-span cosine similarity stabilized around `~0.38` without dimensional collapse.

---

## Public Benchmarks & Diagnostics

Evaluated at **Step 5999** across small-model linguistic benchmarks (BabyLM suite), held-out language modeling, and zero-shot latent semantic retrieval:

| Benchmark | Metric | Lyka-39M | Random Baseline | Notes |
| :--- | :--- | :---: | :---: | :--- |
| **BLiMP** (15 linguistic minimal-pair tasks) | Zero-Shot Accuracy | **56.77%** | 50.00% | Peaks at **95.5%** (`principle_A_case_1`), **80.0%** (`npi_present_2`), **72.5%** (`anaphor_number_agreement`) |
| **WikiText-103** (`validation` split) | Perplexity (`exp(loss)`) | **253.94** | ~8,192 | Trained on a mixed 60k-passage slice + upsampled *Meditations* |
| **Future-Passage Semantic Retrieval** (100 unseen candidates) | **Recall@1 / Recall@5** (Context) | **19.0% / 55.0%** | 1.0% / 5.0% | **19×** above random R@1; **11×** above random R@5 |
| **JEPA Trajectory Retrieval** (100 unseen candidates) | **Recall@1 / Recall@5** (Predictor) | **15.0% / 53.0%** | 1.0% / 5.0% | Zero-shot 32-token latent forecast without seeing target words |

---

## Repository Structure

```text
JEPA-LLM/
├── assets/
│   ├── lyka_eli5_3b1b.gif          # ELI5 / Vibe-Coder animated walkthrough
│   └── lyka_architecture_3b1b.gif  # Technical architecture animation
├── config.py                       # Model dimensions, JEPA span length, EMA schedule, and DDP settings
├── prepare_data.py                 # Fetches corpora, trains 8,192-token BPE tokenizer, writes binary stream
├── model.py                        # TextEncoder (RoPE + SwiGLU), EMA Teacher, Narrow Predictor & Tied LM Head
├── train.py                        # Multi-GPU DDP training loop with checkpoint auto-resumption
├── eval_benchmark.py               # Evaluates BLiMP accuracy, WikiText-103 perplexity, and Retrieval Recall@1/5
└── export_onnx.py                  # Strips EMA/Predictor and exports INT8-quantized ONNX (~38 MB)
```

---

## Quickstart

### 1. Prepare Data & Train (`2× GPU`)
```bash
pip install -q datasets tokenizers onnx onnxruntime
python prepare_data.py
torchrun --nproc_per_node=2 train.py
```

### 2. Evaluate on Public Benchmarks
```bash
python eval_benchmark.py
```

### 3. Export INT8 ONNX for Browser / CPU Inference
```bash
python export_onnx.py
# Produces lyka-39m-int8.onnx (~38 MB) + tokenizer.json
```

### 4. Local Python Inference (`onnxruntime`)
```python
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

session = ort.InferenceSession("lyka-39m-int8.onnx", providers=["CPUExecutionProvider"])
tokenizer = Tokenizer.from_file("tokenizer.json")

ids = np.array([tokenizer.encode("<bos>When you wake up in the morning, tell yourself:").ids], dtype=np.int64)
logits, embeddings = session.run(None, {"input_ids": ids})

# Normalized 512-d JEPA semantic vector for cosine similarity search:
doc_vec = embeddings[0].mean(axis=0)
doc_vec /= np.linalg.norm(doc_vec)
```

---

## License

MIT License
