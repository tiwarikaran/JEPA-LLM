# Lyka-39M

> **TL;DR (for folks with low attention — pun intended):**
> Most tiny LLMs only predict the *next word*. **Lyka-39M** predicts the next word **and** forecasts the *meaning vectors* of the next 32 words (JEPA). Trained from scratch on WikiText, TinyStories, and Marcus Aurelius's *Meditations*, it exports to **~38 MB (INT8 ONNX)** for \$0 browser inference.

## Technical Architecture

![Lyka Technical Architecture](assets/lyka_architecture.gif)

- **Trainable Params:** `39.13M` (`30.2M` Context Encoder + `4.2M` Tied Embeddings + `4.7M` Bottleneck Predictor)
- **Inference Size:** `34.39M` active params → **~38 MB** (`lyka-39m-int8.onnx`)
- **Objective:** `Loss = 2.0 × Cosine_Distance(Predicted_32, EMA_Target_32) + 1.0 × Next_Token_CE`
- **Training:** 6,000 steps (~393M tokens) on `2× NVIDIA T4` (~2.2 hrs)

---

## Benchmarks (Step 5999)

| Benchmark | Lyka-39M | Random |
| :--- | :---: | :---: |
| **BLiMP** (15 grammar/syntax tasks) | **56.77%** *(95.5% peak)* | 50.0% |
| **WikiText-103** Val Perplexity | **253.94** | ~8,192 |
| **Future-Passage Retrieval** (Context R@1 / R@5) | **19.0% / 55.0%** | 1.0% / 5.0% |
| **JEPA Trajectory Retrieval** (Predictor R@1 / R@5) | **15.0% / 53.0%** | 1.0% / 5.0% |

---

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
