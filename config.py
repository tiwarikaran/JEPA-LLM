from dataclasses import dataclass

@dataclass
class JEPAConfig:
    # Tokenizer & Sequence
    vocab_size: int = 8192
    max_seq_len: int = 512

    # Context & Target Encoder (~37.3M params incl. tied embeddings)
    dim: int = 512
    n_layers: int = 10
    n_heads: int = 8
    ffn_mult: float = 2.667
    dropout: float = 0.05

    # Narrow Predictor (~4.7M params -> Total Trainable = ~42.0M)
    pred_dim: int = 256
    pred_layers: int = 4
    pred_heads: int = 4

    # JEPA Masking & EMA
    mask_span_len: int = 32
    ema_start: float = 0.996
    ema_end: float = 1.0
    jepa_loss_weight: float = 2.0
    lm_loss_weight: float = 1.0

    # Training (Kaggle T4 x2)
    batch_size_per_gpu: int = 32
    grad_accum_steps: int = 2
    learning_rate: float = 3e-4
    weight_decay: float = 0.1
    max_steps: int = 6000
    warmup_steps: int = 300
    save_every: int = 1500
    save_dir: str = "/kaggle/working/checkpoints"
