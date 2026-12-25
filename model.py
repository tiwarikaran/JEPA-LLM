import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from config import JEPAConfig

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        norm = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return norm * self.weight

def precompute_rope(dim: int, max_seq_len: int, theta: float = 10000.0):
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))
    t = torch.arange(max_seq_len, dtype=torch.float32)
    freqs = torch.outer(t, freqs)
    return torch.cos(freqs), torch.sin(freqs)

def apply_rope(x, cos, sin):
    T = x.shape[2]
    cos = cos[:T].unsqueeze(0).unsqueeze(0)
    sin = sin[:T].unsqueeze(0).unsqueeze(0)
    x1, x2 = x[..., ::2], x[..., 1::2]
    out = torch.stack((-x2, x1), dim=-1).flatten(-2)
    return (x * cos.repeat_interleave(2, dim=-1)) + (out * sin.repeat_interleave(2, dim=-1))

class CausalSelfAttention(nn.Module):
    def __init__(self, dim: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)
        self.dropout = dropout

    def forward(self, x, cos, sin, is_causal: bool = True):
        B, T, C = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        attn_out = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=is_causal
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, C)
        return self.out_proj(attn_out)

class SwiGLU(nn.Module):
    def __init__(self, dim: int, mult: float):
        super().__init__()
        hidden = int(dim * mult)
        hidden = ((hidden + 7) // 8) * 8
        self.w1 = nn.Linear(dim, hidden, bias=False)
        self.w2 = nn.Linear(hidden, dim, bias=False)
        self.w3 = nn.Linear(dim, hidden, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))

class TransformerBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int, ffn_mult: float, dropout: float):
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.attn = CausalSelfAttention(dim, n_heads, dropout)
        self.norm2 = RMSNorm(dim)
        self.mlp = SwiGLU(dim, ffn_mult)

    def forward(self, x, cos, sin, is_causal: bool = True):
        x = x + self.attn(self.norm1(x), cos, sin, is_causal=is_causal)
        x = x + self.mlp(self.norm2(x))
        return x

class TextEncoder(nn.Module):
    def __init__(self, vocab_size: int, dim: int, n_layers: int, n_heads: int, ffn_mult: float, max_seq_len: int, dropout: float):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, dim)
        self.blocks = nn.ModuleList([
            TransformerBlock(dim, n_heads, ffn_mult, dropout) for _ in range(n_layers)
        ])
        self.norm = RMSNorm(dim)
        cos, sin = precompute_rope(dim // n_heads, max_seq_len)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def forward(self, input_ids):
        x = self.tok_emb(input_ids)
        for blk in self.blocks:
            x = blk(x, self.cos, self.sin, is_causal=True)
        return self.norm(x)

class JEPAPredictor(nn.Module):
    def __init__(self, cfg: JEPAConfig):
        super().__init__()
        self.in_proj = nn.Linear(cfg.dim, cfg.pred_dim, bias=False)
        self.mask_token = nn.Parameter(torch.randn(1, 1, cfg.pred_dim) * 0.02)
        self.blocks = nn.ModuleList([
            TransformerBlock(cfg.pred_dim, cfg.pred_heads, cfg.ffn_mult, cfg.dropout)
            for _ in range(cfg.pred_layers)
        ])
        self.norm = RMSNorm(cfg.pred_dim)
        self.out_proj = nn.Linear(cfg.pred_dim, cfg.dim, bias=False)

        cos, sin = precompute_rope(cfg.pred_dim // cfg.pred_heads, cfg.max_seq_len)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def forward(self, context_latents, target_len: int):
        B = context_latents.shape[0]
        ctx = self.in_proj(context_latents)
        queries = self.mask_token.expand(B, target_len, -1)
        x = torch.cat([ctx, queries], dim=1)
        for blk in self.blocks:
            x = blk(x, self.cos, self.sin, is_causal=True)
        x = self.norm(x[:, -target_len:, :])
        return self.out_proj(x)

class HybridTextJEPA(nn.Module):
    def __init__(self, cfg: JEPAConfig):
        super().__init__()
        self.cfg = cfg
        self.context_encoder = TextEncoder(
            cfg.vocab_size, cfg.dim, cfg.n_layers, cfg.n_heads,
            cfg.ffn_mult, cfg.max_seq_len, cfg.dropout
        )
        self.predictor = JEPAPredictor(cfg)

        self.apply(self._init_weights)

        self.lm_head = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.context_encoder.tok_emb.weight

        self.target_encoder = copy.deepcopy(self.context_encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad = False

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    @torch.no_grad()
    def update_ema(self, momentum: float):
        for p_ctx, p_tgt in zip(self.context_encoder.parameters(), self.target_encoder.parameters()):
            p_tgt.data.mul_(momentum).add_(p_ctx.data, alpha=1.0 - momentum)

    def forward(self, input_ids):
        B, T = input_ids.shape
        span = self.cfg.mask_span_len
        split_idx = T - span

        ctx_full = self.context_encoder(input_ids)
        logits = self.lm_head(ctx_full[:, :-1, :])
        lm_targets = input_ids[:, 1:]
        lm_loss = F.cross_entropy(logits.reshape(-1, self.cfg.vocab_size), lm_targets.reshape(-1))

        ctx_prefix = ctx_full[:, :split_idx, :]
        pred_latents = self.predictor(ctx_prefix, target_len=span)

        with torch.no_grad():
            tgt_full = self.target_encoder(input_ids)
            tgt_latents = F.normalize(tgt_full[:, split_idx:, :], dim=-1)

        pred_latents = F.normalize(pred_latents, dim=-1)
        # Cosine distance puts JEPA loss on a balanced [0, 2] scale alongside LM loss
        jepa_loss = (1.0 - (pred_latents * tgt_latents).sum(dim=-1)).mean()

        total_loss = (self.cfg.jepa_loss_weight * jepa_loss) + (self.cfg.lm_loss_weight * lm_loss)
        return total_loss, jepa_loss.detach(), lm_loss.detach()

    @torch.no_grad()
    def generate(self, input_ids, max_new_tokens: int = 80, temperature: float = 0.8, top_k: int = 40):
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = input_ids[:, -self.cfg.max_seq_len:]
            latents = self.context_encoder(idx_cond)
            logits = self.lm_head(latents[:, -1, :]) / temperature
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("Inf")
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            input_ids = torch.cat([input_ids, next_id], dim=1)
        return input_ids
