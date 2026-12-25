import math
import os
import random
import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset, get_dataset_config_names
from tokenizers import Tokenizer
from config import JEPAConfig
from model import HybridTextJEPA

def score_sentences(model, tokenizer, sentences, device):
    """Computes average per-token log-probability for a list of sentences."""
    bos_id = tokenizer.token_to_id("<bos>")
    scores = []
    model.eval()
    with torch.no_grad():
        for text in sentences:
            ids = [bos_id] + tokenizer.encode(text).ids[:511]
            if len(ids) < 2:
                scores.append(-1e9)
                continue
            inp = torch.tensor([ids], dtype=torch.long, device=device)
            latents = model.context_encoder(inp)
            logits = model.lm_head(latents[:, :-1, :])
            log_probs = F.log_softmax(logits, dim=-1)
            targets = inp[:, 1:].unsqueeze(-1)
            token_lp = log_probs.gather(-1, targets).squeeze(-1)
            scores.append(token_lp.mean().item())
    return scores

def eval_blimp(model, tokenizer, device, max_configs=15):
    print("\n--- 1. Evaluating BLiMP (BabyLM Public Benchmark) ---")
    configs = get_dataset_config_names("nyu-mll/blimp")
    random.seed(42)
    selected = random.sample(configs, min(max_configs, len(configs)))
    accs = []
    for cfg_name in selected:
        ds = load_dataset("nyu-mll/blimp", cfg_name, split="train[:200]")
        good_scores = score_sentences(model, tokenizer, ds["sentence_good"], device)
        bad_scores = score_sentences(model, tokenizer, ds["sentence_bad"], device)
        acc = np.mean([g > b for g, b in zip(good_scores, bad_scores)]) * 100.0
        accs.append(acc)
        print(f"  {cfg_name:<38}: {acc:.1f}%")
    mean_acc = float(np.mean(accs))
    print(f">> Lyka BLiMP Overall Accuracy ({len(selected)} tasks): {mean_acc:.2f}% (Random = 50.0%)")
    return mean_acc

def eval_wikitext_ppl(model, tokenizer, device):
    print("\n--- 2. Evaluating WikiText-103 Validation Perplexity ---")
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation")
    texts = [t.strip() for t in ds["text"] if len(t.strip()) > 100 and not t.strip().startswith("=")]
    bos_id = tokenizer.token_to_id("<bos>")
    eos_id = tokenizer.token_to_id("<eos>")

    all_ids = []
    for t in texts[:500]:
        all_ids.extend([bos_id] + tokenizer.encode(t).ids + [eos_id])

    losses = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(all_ids) - 513, 512):
            chunk = torch.tensor([all_ids[i : i + 512]], dtype=torch.long, device=device)
            latents = model.context_encoder(chunk)
            logits = model.lm_head(latents[:, :-1, :])
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), chunk[:, 1:].reshape(-1))
            losses.append(loss.item())

    mean_loss = float(np.mean(losses))
    ppl = math.exp(mean_loss)
    print(f">> Lyka WikiText-103 Val Loss: {mean_loss:.4f} | Perplexity: {ppl:.2f}")
    return ppl

def eval_jepa_retrieval(model, tokenizer, device):
    print("\n--- 3. Evaluating JEPA Future-Passage Semantic Retrieval ---")
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
    passages = [t.strip() for t in ds["text"] if len(t.strip()) > 300 and not t.strip().startswith("=")][:100]

    bos_id = tokenizer.token_to_id("<bos>")
    ctx_vecs, fut_vecs = [], []
    model.eval()
    with torch.no_grad():
        for p in passages:
            ids = [bos_id] + tokenizer.encode(p).ids[:256]
            mid = len(ids) // 2
            c_inp = torch.tensor([ids[:mid]], dtype=torch.long, device=device)
            f_inp = torch.tensor([ids[mid:]], dtype=torch.long, device=device)

            c_emb = F.normalize(model.context_encoder(c_inp).mean(dim=1), dim=-1)
            f_emb = F.normalize(model.context_encoder(f_inp).mean(dim=1), dim=-1)
            ctx_vecs.append(c_emb)
            fut_vecs.append(f_emb)

    C = torch.cat(ctx_vecs, dim=0)  # [100, 512]
    F_mat = torch.cat(fut_vecs, dim=0)  # [100, 512]
    sim = C @ F_mat.T  # [100, 100]

    ranks = (sim.argsort(dim=1, descending=True) == torch.arange(len(passages), device=device).unsqueeze(1)).nonzero()[:, 1]
    r1 = (ranks == 0).float().mean().item() * 100.0
    r5 = (ranks < 5).float().mean().item() * 100.0
    print(f">> Lyka Future-Span Retrieval (100 candidates): Recall@1 = {r1:.1f}% | Recall@5 = {r5:.1f}% (Random R@1 = 1.0%)")
    return r1, r5

def main():
    cfg = JEPAConfig()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = os.path.join(cfg.save_dir, f"jepa_42m_step{cfg.max_steps - 1}.pt")
    tokenizer = Tokenizer.from_file(os.path.join(cfg.save_dir, "tokenizer.json"))

    model = HybridTextJEPA(cfg).to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])

    print(f"=== Benchmarking Lyka (Step {cfg.max_steps - 1}) ===")
    eval_blimp(model, tokenizer, device, max_configs=15)
    eval_wikitext_ppl(model, tokenizer, device)
    eval_jepa_retrieval(model, tokenizer, device)

if __name__ == "__main__":
    main()
