import glob
import math
import os
import re
import time
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from tokenizers import Tokenizer
from config import JEPAConfig
from model import HybridTextJEPA

def get_batch(data_memmap, batch_size, seq_len, device):
    max_start = len(data_memmap) - seq_len - 1
    starts = np.random.randint(0, max_start, size=batch_size)
    x = np.stack([data_memmap[s : s + seq_len].astype(np.int64) for s in starts])
    return torch.from_numpy(x).to(device, non_blocking=True)

def get_lr(step, cfg: JEPAConfig):
    if step < cfg.warmup_steps:
        return cfg.learning_rate * (step + 1) / cfg.warmup_steps
    progress = (step - cfg.warmup_steps) / max(1, cfg.max_steps - cfg.warmup_steps)
    return cfg.learning_rate * 0.1 + 0.5 * (cfg.learning_rate * 0.9) * (1 + math.cos(math.pi * progress))

def get_ema_momentum(step, cfg: JEPAConfig):
    progress = min(1.0, step / cfg.max_steps)
    return cfg.ema_start + (cfg.ema_end - cfg.ema_start) * progress

def find_latest_checkpoint(save_dir):
    ckpts = glob.glob(os.path.join(save_dir, "jepa_42m_step*.pt"))
    if not ckpts:
        return None, 0
    def step_num(path):
        m = re.search(r"step(\d+)\.pt$", path)
        return int(m.group(1)) if m else -1
    latest = max(ckpts, key=step_num)
    return latest, step_num(latest) + 1

def main():
    cfg = JEPAConfig()
    os.makedirs(cfg.save_dir, exist_ok=True)

    ddp = int(os.environ.get("RANK", -1)) != -1
    if ddp:
        dist.init_process_group(backend="nccl")
        local_rank = int(os.environ["LOCAL_RANK"])
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        rank = 0
        world_size = 1
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    bin_path = os.path.join(cfg.save_dir, "train_tokens.bin")
    tok_path = os.path.join(cfg.save_dir, "tokenizer.json")
    data = np.memmap(bin_path, dtype=np.uint16, mode="r")
    tokenizer = Tokenizer.from_file(tok_path)

    model = HybridTextJEPA(cfg).to(device)
    raw_model = model

    optimizer = torch.optim.AdamW(
        [p for p in raw_model.parameters() if p.requires_grad],
        lr=cfg.learning_rate,
        betas=(0.9, 0.95),
        weight_decay=cfg.weight_decay
    )
    scaler = torch.amp.GradScaler("cuda")

    # Auto-resume from latest checkpoint if available
    latest_ckpt, start_step = find_latest_checkpoint(cfg.save_dir)
    if latest_ckpt is not None:
        ckpt = torch.load(latest_ckpt, map_location=device, weights_only=False)
        raw_model.load_state_dict(ckpt["model"])
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        if rank == 0:
            print(f"Resumed from {latest_ckpt} at step {start_step}")

    if rank == 0:
        trainable_params = sum(p.numel() for p in raw_model.parameters() if p.requires_grad)
        print(f"Trainable Parameters: {trainable_params / 1e6:.2f}M | World Size: {world_size}")

    if ddp:
        model = DDP(model, device_ids=[local_rank])

    tokens_per_step = cfg.batch_size_per_gpu * cfg.grad_accum_steps * cfg.max_seq_len * world_size
    t0 = time.time()

    for step in range(start_step, cfg.max_steps):
        lr = get_lr(step, cfg)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        jepa_acc, lm_acc = 0.0, 0.0

        for micro in range(cfg.grad_accum_steps):
            if ddp:
                model.require_backward_grad_sync = (micro == cfg.grad_accum_steps - 1)
            x = get_batch(data, cfg.batch_size_per_gpu, cfg.max_seq_len, device)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                loss, jepa_l, lm_l = model(x)
                loss = loss / cfg.grad_accum_steps
            scaler.scale(loss).backward()
            jepa_acc += jepa_l.item() / cfg.grad_accum_steps
            lm_acc += lm_l.item() / cfg.grad_accum_steps

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        mom = get_ema_momentum(step, cfg)
        raw_model.update_ema(mom)

        if rank == 0 and (step % 100 == 0 or step == cfg.max_steps - 1):
            dt = time.time() - t0
            steps_elapsed = 1 if step == start_step else min(100, step - start_step)
            tok_sec = (tokens_per_step * steps_elapsed) / max(dt, 1e-5)
            print(
                f"Step {step:4d}/{cfg.max_steps} | JEPA Loss: {jepa_acc:.4f} | "
                f"LM Loss: {lm_acc:.4f} | LR: {lr:.2e} | EMA: {mom:.5f} | "
                f"{tok_sec/1e3:.1f}k tok/s | {dt:.1f}s"
            )
            t0 = time.time()

        if rank == 0 and ((step > 0 and step % cfg.save_every == 0) or step == cfg.max_steps - 1):
            prompt = "<bos>When you wake up in the morning, tell yourself:"
            ids = torch.tensor([tokenizer.encode(prompt).ids], dtype=torch.long, device=device)
            out_ids = raw_model.generate(ids, max_new_tokens=60)[0].tolist()
            print(f"\n--- Sample @ Step {step} ---\n{tokenizer.decode(out_ids)}\n-------------------------\n")

            ckpt_path = os.path.join(cfg.save_dir, f"jepa_42m_step{step}.pt")
            torch.save({
                "model": raw_model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "step": step,
                "cfg": cfg,
            }, ckpt_path)

    if ddp:
        dist.destroy_process_group()

if __name__ == "__main__":
    main()
