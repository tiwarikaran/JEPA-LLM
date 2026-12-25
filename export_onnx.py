import os
import torch
import torch.nn as nn
from onnxruntime.quantization import quantize_dynamic, QuantType
from config import JEPAConfig
from model import HybridTextJEPA

class InferenceWrapper(nn.Module):
    def __init__(self, jepa_model: HybridTextJEPA):
        super().__init__()
        self.encoder = jepa_model.context_encoder
        self.lm_head = jepa_model.lm_head

    def forward(self, input_ids):
        latents = self.encoder(input_ids)
        logits = self.lm_head(latents)
        return logits, latents

def main():
    cfg = JEPAConfig()
    ckpt_path = os.path.join(cfg.save_dir, f"jepa_42m_step{cfg.max_steps - 1}.pt")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    full_model = HybridTextJEPA(cfg)
    full_model.load_state_dict(ckpt["model"])
    full_model.eval()

    infer_model = InferenceWrapper(full_model).eval()
    dummy_input = torch.randint(0, cfg.vocab_size, (1, 64), dtype=torch.long)

    fp32_path = os.path.join(cfg.save_dir, "text_jepa_42m_fp32.onnx")
    int8_path = os.path.join(cfg.save_dir, "text_jepa_42m_int8.onnx")

    torch.onnx.export(
        infer_model,
        dummy_input,
        fp32_path,
        input_names=["input_ids"],
        output_names=["logits", "embeddings"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "seq_len"},
            "logits": {0: "batch", 1: "seq_len"},
            "embeddings": {0: "batch", 1: "seq_len"},
        },
        opset_version=17
    )

    quantize_dynamic(fp32_path, int8_path, weight_type=QuantType.QUInt8)
    print(f"Exported quantized website model: {int8_path} ({os.path.getsize(int8_path) / 1e6:.1f} MB)")

if __name__ == "__main__":
    main()
