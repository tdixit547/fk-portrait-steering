"""Pre-download the models used by the portrait pipeline (resumable)."""

import sys

from huggingface_hub import hf_hub_download, snapshot_download

snapshot_download(
    "stable-diffusion-v1-5/stable-diffusion-v1-5",
    allow_patterns=["model_index.json", "scheduler/*", "tokenizer/*", "feature_extractor/*", "*/config.json",
                    "unet/diffusion_pytorch_model.safetensors", "vae/diffusion_pytorch_model.safetensors",
                    "text_encoder/model.safetensors"],
)
print("sd15 done", flush=True)
hf_hub_download("h94/IP-Adapter-FaceID", "ip-adapter-faceid_sd15.bin")
print("faceid done", flush=True)
for repo in ["openai/clip-vit-base-patch16"] + sys.argv[1:]:
    snapshot_download(repo, allow_patterns=["*.json", "*.txt", "model.safetensors", "pytorch_model.bin"])
    print(repo, "done", flush=True)
