# Real safetensors LoRA corpus

The third-party LoRA `adapter_model.safetensors` files used for this corpus are not included in the public repository. They are excluded because the raw files are large and redistribution rights belong to the upstream model publishers, not this repo.

The benchmark remains pinned and verifiable by filename and sha256. Recreate the local corpus by downloading the same upstream files under the filenames below, then run `sha256sum benchmarks/corpora/real-safetensors-lora/*.safetensors` and compare exactly.

| filename | sha256 |
|---|---|
| `falcon-h1-tiny-90m-lora-adapter_model.safetensors` | `5e829fed3bbae21c106851bb07e3b44f11ac6a3680589fd7a49534c4fc07df82` |
| `plateforme-ia-lora-adapter_model.safetensors` | `b2a782c7f9ee1e7785cb5bc31a8a9d5e5d539728222763bf821d6c57101369a6` |
| `t5-small-amazon-8bit-lora-adapter_model.safetensors` | `3720678c0a6d0b77bcb8e805d9ca2719a236269879ff3eefa036fea4acd2d5dc` |
| `talant-tiny-extra-adapter_model.safetensors` | `c7a9099fb8f6a9dcbbfa86bce2f42f22143dbe2c9739a4b4e705eb261168231b` |
| `tiny-aya-earth-em-code-adapter_model.safetensors` | `6b4387ea3aa9e6fadcab40d665da7f3e89a8e41d46b139e42066a11204c5b82e` |
| `tiny-aya-water-em-medical-adapter_model.safetensors` | `522eb27f93bc4fad04f17d9442ed7233fdf1ce431b377b67c29f096879d7cd8f` |
| `whisper-tiny-lora-1110-adapter_model.safetensors` | `a9914f62f74199ee19948e5db0ba9a6eb077726d4c02cceeba64c4056c63130e` |
| `whisper-tiny-lora-adapter_model.safetensors` | `361f4198878b72b400949504a9613e91d430f546f8582b73fa4a5481dccbc0e7` |
