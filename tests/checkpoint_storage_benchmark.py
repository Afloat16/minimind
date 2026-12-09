"""Measure default MiniMind checkpoint bytes: python tests/checkpoint_storage_benchmark.py."""
import json
from pathlib import Path
import sys
import tempfile

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from trainer.trainer_utils import lm_checkpoint


def main():
    torch.set_num_threads(1)
    torch.manual_seed(37)
    config = MiniMindConfig()
    model = MiniMindForCausalLM(config)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    with tempfile.TemporaryDirectory(prefix="mini-checkpoint-", dir=Path.cwd()) as path:
        lm_checkpoint(config, model=model, optimizer=optimizer, save_dir=path)
        weights = Path(path) / "full_sft_768.pth"
        resume = Path(path) / "full_sft_768_resume.pth"
        state = torch.load(weights, map_location="cpu", weights_only=True)
        embedding, head = state["model.embed_tokens.weight"], state["lm_head.weight"]
        print(json.dumps({
            "parameters": sum(p.numel() for p in model.parameters()),
            "inference_file_bytes": weights.stat().st_size,
            "resume_file_bytes": resume.stat().st_size,
            "embedding_payload_bytes": embedding.numel() * embedding.element_size(),
            "tied_storage_preserved": embedding.untyped_storage().data_ptr() == head.untyped_storage().data_ptr(),
            "saved_tied_values_equal": torch.equal(embedding, head),
            "source_dtype_unchanged": str(model.lm_head.weight.dtype),
        }))


if __name__ == "__main__":
    main()
