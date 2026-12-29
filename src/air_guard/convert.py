"""Turn the LoRA adapter into models that run on Apple Silicon.

    python -m air_guard.convert --adapter models/best_adapter_v2 --out models/slm_v2

Merges the adapter into the base model, then writes <out>_fp16, <out>_8bit and <out>_4bit.
Each folder includes guard_config.json, so the prompt always matches training.
"""

import argparse
import json
import shutil
import tempfile
from pathlib import Path


def merge(adapter: Path, out: Path) -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    config = json.loads((adapter / "guard_config.json").read_text())
    base = AutoModelForCausalLM.from_pretrained(
        config["base_model"], revision=config["base_revision"], dtype=torch.float32)
    PeftModel.from_pretrained(base, str(adapter)).merge_and_unload().save_pretrained(out)
    AutoTokenizer.from_pretrained(adapter).save_pretrained(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    from mlx_lm import convert

    with tempfile.TemporaryDirectory() as folder:
        merged = Path(folder) / "merged"
        merge(args.adapter, merged)
        for name, options in {
            "fp16": {"dtype": "float16"},
            "8bit": {"quantize": True, "q_bits": 8, "q_group_size": 64, "dtype": "float16"},
            "4bit": {"quantize": True, "q_bits": 4, "q_group_size": 64, "dtype": "float16"},
        }.items():
            target = args.out.with_name(f"{args.out.name}_{name}")
            if target.exists():
                raise SystemExit(f"{target} already exists. Move or delete it first.")
            convert(str(merged), mlx_path=str(target), **options)
            shutil.copy(args.adapter / "guard_config.json", target)
            print(f"{target}: {(target / 'model.safetensors').stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
