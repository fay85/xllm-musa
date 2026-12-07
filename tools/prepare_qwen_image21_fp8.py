# Copyright 2026 The xLLM Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Prepare the xLLM component layout for the Unsloth Qwen-Image 2.1 FP8 release."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.logger import logger

WEIGHTS = {
    "transformer": ("Qwen-Image-2.1-FP8.safetensors", 7122877560),
    "text_encoder": ("Qwen-Image-2.1-text_encoder-FP8.safetensors", 9394530592),
    "vae": ("vae/qwen_image_2.1_vae_bf16.safetensors", 675508656),
}
METADATA_DIRS = ("processor", "scheduler")


def _prepare(weights_root: Path, metadata_root: Path, output: Path) -> None:
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    model_index = json.loads((metadata_root / "model_index.json").read_text())
    if model_index.get("_class_name") != "QwenImage21Pipeline":
        raise ValueError("Expected Qwen-Image 2.1 metadata")
    model_index["_xllm_weight_format"] = "qwen_image_21_unsloth_fp8"
    weights: dict[str, Path] = {}
    for component, (relative_file, size) in WEIGHTS.items():
        path = (weights_root / relative_file).resolve(strict=True)
        if not path.is_file() or path.stat().st_size != size:
            raise ValueError(f"Unexpected Qwen-Image 2.1 checkpoint size in {path}")
        weights[component] = path

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".qwen-image21-", dir=output.parent) as staging:
        model = Path(staging) / "model"
        model.mkdir()
        for component in METADATA_DIRS:
            shutil.copytree(metadata_root / component, model / component)
        for component, path in weights.items():
            folder = model / component
            folder.mkdir()
            shutil.copyfile(metadata_root / component / "config.json", folder / "config.json")
            (folder / path.name).symlink_to(path)
        (model / "model_index.json").write_text(json.dumps(model_index, indent=2) + "\n")
        model.rename(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True, help="Unsloth FP8 snapshot")
    parser.add_argument("--metadata", type=Path, required=True, help="Official Qwen-Image 2.1 config snapshot")
    parser.add_argument("--output", type=Path, required=True, help="New xLLM model directory")
    args = parser.parse_args()
    output = args.output.absolute()
    _prepare(args.weights, args.metadata, output)
    logger.info("Prepared Qwen-Image 2.1 model layout at %s", output)


if __name__ == "__main__":
    main()
