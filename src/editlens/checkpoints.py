"""Resolve the two immutable checkpoints in the standard Hugging Face cache."""

from dataclasses import dataclass
from pathlib import Path

from huggingface_hub import hf_hub_download
from huggingface_hub.errors import (
    HfHubHTTPError,
    LocalTokenNotFoundError,
)


@dataclass(frozen=True)
class Checkpoint:
    repo: str
    revision: str
    files: tuple[str, ...]

    def resolve(self, *, offline: bool) -> Path:
        try:
            (directory,) = {
                Path(
                    hf_hub_download(
                        self.repo,
                        filename,
                        revision=self.revision,
                        local_files_only=offline,
                        token=not offline,
                    )
                ).parent
                for filename in self.files
            }
        except (LocalTokenNotFoundError, HfHubHTTPError):
            if offline:
                raise SystemExit(
                    f"Missing cached files for {self.repo}. Run uv run editlens download."
                ) from None
            # Hub can wrap a 403 in LocalEntryNotFoundError. Include access steps for both.
            raise SystemExit(
                f"Cannot download {self.repo}. Check the connection and account access.\n"
                f"Accept the terms at https://huggingface.co/{self.repo}\n"
                "Run uv run hf auth login or set HF_TOKEN with read access, then retry."
            ) from None
        return directory


BASE = Checkpoint(
    "meta-llama/Llama-3.2-3B",
    "13afe5124825b4f3751f836b40dafda64c1ed062",
    (
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "model.safetensors.index.json",
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
    ),
)
ADAPTER = Checkpoint(
    "pangram/editlens_Llama-3.2-3B",
    "b4a297be1d4c36a2a02c7709ae12f3c6626fae58",
    ("adapter_config.json", "adapter_model.safetensors"),
)
