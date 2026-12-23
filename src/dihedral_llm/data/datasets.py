"""Dataset loading for TinyStories and larger free corpora."""

from __future__ import annotations

from typing import Dict, Iterator, List, Optional

import torch
from torch.utils.data import IterableDataset


DATASET_ALIASES = {
    "tinystories": ("roneneldan/TinyStories", None, "text"),
    "fineweb-edu": ("HuggingFaceFW/fineweb-edu", "sample-10BT", "text"),
    "openhermes": ("teknium/OpenHermes-2.5", None, "conversations"),
}


def _openhermes_to_text(example: Dict) -> str:
    turns = example.get("conversations") or example.get("conversation") or []
    parts = []
    for turn in turns:
        role = turn.get("from") or turn.get("role") or "user"
        value = turn.get("value") or turn.get("content") or ""
        parts.append(f"{role}: {value}")
    return "\n".join(parts)


class PackedTokenStream(IterableDataset):
    """Pack tokenized documents into fixed-length causal LM blocks."""

    def __init__(
        self,
        dataset_name: str,
        tokenizer,
        seq_len: int,
        split: str = "train",
        streaming: bool = True,
        max_docs: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.dataset_name = dataset_name
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.split = split
        self.streaming = streaming
        self.max_docs = max_docs

    def _load(self):
        from datasets import load_dataset

        key = self.dataset_name.lower()
        if key not in DATASET_ALIASES:
            raise ValueError(f"unknown dataset {self.dataset_name}; choose from {list(DATASET_ALIASES)}")
        path, config, _ = DATASET_ALIASES[key]
        kwargs = {"split": self.split, "streaming": self.streaming}
        if config:
            return load_dataset(path, config, **kwargs)
        return load_dataset(path, **kwargs)

    def _texts(self) -> Iterator[str]:
        data = self._load()
        key = self.dataset_name.lower()
        n = 0
        for example in data:
            if key == "openhermes":
                text = _openhermes_to_text(example)
            else:
                text = example.get("text") or example.get("story") or ""
            if text:
                yield text
                n += 1
                if self.max_docs is not None and n >= self.max_docs:
                    break

    def __iter__(self) -> Iterator[Dict[str, torch.Tensor]]:
        buf: List[int] = []
        eos = self.tokenizer.eos_token_id
        bos = self.tokenizer.bos_token_id
        for text in self._texts():
            ids = self.tokenizer.encode(text, add_special_tokens=False)
            if bos is not None:
                ids = [bos] + ids
            if eos is not None:
                ids = ids + [eos]
            buf.extend(ids)
            while len(buf) >= self.seq_len + 1:
                block = buf[: self.seq_len + 1]
                buf = buf[self.seq_len :]
                x = torch.tensor(block[:-1], dtype=torch.long)
                # Hugging Face convention: labels == input_ids. The model shifts
                # once inside forward(), so logits[t] is scored against token t+1.
                yield {"input_ids": x, "labels": x.clone()}


def collate_batch(examples: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    return {
        "input_ids": torch.stack([ex["input_ids"] for ex in examples], dim=0),
        "labels": torch.stack([ex["labels"] for ex in examples], dim=0),
    }
