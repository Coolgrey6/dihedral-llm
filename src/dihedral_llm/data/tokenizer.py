"""Tokenizer helpers: train a small BPE or load GPT-2."""

from __future__ import annotations

import json
import os
from typing import Iterable, List, Optional

from transformers import AutoTokenizer, PreTrainedTokenizerFast


SPECIALS = ["<pad>", "<bos>", "<eos>", "<unk>"]


def train_bpe_tokenizer(
    texts: Iterable[str],
    vocab_size: int,
    out_dir: str,
) -> PreTrainedTokenizerFast:
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers, processors, decoders

    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, special_tokens=SPECIALS, min_frequency=2)
    tokenizer.train_from_iterator(texts, trainer=trainer)
    tokenizer.post_processor = processors.ByteLevel(trim_offsets=False)
    tokenizer.decoder = decoders.ByteLevel()
    os.makedirs(out_dir, exist_ok=True)
    tok_path = os.path.join(out_dir, "tokenizer.json")
    tokenizer.save(tok_path)
    fast = PreTrainedTokenizerFast(
        tokenizer_file=tok_path,
        unk_token="<unk>",
        pad_token="<pad>",
        bos_token="<bos>",
        eos_token="<eos>",
    )
    fast.save_pretrained(out_dir)
    meta = {"vocab_size": fast.vocab_size, "kind": "bpe"}
    with open(os.path.join(out_dir, "tokenizer_meta.json"), "w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2)
    return fast


def load_tokenizer(path_or_name: str) -> PreTrainedTokenizerFast:
    if os.path.isdir(path_or_name) or os.path.isfile(path_or_name):
        try:
            tok = AutoTokenizer.from_pretrained(path_or_name)
        except ValueError:
            tok_file = os.path.join(path_or_name, "tokenizer.json") if os.path.isdir(path_or_name) else path_or_name
            tok = PreTrainedTokenizerFast(
                tokenizer_file=tok_file,
                pad_token="<pad>",
                bos_token="<bos>",
                eos_token="<eos>",
                unk_token="<unk>",
            )
    elif path_or_name in {"gpt2", "openai-community/gpt2"}:
        tok = AutoTokenizer.from_pretrained("gpt2")
    else:
        tok = AutoTokenizer.from_pretrained(path_or_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def encode_texts(tokenizer, texts: List[str], max_length: int) -> List[List[int]]:
    encoded = []
    bos = tokenizer.bos_token_id
    eos = tokenizer.eos_token_id
    for text in texts:
        ids = tokenizer.encode(text, add_special_tokens=False)
        if bos is not None:
            ids = [bos] + ids
        if eos is not None:
            ids = ids + [eos]
        encoded.append(ids[:max_length])
    return encoded
