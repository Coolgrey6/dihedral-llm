"""End-to-end verification of zero-140GB fast packed loader and OpenAI SSE serving server."""

from __future__ import annotations

import json
import sys
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file
from transformers import LlamaConfig, LlamaForCausalLM

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_ROOT / "scripts"))

from dihedral_llm.quant import (
    load_packed_causal_lm,
    pack_model_linear_weights,
    save_packed_e8_layers,
)
from dihedral_serve import DihedralServingEngine, make_handler


class _TinyTokenizer:
    """Minimal deterministic tokenizer supporting both generate() and TextIteratorStreamer."""

    def __init__(self, vocab_size: int = 256) -> None:
        self.vocab_size = vocab_size
        self.eos_token_id = 2
        self.pad_token_id = 0
        self.unk_token_id = 1
        self.chat_template = None

    def __call__(self, text: str, return_tensors: str = "pt"):
        ids = [10 + (ord(ch) % (self.vocab_size - 20)) for ch in (text or "hi")[:16]]
        if not ids:
            ids = [10, 11]
        t = torch.tensor([ids], dtype=torch.long)
        return {"input_ids": t, "attention_mask": torch.ones_like(t)}

    def encode(self, text: str, add_special_tokens: bool = False):
        return [10 + (ord(ch) % (self.vocab_size - 20)) for ch in text]

    def decode(self, token_ids, skip_special_tokens: bool = True) -> str:
        if hasattr(token_ids, "tolist"):
            token_ids = token_ids.tolist()
        if isinstance(token_ids, int):
            token_ids = [token_ids]
        chars = []
        for tid in token_ids:
            if skip_special_tokens and tid in (0, 1, 2):
                continue
            chars.append(chr(97 + (int(tid) % 26)))
        return "".join(chars)

    def convert_tokens_to_ids(self, token: str) -> int:
        return self.unk_token_id


def _build_tiny_llama() -> LlamaForCausalLM:
    torch.manual_seed(42)
    cfg = LlamaConfig(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
        tie_word_embeddings=False,
    )
    model = LlamaForCausalLM(cfg).eval()
    return model


def _save_sharded_base(model: LlamaForCausalLM, out_dir: Path) -> None:
    """Save model into 3 safetensors shards so shard-2 holds ONLY linear layers."""
    out_dir.mkdir(parents=True, exist_ok=True)
    model.config.save_pretrained(str(out_dir))

    sd = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    shard1 = {}
    shard2 = {}
    shard3 = {}
    for k, v in sd.items():
        if "embed_tokens" in k:
            shard1[k] = v
        elif "lm_head" in k or k == "model.norm.weight":
            shard3[k] = v
        else:
            shard2[k] = v

    save_file(shard1, str(out_dir / "model-00001-of-00003.safetensors"))
    save_file(shard2, str(out_dir / "model-00002-of-00003.safetensors"))
    save_file(shard3, str(out_dir / "model-00003-of-00003.safetensors"))

    weight_map = {}
    for k in shard1:
        weight_map[k] = "model-00001-of-00003.safetensors"
    for k in shard2:
        weight_map[k] = "model-00002-of-00003.safetensors"
    for k in shard3:
        weight_map[k] = "model-00003-of-00003.safetensors"

    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}, indent=2),
        encoding="utf-8",
    )


def test_fast_packed_loader_skips_linear_shards_and_matches_logits(tmp_path: Path) -> None:
    base_dir = tmp_path / "sharded_base"
    packed_dir = tmp_path / "packed_e8p"
    cache_dir = tmp_path / "cache"

    ref_model = _build_tiny_llama()
    _save_sharded_base(ref_model, base_dir)

    # Pack with RMSNorm folding ON (exact Pass 7 configuration)
    pack_model_linear_weights(
        ref_model,
        bits=4,
        group_size=64,
        codec="e8p",
        fold_rmsnorm=True,
        fuse_projections=False,
        verbose=False,
    )
    save_packed_e8_layers(ref_model, str(packed_dir), metadata={"bits": 4})

    # Delete the middle linear-weights shard to PROVE load_packed_causal_lm never touches it!
    (base_dir / "model-00002-of-00003.safetensors").unlink()

    fast_model, info = load_packed_causal_lm(
        base_model=str(base_dir),
        packed_dir=str(packed_dir),
        device="cpu",
        dtype=torch.float32,
        fuse=True,
        cache_dir=str(cache_dir),
    )

    assert info["bits"] == 4
    assert "selective_shards" in info["non_linear_source"]
    assert all(not p.is_meta for p in fast_model.parameters())
    assert all(not b.is_meta for b in fast_model.buffers())

    # Compare logits against reference packed model
    inp = torch.tensor([[10, 22, 35, 48, 61]], dtype=torch.long)
    with torch.no_grad():
        ref_logits = ref_model(input_ids=inp).logits
        fast_logits = fast_model(input_ids=inp).logits
    max_diff = (ref_logits - fast_logits).abs().max().item()
    assert max_diff < 1e-4, f"Logit mismatch between ref and fast loader: {max_diff}"

    # Verify second load hits the cached non_linear.safetensors (even if ALL base shards are deleted!)
    (base_dir / "model-00001-of-00003.safetensors").unlink()
    (base_dir / "model-00003-of-00003.safetensors").unlink()
    cached_model, info2 = load_packed_causal_lm(
        base_model=str(base_dir),
        packed_dir=str(packed_dir),
        device="cpu",
        dtype=torch.float32,
        fuse=True,
        cache_dir=str(cache_dir),
    )
    assert info2["non_linear_source"].endswith(".safetensors")
    with torch.no_grad():
        cached_logits = cached_model(input_ids=inp).logits
    assert (fast_logits - cached_logits).abs().max().item() < 1e-5


def test_fast_packed_loader_with_bundled_non_linear(tmp_path: Path) -> None:
    base_dir = tmp_path / "base_cfg_only"
    packed_dir = tmp_path / "packed_bundled"
    ref_model = _build_tiny_llama()
    base_dir.mkdir(parents=True, exist_ok=True)
    ref_model.config.save_pretrained(str(base_dir))

    pack_model_linear_weights(
        ref_model,
        bits=3,
        group_size=64,
        codec="e8p",
        fold_rmsnorm=True,
        fuse_projections=False,
        verbose=False,
    )
    manifest = save_packed_e8_layers(
        ref_model, str(packed_dir), metadata={"bits": 3}, save_non_linear=True
    )
    assert manifest["non_linear_file"] == "non_linear.safetensors"

    # Base dir has ONLY config.json — zero weight shards at all!
    fast_model, info = load_packed_causal_lm(
        base_model=str(base_dir),
        packed_dir=str(packed_dir),
        device="cpu",
        dtype=torch.float32,
        fuse=True,
    )
    assert info["bits"] == 3
    assert info["non_linear_source"].endswith("non_linear.safetensors")
    inp = torch.tensor([[12, 19, 25]], dtype=torch.long)
    with torch.no_grad():
        diff = (ref_model(input_ids=inp).logits - fast_model(input_ids=inp).logits).abs().max().item()
    assert diff < 1e-4


def test_dihedral_serve_auth_json_and_sse_streaming() -> None:
    model = _build_tiny_llama()
    pack_model_linear_weights(
        model,
        bits=4,
        group_size=64,
        codec="e8p",
        fold_rmsnorm=True,
        fuse_projections=True,
        verbose=False,
    )
    tok = _TinyTokenizer(vocab_size=256)
    engine = DihedralServingEngine(
        model=model,
        tokenizer=tok,
        model_id="meta-llama/Llama-3.3-70B-Instruct",
        device=torch.device("cpu"),
        bits=4,
        model_aliases=["llama-3.3-70b-dihedral-e8"],
    )

    api_key = "vllm_test_secret_token"
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(engine, api_key=api_key))
    port = server.server_address[1]
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{port}"

    try:
        # 1. /health works without auth
        with urllib.request.urlopen(f"{base}/health", timeout=5) as resp:
            assert resp.status == 200
            h = json.loads(resp.read().decode("utf-8"))
            assert h["status"] == "ok"
            assert h["weight_bits"] == 4

        # 2. /v1/models rejects missing / wrong Bearer auth
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(f"{base}/v1/models", timeout=5)
        assert exc_info.value.code == 401

        req_models = urllib.request.Request(
            f"{base}/v1/models",
            headers={"Authorization": f"Bearer {api_key}"},
        )
        with urllib.request.urlopen(req_models, timeout=5) as resp:
            mdata = json.loads(resp.read().decode("utf-8"))
            ids = [d["id"] for d in mdata["data"]]
            assert "meta-llama/Llama-3.3-70B-Instruct" in ids
            assert "llama-3.3-70b-dihedral-e8" in ids

        # 3. Non-streaming POST /v1/chat/completions
        body = json.dumps(
            {
                "model": "llama-3.3-70b-dihedral-e8",
                "messages": [{"role": "user", "content": "Hello"}],
                "max_tokens": 6,
                "temperature": 0.0,
                "stream": False,
            }
        ).encode("utf-8")
        req_chat = urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=body,
            method="POST",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req_chat, timeout=15) as resp:
            assert resp.status == 200
            cdata = json.loads(resp.read().decode("utf-8"))
            assert cdata["object"] == "chat.completion"
            assert cdata["choices"][0]["message"]["role"] == "assistant"
            assert cdata["usage"]["completion_tokens"] >= 1
            assert "tok_s" in cdata["dihedral_telemetry"]

        # 4. Streaming SSE POST /v1/chat/completions with include_usage=True
        stream_body = json.dumps(
            {
                "model": "llama-3.3-70b-dihedral-e8",
                "messages": [{"role": "user", "content": "Stream test"}],
                "max_tokens": 6,
                "temperature": 0.0,
                "stream": True,
                "stream_options": {"include_usage": True},
            }
        ).encode("utf-8")
        req_stream = urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=stream_body,
            method="POST",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req_stream, timeout=15) as resp:
            assert resp.status == 200
            assert "text/event-stream" in resp.headers.get("Content-Type", "")
            raw_sse = resp.read().decode("utf-8")

        events = [line[6:] for line in raw_sse.splitlines() if line.startswith("data: ")]
        assert events[-1] == "[DONE]"
        parsed = [json.loads(e) for e in events[:-1]]
        assert parsed[0]["object"] == "chat.completion.chunk"
        assert parsed[0]["choices"][0]["delta"].get("role") == "assistant"
        assert any(
            c["choices"] and c["choices"][0].get("finish_reason") in ("stop", "length")
            for c in parsed
        )
        usage_chunks = [c for c in parsed if "usage" in c]
        assert len(usage_chunks) == 1
        assert "dihedral_telemetry" in usage_chunks[0]

        # 5. Streaming SSE POST /v1/completions
        cmpl_body = json.dumps(
            {
                "prompt": "Hello world",
                "max_tokens": 5,
                "temperature": 0.0,
                "stream": True,
            }
        ).encode("utf-8")
        req_cmpl = urllib.request.Request(
            f"{base}/v1/completions",
            data=cmpl_body,
            method="POST",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req_cmpl, timeout=15) as resp:
            assert resp.status == 200
            raw_cmpl_sse = resp.read().decode("utf-8")
        assert "data: [DONE]" in raw_cmpl_sse

        # 6. /v1/metrics reflects cumulative telemetry
        req_metrics = urllib.request.Request(
            f"{base}/v1/metrics",
            headers={"Authorization": f"Bearer {api_key}"},
        )
        with urllib.request.urlopen(req_metrics, timeout=5) as resp:
            m = json.loads(resp.read().decode("utf-8"))
            assert m["total_requests"] == 3
            assert m["total_completion_tokens"] >= 3
            assert m["estimated_kwh_saved"] >= 0.0
    finally:
        server.shutdown()
        server.server_close()


def test_resolve_packed_dir_falls_back_to_non_gptq_subdir(tmp_path: Path, monkeypatch) -> None:
    import argparse
    import huggingface_hub
    from dihedral_serve import _resolve_packed_dir

    args = argparse.Namespace(
        packed_dir="",
        packed_repo="you-are-ok-enough/Qwen3-32B-Dihedral-E8P",
        packed_subdir="",
        bits=3,
        cache_dir=str(tmp_path),
    )

    class _FakeHfApi:
        def __init__(self, token=None) -> None:
            pass

        def list_repo_files(self, repo_id: str):
            assert repo_id == args.packed_repo
            return ["README.md", "e8p_3b/e8p_manifest.json", "e8p_3b/e8p_layers.safetensors"]

    called = {}

    def _fake_snapshot_download(repo_id, allow_patterns, local_dir, token=None):
        called["allow_patterns"] = allow_patterns
        d = Path(local_dir) / "e8p_3b"
        d.mkdir(parents=True, exist_ok=True)
        (d / "e8p_manifest.json").write_text("{}")
        return local_dir

    monkeypatch.setattr(huggingface_hub, "HfApi", _FakeHfApi)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", _fake_snapshot_download)

    out = _resolve_packed_dir(args, token=None)
    assert called["allow_patterns"] == ["e8p_3b/*"]
    assert out.endswith("e8p_3b")
