"""HuggingFace model loading shared by the transformers-based judges (imports are lazy)."""


def get_device(requested="auto"):
    import torch

    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return requested


def quantization_config(quantization):
    """`none`/null, `4bit` or `8bit` -> a BitsAndBytesConfig (or None)."""
    if quantization in (None, "none", False):
        return None
    import torch
    from transformers import BitsAndBytesConfig

    if quantization == "4bit":
        return BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
    if quantization == "8bit":
        return BitsAndBytesConfig(load_in_8bit=True)
    raise ValueError(f"Unknown quantization: {quantization!r} (use none, 4bit or 8bit)")


def torch_dtype(name):
    import torch

    return {"auto": "auto", "bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[name]


def load_hf_model(model_cfg, auto_class="AutoModelForCausalLM"):
    """Load (model, tokenizer) from a config `model:` section: id, quantization, dtype, trust_remote_code."""
    import transformers
    from transformers import AutoTokenizer

    model_cls = getattr(transformers, auto_class)
    trust = bool(model_cfg.get("trust_remote_code", False))
    kwargs = {"device_map": model_cfg.get("device_map", "auto"), "trust_remote_code": trust}
    quant = quantization_config(model_cfg.get("quantization"))
    if quant is not None:
        kwargs["quantization_config"] = quant
    if model_cfg.get("dtype"):
        kwargs["torch_dtype"] = torch_dtype(model_cfg["dtype"])

    if trust:
        # transformers 5 no longer gives every config a default pad_token_id; older remote code (Qwen2.5-Math-PRM's
        # Qwen2RM) reads config.pad_token_id directly. None reproduces the transformers 4 default.
        from transformers import AutoConfig

        config = AutoConfig.from_pretrained(model_cfg["id"], trust_remote_code=True)
        if "pad_token_id" not in config.to_dict():
            config.pad_token_id = None
        kwargs["config"] = config

    tokenizer = AutoTokenizer.from_pretrained(model_cfg["id"], trust_remote_code=trust)
    model = model_cls.from_pretrained(model_cfg["id"], **kwargs).eval()
    if trust:
        fixed = fix_uninitialized_rotary(model)
        if fixed:
            print(f"Re-initialized {fixed} rotary embedding(s) left empty by meta-device loading")
    return model, tokenizer


def fix_uninitialized_rotary(model):
    """Recompute old-style remote-code rotary embeddings (attributes dim/base, non-persistent inv_freq + cos/sin
    cache buffers, e.g. Qwen2.5-Math-PRM's Qwen2RotaryEmbedding). transformers 5 builds the model on the meta device,
    so these buffers (computed in __init__, not stored in the checkpoint) come out as zeros (or uninitialized memory in
    CPU-offloaded layers) -> no position information and broken scores. Recomputed exactly as the original __init__ does (on CPU, float32), then moved back."""
    import torch

    fixed = 0
    for module in model.modules():
        inv = getattr(module, "inv_freq", None)
        if not (isinstance(inv, torch.Tensor) and hasattr(module, "dim") and hasattr(module, "base")):
            continue
        expected = 1.0 / (module.base ** (torch.arange(0, module.dim, 2, dtype=torch.int64).float() / module.dim))
        if inv.is_meta or inv.shape != expected.shape or not torch.equal(inv.detach().float().cpu(), expected):
            device = inv.device if not inv.is_meta else "cpu"
            module.inv_freq = expected
            if hasattr(module, "_set_cos_sin_cache"):
                module._set_cos_sin_cache(seq_len=module.max_position_embeddings, device="cpu", dtype=torch.get_default_dtype())
                module.cos_cached, module.sin_cached = module.cos_cached.to(device), module.sin_cached.to(device)
            module.inv_freq = module.inv_freq.to(device)
            fixed += 1
    return fixed


TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja")


def patched_tokenizer_dir(repo_id, tokenizer_class):
    """Local copy of a repo's tokenizer files with `tokenizer_class` replaced; returns the directory (pass it to vLLM
    as `tokenizer=`). Needed for DeepSeek-R1-0528-Qwen3-8B: its config says LlamaTokenizerFast, which transformers 5
    turns into a Metaspace tokenizer that drops every space and newline ("Theresponseisgood"); the byte-level BPE in
    tokenizer.json is only used as-is by PreTrainedTokenizerFast."""
    import json
    import shutil
    from pathlib import Path

    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import EntryNotFoundError

    target = Path.home() / ".cache" / "judging_ai_judges" / "tokenizers" / f"{repo_id.replace('/', '--')}--{tokenizer_class}"
    target.mkdir(parents=True, exist_ok=True)
    for name in TOKENIZER_FILES:
        try:
            shutil.copy(hf_hub_download(repo_id, name), target / name)
        except EntryNotFoundError:
            continue
    config_path = target / "tokenizer_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["tokenizer_class"] = tokenizer_class
    config_path.write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    return str(target)
