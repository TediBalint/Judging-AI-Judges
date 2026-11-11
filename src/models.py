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

    tokenizer = AutoTokenizer.from_pretrained(model_cfg["id"], trust_remote_code=trust)
    model = model_cls.from_pretrained(model_cfg["id"], **kwargs).eval()
    return model, tokenizer
