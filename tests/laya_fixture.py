"""Synthetic Laya 0.6 checkpoint for offline CPU/eager integration tests."""

from pathlib import Path

MAX_LEN = 64


def make_laya(folder: Path, *, modern: bool = False) -> Path:
    """Write random weights and a tiny vocabulary to a new or empty temp directory.

    Pass the returned path to ``laya.Agent(str(path), device="cpu", backend="eager")``.
    This fixture exercises checkpoint and inference contracts, not decision quality.
    """
    import torch
    from laya.common import DecisionModel
    from laya.train import save_checkpoint
    from transformers import BertConfig, BertModel, BertTokenizer

    folder = folder.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    if any(folder.iterdir()):
        raise ValueError("Laya fixture needs an empty directory")

    tokens = (
        "[PAD] [UNK] [CLS] [SEP] [MASK] : . ! ? "
        "choice question choose a category billing shipping other invoice payment "
        "order delivery anything else my arrived where is lamp"
    ).split()
    tokenizer = BertTokenizer(vocab={token: i for i, token in enumerate(tokens)})
    if modern:
        from transformers import ModernBertConfig, ModernBertModel

    encoder_cls, model_cls = (
        (ModernBertConfig, ModernBertModel) if modern else (BertConfig, BertModel)
    )
    encoder = encoder_cls(
        vocab_size=len(tokenizer),
        hidden_size=16,
        num_hidden_layers=2 if modern else 1,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=MAX_LEN,
        pad_token_id=tokenizer.pad_token_id,
    )
    config = {
        "encoder": encoder.model_type,  # The saved encoder/ and tokenizer/ directories take precedence.
        "head_layers": 1,
        "act_costs": {},
        "max_len": MAX_LEN,
        "head_max_len": 40,
    }
    # build_model(pretrained=False) skips initialization; build an initialized encoder and head.
    # Preserve the caller's CPU RNG without touching any accelerator RNGs.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(0)
        model = DecisionModel(model_cls(encoder), head_layers=1, n_act=1)
    save_checkpoint(model, tokenizer, config, str(folder))
    return folder
