"""Small, randomly initialized Idefics3 checkpoint; no pretrained artifacts."""

from pathlib import Path


def make_vision(folder: Path) -> Path:
    import torch
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import (
        Idefics3Config,
        Idefics3ForConditionalGeneration,
        Idefics3ImageProcessor,
        Idefics3Processor,
        TokenizersBackend,
    )

    special = [
        "<unk>",
        "<|im_start|>",
        "<|im_end|>",
        "<image>",
        "<fake_token_around_image>",
        "<global-img>",
        "<end_of_utterance>",
    ]
    words = "User : What color ? red blue . Answer with just the letter Assistant".split()
    vocab = {word: i for i, word in enumerate([*special, *"ABCDEFGH", *words])}
    backend = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    backend.add_special_tokens(special)
    tokenizer = TokenizersBackend(tokenizer_object=backend, unk_token="<unk>")
    processor = Idefics3Processor(
        Idefics3ImageProcessor(max_image_size={"longest_edge": 16}, do_image_splitting=False),
        tokenizer,
        image_seq_len=4,
    )
    config = Idefics3Config(
        image_token_id=vocab["<image>"],
        scale_factor=2,
        vision_config={
            "image_size": 16,
            "patch_size": 4,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_attention_heads": 2,
            "num_hidden_layers": 1,
        },
        text_config={
            "model_type": "llama",
            "vocab_size": len(vocab),
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "num_hidden_layers": 2,
            "pad_token_id": 2,
            "tie_word_embeddings": False,
        },
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(12)
        model = Idefics3ForConditionalGeneration(config)
    model.save_pretrained(folder)
    processor.save_pretrained(folder)
    return folder
