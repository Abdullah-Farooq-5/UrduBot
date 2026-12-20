"""Load only Qwen's tokenizer and model configuration, pinned to the same revision."""
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
MODEL = "Qwen/Qwen2.5-0.5B"
REVISION = "060db6499f32faf8b98477b0a26969ef7d8b9987"
CACHE = ROOT / ".cache" / REVISION


def asset(name):
    path = CACHE / name
    if not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        with urlopen(f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}", timeout=90) as resp:
            data = resp.read()
        json.loads(data)
        path.write_bytes(data)
    return path


def load():
    config = json.loads(asset("config.json").read_bytes())
    tokenizer = Tokenizer.from_file(str(asset("tokenizer.json")))
    if tokenizer.token_to_id("<|endoftext|>") != config["eos_token_id"]:
        raise ValueError("Document boundary mismatch")
    return config, tokenizer


def parameters(c):
    """Count distinct Qwen2 weights including Q/K/V biases and tied embeddings."""
    width = c["hidden_size"]
    kv = c["num_key_value_heads"] * (width // c["num_attention_heads"])
    layers = c["num_hidden_layers"]
    qkv = (width + 1) * (width + 2 * kv)
    out = width * width
    mlp = 3 * width * c["intermediate_size"]
    return {
        "embedding_and_output": width * c["vocab_size"] * (1 if c["tie_word_embeddings"] else 2),
        "attention": layers * (qkv + out),
        "feed_forward": layers * mlp,
        "normalization": (2 * layers + 1) * width,
    }


if __name__ == "__main__":
    config, tok = load()
    counts = parameters(config)
    print(counts, sum(counts.values()))
    print("Tokenizer size including added tokens", tok.get_vocab_size())
    for name in ["config.json", "tokenizer.json"]:
        print(name, hashlib.sha256(asset(name).read_bytes()).hexdigest())
    for s in ["پاکستان", "پاکستان کا دارالحکومت اسلام آباد ہے۔", "The capital of Pakistan is Islamabad.", "کتاب", " book"]:
        print(s, tok.encode(s, add_special_tokens=False).ids)
