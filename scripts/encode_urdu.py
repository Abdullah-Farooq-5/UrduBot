"""Write flat little-endian uint32 token streams, one Qwen EOS per document."""
import argparse
from array import array
import itertools
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("RAYON_NUM_THREADS", "4")
from prepare_urdu import PRIORITY, sha256, staged_output
from qwen import MODEL, REVISION, ROOT, asset, load


def encode(source, out, tokenizer, config, expected):
    if sha256(source) != expected["output_sha256"]:
        raise ValueError(f"Input differs from manifest: {source}")
    eos = config["eos_token_id"]
    docs = count = highest = 0
    with source.open("rb") as f, out.open("wb") as dest:
        while batch := list(itertools.islice(f, 128)):
            texts = [json.loads(row)["text"] for row in batch]
            encodings = tokenizer.encode_batch_fast(texts, add_special_tokens=False)
            buf = array("I")
            if buf.itemsize != 4:
                raise RuntimeError("This platform lacks 32-bit unsigned int")
            for enc in encodings:
                buf.extend(enc.ids)
                buf.append(eos)
            if buf.count(eos) != len(batch) or max(buf) >= config["vocab_size"]:
                raise ValueError("Unexpected boundary or out-of-range ID")
            highest = max(highest, max(buf))
            docs += len(batch)
            count += len(buf)
            if sys.byteorder != "little":
                buf.byteswap()
            buf.tofile(dest)
            if docs % 12800 == 0:
                print(source.stem, docs, count, flush=True)
    if docs != expected["kept_docs"] or out.stat().st_size != 4 * count:
        raise ValueError("Document count or byte count mismatch")
    return dict(documents=docs, tokens_including_eos=count, max_id=highest,
                source_sha256=expected["output_sha256"], sha256=sha256(out))


def build(data, destination):
    manifest = json.loads((data / "manifest.json").read_bytes())
    config, tokenizer = load()
    report = dict(model=MODEL, revision=REVISION, tokenizer_sha256=sha256(asset("tokenizer.json")),
                  dtype="<u4", eos=config["eos_token_id"], splits={})
    with staged_output(destination) as staging:
        for split in PRIORITY:
            info = encode(data / f"{split}.jsonl", staging / f"{split}.bin",
                          tokenizer, config, manifest["splits"][split])
            report["splits"][split] = info
            print(split, info, flush=True)
        (staging / "manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/urdu")
    parser.add_argument("--out", type=Path, default=ROOT / "data/tokens")
    args = parser.parse_args()
    build(args.data, args.out)
