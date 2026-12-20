"""Create a private, portable Urdu sample for the two CPT experiments."""
import argparse
from array import array
import hashlib
import itertools
import json
import os
from pathlib import Path
import sys
from zipfile import ZipFile, ZIP_DEFLATED

os.environ.setdefault("RAYON_NUM_THREADS", "4")
from prepare_urdu import sha256
from qwen import MODEL, REVISION, ROOT, asset, load

# Assignment 1 already shuffled whole documents with seed 1337.
# 20,000 blocks at 256 tokens, up to 80% Urdu. Validation uses a separate split.
BUDGETS = {"train": 4_096_000, "val": 65_536}


def sample(path, tokenizer, eos, limit):
    ids = array("I")
    if ids.itemsize != 4:
        raise RuntimeError("Expected 32-bit unsigned ints")
    count = 0
    with path.open("rb") as f:
        while rows := list(itertools.islice(f, 64)):
            texts = [json.loads(line)["text"] for line in rows]
            for encoded in tokenizer.encode_batch_fast(texts, add_special_tokens=False):
                ids.extend(encoded.ids)
                ids.append(eos)
                count += 1
                if len(ids) >= limit:
                    if ids.count(eos) != count or max(ids) > eos:
                        raise ValueError("Unexpected special token in source")
                    if sys.byteorder != "little":
                        ids.byteswap()
                    return ids.tobytes(), count
    raise ValueError(f"Too few tokens in {path}")


def pack(source, output):
    config, tokenizer = load()
    eos = config["eos_token_id"]
    inputs = json.loads((source / "manifest.json").read_bytes())["splits"]
    report = dict(model=MODEL, revision=REVISION, dtype="<u4", eos=eos,
                  tokenizer_sha256=sha256(asset("tokenizer.json")), splits={})
    blobs = {}
    for name, limit in BUDGETS.items():
        path = source / (name + ".jsonl")
        checksum = sha256(path)
        if checksum != inputs[name]["output_sha256"]:
            raise ValueError(f"Unexpected input hash for {name}")
        blob, count = sample(path, tokenizer, eos, limit)
        blobs[name] = blob
        report["splits"][name] = dict(documents=count, tokens=len(blob)//4,
            source_sha256=checksum, sha256=hashlib.sha256(blob).hexdigest())
        print(name, count, "documents,", len(blob)//4, "tokens")
    output.parent.mkdir(exist_ok=True, parents=True)
    with ZipFile(output, "x", compression=ZIP_DEFLATED) as z:
        for name, blob in blobs.items():
            z.writestr(name + ".bin", blob)
        z.writestr("manifest.json", json.dumps(report, indent=2))
    print("Private file:", output, output.stat().st_size, "bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "data/urdu")
    parser.add_argument("--out", type=Path, default=ROOT / "data/urdubot-private.zip")
    args = parser.parse_args()
    pack(args.source, args.out)
