"""Pack every retained Assignment 1 training document plus 30% WikiText-103 replay."""
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import zipfile
from urllib.request import urlopen

os.environ.setdefault("RAYON_NUM_THREADS", "4")
import numpy as np
import pyarrow.parquet as pq
from encode_urdu import encode
from qwen import MODEL, REVISION, ROOT, load

CACHE = ROOT / ".cache/full-cpt"
DEST = ROOT / "data/v5"
WIDTH = 512
UR_TOKENS = 194_863_037
UR_DOCS = 137_057
TRAIN_HASH = "ab8de2b4da10512cc744547c7622338241e67c5438b6931965f2aa9842daec6d"
WIKI = "https://huggingface.co/datasets/Salesforce/wikitext/resolve/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-103-raw-v1/"
SHARDS = [
    "74da360f23826045b3e6ac6375411fdb15f003030aa74f2596ed08b857cb9212",
    "ba090ac30dbf5461e8dcbdd1a1b8e6f3cf9c2c756d64f0c1220450acd514f720",
]


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def urdu(config, tok):
    src = ROOT / "data/urdu/train.jsonl"
    path = CACHE / "ur.bin"
    meta = CACHE / "ur.json"
    expected = dict(kept_docs=UR_DOCS, output_sha256=TRAIN_HASH)
    if meta.exists() and path.exists():
        info = json.loads(meta.read_bytes())
        if (info["source_sha256"] == TRAIN_HASH == sha(src) and sha(path) == info["sha256"]
                and info["tokens_including_eos"] == UR_TOKENS and info["documents"] == UR_DOCS):
            return path
    tmp = path.with_suffix(".tmp")
    info = encode(src, tmp, tok, config, expected)
    if info["tokens_including_eos"] != UR_TOKENS:
        raise ValueError("Unexpected Assignment 1 token count")
    tmp.replace(path)
    meta.write_text(json.dumps(info), encoding="utf8")
    print("Urdu", info, flush=True)
    return path


STEPS = math.ceil(UR_TOKENS / (14 * WIDTH))
EN_TOKENS = (20 * STEPS - math.ceil(UR_TOKENS / WIDTH)) * WIDTH
VAL = {"ur_val.bin":"fb3d5ae9ab704f286d8d6670c6a5174a6c16eca2435185ec355c53acb35ac90c",
       "en_val.bin":"57be52686145166013e0005854b0c5cc8f4e093ba3be5c8ae762eef031f8ce9e"}


def download(i):
    path = CACHE / f"train-{i:05d}-of-00002.parquet"
    if not path.is_file():
        temp = path.with_suffix(".part")
        with urlopen(WIKI+path.name, timeout=600) as response, temp.open("wb") as dest:
            shutil.copyfileobj(response,dest,1024*1024)
        if sha(temp) != SHARDS[i]:
            raise ValueError("WikiText download checksum mismatch")
        temp.replace(path)
    if sha(path) != SHARDS[i]:
        raise ValueError(f"Unexpected cached WikiText shard {path}")
    return path


def english(config,tok):
    path = CACHE / "en.bin"
    temp = path.with_suffix(".tmp")
    n = 0
    seen = set()
    with temp.open("wb") as dest:
        for i in range(len(SHARDS)):
            data = pq.ParquetFile(download(i))
            for batch in data.iter_batches(batch_size=1024, columns=["text"]):
                texts = []
                for line in batch.column(0).to_pylist():
                    text = " ".join((line or "").split())
                    if len(text)<60 or text.startswith("=") or "<|" in text:
                        continue
                    fingerprint = hashlib.sha256(text.encode()).digest()
                    if fingerprint in seen:
                        continue
                    seen.add(fingerprint)
                    texts.append(text)
                if not texts:
                    continue
                tokens = []
                for item in tok.encode_batch_fast(texts, add_special_tokens=False):
                    tokens.extend(item.ids)
                    tokens.append(config["eos_token_id"])
                array = np.asarray(tokens[:EN_TOKENS-n],dtype="<u4")
                if array.max()>=config["vocab_size"]:
                    raise ValueError("Invalid English token ID")
                array.tofile(dest)
                n += len(array)
                if n == EN_TOKENS:
                    break
            print("English tokens",n,flush=True)
            if n==EN_TOKENS:
                break
    if n != EN_TOKENS:
        raise ValueError("Insufficient English replay")
    temp.replace(path)
    return path


def pack(ur,en):
    if ur.stat().st_size!=UR_TOKENS*4 or en.stat().st_size!=EN_TOKENS*4:
        raise ValueError("Unexpected stream size")
    with zipfile.ZipFile(ROOT/"data/v3/urdubot-v3.zip") as z:
        validation = {k:z.read(k) for k in VAL}
    hashes = {k:hashlib.sha256(v).hexdigest() for k,v in validation.items()}
    if hashes!=VAL:
        raise ValueError("Unexpected V3 validation split")
    for key,path in (("ur",ur),("en",en)):
        block = np.dtype(f"V{WIDTH*4}")
        val = set(np.frombuffer(validation[key+"_val.bin"],dtype=block).tolist())
        train = np.memmap(path,mode="r",dtype=block,shape=(path.stat().st_size//block.itemsize,))
        if any(x.tobytes() in val for x in train):
            raise ValueError("Validation overlap with training block")
        hashes[key+".bin"]=sha(path)
    info = dict(model=MODEL,revision=REVISION,urdu_docs=UR_DOCS,urdu_sha=TRAIN_HASH,
                wiki=WIKI,shards=SHARDS,ur_tokens=UR_TOKENS,en_tokens=EN_TOKENS,
                steps=STEPS,width=WIDTH,hashes=hashes)
    meta = json.dumps(info,sort_keys=True,indent=2).encode()
    out = DEST/"full-cpt.zip"
    tmp = out.with_suffix(".tmp")
    with zipfile.ZipFile(tmp,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for name,path in (("ur.bin",ur),("en.bin",en)):
            z.write(path,name)
        for k,v in validation.items():
            z.writestr(k,v)
        z.writestr("full-cpt.json",meta)
    if out.exists():
        raise FileExistsError(f"Keep the existing {out} or archive it first.")
    tmp.replace(out)
    print(info,flush=True)
    print(out,out.stat().st_size,"manifest",hashlib.sha256(meta).hexdigest(),flush=True)


if __name__=="__main__":
    DEST.mkdir(exist_ok=True,parents=True)
    CACHE.mkdir(exist_ok=True,parents=True)
    if (DEST/"full-cpt.zip").exists():
        raise FileExistsError("Private archive exists. Preserve it before rebuilding.")
    config, tok = load()
    pack(urdu(config,tok),english(config,tok))
