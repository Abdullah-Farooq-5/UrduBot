"""Build both SFT arms from identical, pretokenized ChatML examples.

Run from the project root with the two downloaded CPT archives in runs/cpt.
Install pyarrow==20.0.0 and numpy==2.2.6 in the local tokenizer environment.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import re
import tarfile
import unicodedata
from urllib.request import urlopen
import zipfile

import pyarrow.parquet as pq
from qwen import MODEL, REVISION, ROOT, load

SEED, MAX_LENGTH = 1337, 384
SOURCES = {
    "ur.parquet": ("large-traversaal/urdu-instruct", "ef3bd1c37d13702335f57801d459f8c3818152c7",
                   "data/train-00000-of-00001.parquet", "ed1647978e13ebe5a631421661c5af7831b18618a08be649e0f80b2d7677c255"),
    "en.jsonl": ("databricks/databricks-dolly-15k", "bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a",
                 "databricks-dolly-15k.jsonl", "2df9083338b4abd6bceb5635764dab5d833b393b55759dffb0959b6fcbf794ec"),
    "ur.tar.bz2": ("csebuetnlp/xlsum", "30fece425f9a3866e04321773ca7a80056d55ca6",
                   "data/urdu_XLSum_v2.0.tar.bz2", "c15fc605d523c7987422941227e73b6ea20edd95d143bc5dcd4581bac7898f20"),
}
# Equal numbers by answer language. Each pair is (training, validation).
QUOTAS = {"qa": (512, 32), "writing": (192, 12), "translation": (192, 12), "summary": (128, 8)}


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def fetch(cache):
    cache.mkdir(exist_ok=True, parents=True)
    for filename, (repo, rev, name, expected) in SOURCES.items():
        path = cache / filename
        if not path.exists():
            with urlopen(f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{name}", timeout=120) as response:
                data = response.read()
            if digest(data) != expected:
                raise ValueError(f"Unexpected data from {repo}")
            path.write_bytes(data)
        if digest(path.read_bytes()) != expected:
            raise ValueError(f"Source checksum mismatch: {path}")


def clean(text):
    return unicodedata.normalize("NFC", " ".join((text or "").split()))


def language(s):
    letters = [c for c in s if c.isalpha()]
    if len(letters) < 5:
        return None
    if sum("\u0600" <= c <= "\u06ff" for c in letters) >= 0.75 * len(letters):
        return "ur"
    if sum(c.isascii() for c in letters) >= 0.85 * len(letters):
        return "en"


def examples(cache):
    for r in pq.read_table(cache / "ur.parquet").to_pylist():
        q, a = clean(r["instruction"]), clean(r["output"])
        task = {"generation": "writing", "qa": "qa", "translation": "translation"}.get(r["category"])
        if task == "translation":
            lang = language(a)
            if lang == "en" and re.search(r"[\u0600-\u06ff]{2}", q):
                yield "en", task, q, a
            if lang == "ur" and re.search(r"[A-Za-z]{3}", q):
                yield "ur", task, q, a
        elif task and language(q) == language(a) == "ur":
            yield "ur", task, q, a
    with (cache / "en.jsonl").open(encoding="utf-8") as data:
        for line in data:
            r = json.loads(line)
            task = {"closed_qa":"qa", "open_qa":"qa", "general_qa":"qa", "creative_writing":"writing",
                    "brainstorming":"writing", "summarization":"summary"}.get(r["category"])
            q, ctx, a = map(clean, (r["instruction"], r["context"], r["response"]))
            if task == "summary" and not ctx:
                continue
            if ctx:
                q += "\n\n" + ctx
            if task and language(q) == language(a) == "en":
                yield "en", task, q, a
    with tarfile.open(cache / "ur.tar.bz2", "r:bz2") as tar:
        item = next(f for f in tar if f.name.endswith("urdu_train.jsonl") and f.isfile())
        for line in tar.extractfile(item):
            r = json.loads(line)
            article, summary = clean(r["text"]), clean(r["summary"])
            if language(article) == language(summary) == "ur" and len(article) > len(summary):
                yield "ur", "summary", "درج ذیل خبر کا مختصر خلاصہ لکھیں۔\n\n" + article, summary


def key(s):
    return re.sub(r"[\W_]+", "", s.casefold())


def prepare(cache, tok):
    pools = defaultdict(list)
    for lang, task, q, a in examples(cache):
        if not 12 <= len(q) <= 2400 or not 8 <= len(a) <= 1600:
            continue
        if re.search(r"<\||\|>|\ufffd|https?://|\S+@\S+|\d{10,}|(.)\1{7}", q + " " + a):
            continue
        if key(q) == key(a) or (task == "translation" and key(a) in key(q)):
            continue
        pools[lang, task].append((q, a))
    rng = random.Random(SEED)
    splits = {"train": [], "val": []}
    seen_q, seen_a, seen_context = set(), set(), set()
    for lang in ("ur", "en"):
        for task, (n, v) in QUOTAS.items():
            candidates = pools[lang, task]
            rng.shuffle(candidates)
            accepted = 0
            for q, a in candidates:
                qkey, akey = key(q), key(a)
                context = key(q.split("\n\n")[-1])
                if qkey in seen_q or akey in seen_a or context in seen_context:
                    continue
                if task == "translation":
                    quoted = re.findall(r"['“\"](.{6,})['”\"]", q)
                    if quoted:
                        context = key(quoted[-1])
                    if context in seen_context or context in seen_a or akey in seen_context:
                        continue
                prefix = f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n"
                prompt = tok.encode(prefix, add_special_tokens=False).ids
                answer = tok.encode(a + "<|im_end|>", add_special_tokens=False).ids
                if len(answer) < 4 or len(prompt) + len(answer) > MAX_LENGTH:
                    continue
                assert answer[-1] == 151645 and prompt.count(151644) == 2
                seen_q.add(qkey)
                seen_a.add(akey)
                seen_context.add(context)
                split = "val" if accepted < v else "train"
                splits[split].append({"lang": lang, "task": task, "ids": prompt + answer, "start": len(prompt)})
                accepted += 1
                if accepted == n + v:
                    break
            if accepted < n + v:
                raise ValueError(f"{lang}/{task}: found {accepted}, expected {n+v}")
    for rows in splits.values():
        rng.shuffle(rows)
    return splits


def select_cpt(folder):
    configs, scores, curves = {}, {}, {}
    for name in ("ur70", "ur80"):
        with zipfile.ZipFile(folder / f"urdubot-{name}-200.zip") as z:
            cfg = json.loads(z.read("run.json"))
            curve = json.loads(z.read("metrics.json"))
            if (cfg["model"], cfg["revision"], cfg["run"], cfg["urdu_percent"]) != (MODEL, REVISION, name, int(name[2:])):
                raise ValueError(f"Wrong source checkpoint: {name}")
            if [r["step"] for r in curve] != list(range(0, 201, 20)) or cfg["steps"] != 200:
                raise ValueError("Incomplete CPT run")
            configs[name] = {k:v for k,v in cfg.items() if k not in {"run","urdu_percent"}}
            curves[name] = curve
            scores[name] = (curve[-1]["ur_loss"] + curve[-1]["en_loss"]) / 2
    if configs["ur70"] != configs["ur80"] or curves["ur70"][0] != curves["ur80"][0]:
        raise ValueError("The two CPT conditions have different baselines or training settings")
    winner = min(scores, key=scores.get)
    print("Equal-weight geometric mean PPL:", {k:round(math.exp(v),4) for k,v in scores.items()})
    with zipfile.ZipFile(folder / f"urdubot-{winner}-200.zip") as z:
        weights = z.read("adapter/adapter_model.safetensors")
    return winner, weights


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", type=Path, default=ROOT / ".cache/sft")
    ap.add_argument("--cpt", type=Path, default=ROOT / "runs/cpt")
    ap.add_argument("--out", type=Path, default=ROOT / "data/sft/urdubot-sft.zip")
    args = ap.parse_args()
    winner, weights = select_cpt(args.cpt)
    fetch(args.cache)
    _, tok = load()
    splits = prepare(args.cache, tok)
    bank = (ROOT / "prompts.json").read_bytes()
    prompts = json.loads(bank)
    test = {key(r["prompt"]) for r in prompts}
    if len(test) != 60 or len(prompts) != 60:
        raise ValueError("Expected 60 unique evaluation prompts")
    for rows in splits.values():
        for r in rows:
            text = tok.decode(r["ids"][:r["start"]], skip_special_tokens=False)
            q = text.split("\n", 1)[1].split("<|im_end|>", 1)[0]
            if key(q) in test:
                raise ValueError("Evaluation prompt found in SFT dataset")
    files = {"cpt.safetensors": weights, "prompts.json": bank}
    for name, rows in splits.items():
        files[name + ".jsonl"] = b"".join((json.dumps(r, separators=(",",":")) + "\n").encode() for r in rows)
        print(name, len(rows), Counter(r["lang"] for r in rows), Counter(r["task"] for r in rows))
    info = dict(model=MODEL, revision=REVISION, cpt=winner, seed=SEED, max_length=MAX_LENGTH,
                hashes={k:digest(v) for k,v in files.items()}, sources=SOURCES)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with zipfile.ZipFile(args.out, "x", compression=zipfile.ZIP_DEFLATED) as z:
        for name, blob in files.items():
            z.writestr(name, blob)
        z.writestr("manifest.json", json.dumps(info, indent=2))
    print(args.out, args.out.stat().st_size)


if __name__ == "__main__":
    main()
