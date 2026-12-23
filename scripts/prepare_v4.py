"""Build one private V4 Kaggle bundle from V3 and pinned OPUS bitext."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import re
import unicodedata
from urllib.request import urlopen
import zipfile

from qwen import ROOT, load

SEED = 41704
SOURCES = {
    # OPUS release, SHA-256 of the Moses file, maximum candidates before LaBSE.
    "Tatoeba/v2026-07-08": ("2fe6fd294e4f4c824464c6bd1523b1f707f3278615df196eb3777b4a3d9dd614", 2000),
    "TED2020/v1": ("521c419567b16521a2fb62a967d96a397feab7debfbe0748474feabd9678b2eb", 16000),
    "GlobalVoices/v2018q4": ("b8ffb7fd23af7751f462b9fa5447654edc0c53f28ae7be00afec10c6dda70071", 4500),
    "OpenSubtitles/v2024": ("1b29fdec96d5932a3e685d545d8299bbf936096bbdc8a7dbb77634477ca3dbf6", 50000),
}


def digest(b):
    return hashlib.sha256(b).hexdigest()


def pack(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def clean(x):
    x = unicodedata.normalize("NFKC", x).translate(str.maketrans("يك", "یک"))
    return " ".join(re.sub(r"[\u200b-\u200f\u202a-\u202e\ufeff]", "", x).split())


def norm(x):
    return re.sub(r"[\W_]", "", clean(x).lower())


def markers(x):
    return {norm(x), norm(x.split("\n\n")[-1])} - {""}


def aligned(en, ur):
    a, b = en.split(), ur.split()
    if not (4 <= len(a) <= 30 and 3 <= len(b) <= 38 and 0.58 <= len(b)/len(a) <= 2.1):
        return False
    if re.search(r"[<>{}\[\]@|♪�\\]|www\.|https?:|\.{3}|(.)\1{3}|(?:^| )-\s|字幕", en+" "+ur):
        return False
    if re.search(r"\b(fuck\w*|shit|bitch|porn|subtitles?|sync|translated by)\b", en, re.I):
        return False
    for text, pattern in ((en, "[a-zA-Z]"), (ur, "[\u0600-\u06ff]")):
        letters = [c for c in text if c.isalpha()]
        if len(letters) < 9 or sum(bool(re.match(pattern, c)) for c in letters) < .95*len(letters):
            return False
        if len(set(text.lower().split())) < .65*len(text.split()):
            return False
    def numbers(s):
        return re.findall(r"\d+", "".join(str(unicodedata.decimal(c, c)) for c in s))
    if numbers(en) != numbers(ur) or ("?" in en) != bool(re.search("[?؟]", ur)):
        return False
    # Reject likely polarity reversals, accepting that some idioms will be lost.
    neg_en = re.search(r"\b(not|never|nothing|neither|nobody|no)\b|n['’]t\b", en, re.I)
    neg_ur = re.search(r"\b(نہیں|نہ|مت|نہی)\b", ur)
    return bool(neg_en) == bool(neg_ur)


def opus(release):
    sha, cap = SOURCES[release]
    url = f"https://object.pouta.csc.fi/OPUS-{release}/moses/en-ur.txt.zip"
    cache = ROOT / ".cache" / ("v4-" + sha[:12] + ".zip")
    if not cache.exists():
        with urlopen(url, timeout=120) as resp:
            raw = resp.read()
        if digest(raw) != sha:
            raise ValueError(f"Unexpected contents at {url}")
        cache.write_bytes(raw)
    if digest(cache.read_bytes()) != sha:
        raise ValueError(f"Invalid cache at {cache}")
    source = release.split("/")[0]
    rng = random.Random(SEED + cap)
    pool, seen = [], 0
    with zipfile.ZipFile(cache) as z:
        with z.open(f"{source}.en-ur.en") as e, z.open(f"{source}.en-ur.ur") as u:
            for idx, (a,b) in enumerate(zip(e,u,strict=True)):
                en, ur = clean(a.decode()), clean(b.decode())
                if not aligned(en, ur):
                    continue
                row = [source, idx, en, ur]
                seen += 1
                if len(pool) < cap:
                    pool.append(row)
                elif (pos := rng.randrange(seen)) < cap:
                    pool[pos] = row
    rng.shuffle(pool)
    print(release, seen, "filtered,", len(pool), "sampled", flush=True)
    return pool


def practice(rng):
    # Matched prompts in both languages. Only the quantities and labels vary.
    for i in range(900):
        x, y = rng.sample(range(2, 90), 2)
        x, y = max(x,y), min(x,y)
        if i % 3 == 0:
            yield f"جمع کریں۔ {x} + {y}", str(x+y), "ur"
            yield f"Add {x} and {y}.", str(x+y), "en"
        elif i % 3 == 1:
            yield f"ایک ڈبے میں {x} پنسلیں تھیں۔ {y} نکال لی گئیں۔ اب کتنی ہیں؟", str(x-y), "ur"
            yield f"A box held {x} pencils. Someone took out {y}. How many are left?", str(x-y), "en"
        else:
            a, b = rng.choice([(x,y),(y,x)])
            yield f"کیا {a} کی قیمت {b} سے زیادہ ہے؟ ہاں یا نہیں۔", "ہاں" if a>b else "نہیں", "ur"
            yield f"Is {a} greater than {b}? Yes or no.", "Yes" if a>b else "No", "en"


def main():
    _, tok = load()
    out = ROOT / "data/v4"
    out.mkdir(exist_ok=True)
    rng = random.Random(SEED)
    prev = ROOT / "runs/sft/urdubot-v3-results.zip"
    if digest(prev.read_bytes()) != "44e7ee3c42d40e73af11b98fcfb1f3f01e8dbd05fcbec3490e79e0c8b4a2fa4f":
        raise ValueError("Expected the recorded final V3 run")
    with zipfile.ZipFile(prev) as z:
        weights = z.read("cpt_sft/adapter/adapter_model.safetensors")
        info = json.loads(z.read("cpt_sft.json"))
        assert digest(weights) == info["spec"]["adapter"]
        settings = info["spec"]["settings"]
    with zipfile.ZipFile(ROOT / "data/v3/urdubot-v3.zip") as z:
        def raw(k):
            data = z.read(k)
            assert digest(data) == settings["hashes"][k]
            return data
        test = json.loads(raw("test.json"))
        splits = {name: [json.loads(s) for s in raw(name+".jsonl").splitlines()] for name in ("train","val")}
    blocked = set()
    for row in test:
        blocked.update(markers(row["prompt"]) | markers(row["reference"]))
    pools = defaultdict(list)
    vocab = defaultdict(Counter)
    lengths = defaultdict(int)
    def decode(ids):
        return tok.decode(ids, skip_special_tokens=False)
    for split, rows in splits.items():
        for r in rows:
            ids, s = r["ids"], r["start"]
            assert ids[:3] == [151644,872,198] and ids[s-5:s] == [151645,198,151644,77091,198]
            assert ids[-1] == 151643
            q, a = decode(ids[3:s-5]), decode(ids[s:-1])
            if r["task"] == "translation" or split == "val":
                blocked.update(markers(q) | markers(a))
            if split == "train" and r["task"] == "translation":
                vocab[r["lang"]].update(a.split())
                lengths[r["lang"]] += len(ids)-s-1
            if len(ids) <= 256 and r["task"] != "translation" and r["task"] != "reasoning":
                pools[split,r["lang"]].append([q, a, r["lang"], r["source"]])
    print("V3 translation tokens per whitespace word", {k:lengths[k]/v.total() for k,v in vocab.items()})
    replay, check = [], []
    for language in ("ur","en"):
        for target, name, count in [(replay,"train",3200),(check,"val",96)]:
            pool = pools[name,language]
            rng.shuffle(pool)
            for row in pool[:count]:
                if name == "train" and markers(row[0]) & blocked:
                    continue
                target.append(row)
                blocked.update(markers(row[0]))
    for q,a,lang in practice(rng):
        if norm(q) not in blocked:
            replay.append([q,a,lang,"practice"])
            blocked.add(norm(q))
    candidates, dev = [], []
    for release in SOURCES:
        n = 0
        for source, idx, en, ur in opus(release):
            keys = {norm(en),norm(ur)}
            if keys & blocked:
                continue
            blocked.update(keys)
            if n < 60 and source != "OpenSubtitles":
                dev.append([source,idx,en,ur])
            else:
                candidates.append([source,idx,en,ur])
            n += 1
    print("Disjoint candidates", Counter(r[0] for r in candidates), "dev",len(dev))
    print("Replay",Counter(r[2] for r in replay), "validation",len(check))
    assert len(candidates)>15000 and len(dev)==180 and len(check)==192
    files={"start.safetensors":weights, "pairs.json":pack(candidates), "dev.json":pack(dev),
           "replay.json":pack(replay), "check.json":pack(check), "test.json":pack(test),
           "v3.json":pack(info["answers"])}
    manifest = dict(seed=SEED, sources=SOURCES, parent=settings,
                    hashes={name:digest(data) for name,data in files.items()})
    files["v4-manifest.json"] = pack(manifest)
    path = out / "urdubot-v4.zip"
    with zipfile.ZipFile(path.with_suffix(".tmp"),"w") as z:
        for name,data in files.items():
            z.writestr(zipfile.ZipInfo(name),data,compress_type=zipfile.ZIP_DEFLATED)
    path.with_suffix(".tmp").replace(path)
    print(path, path.stat().st_size, digest(files["v4-manifest.json"]))


if __name__ == "__main__":
    main()
