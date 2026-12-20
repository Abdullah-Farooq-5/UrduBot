"""Rebuild the private V3 bundle with the Python 3.13 data environment.

Requires the cleaned Assignment 1 splits, pyarrow 20, numpy 2.2.6 and tokenizers 0.21.4.
No GPU, credentials or remote inference needed. Keep all text, including token IDs, private.
"""

import argparse
import hashlib
import json
import os
import random
import re
import unicodedata
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pyarrow.parquet as pq
from qwen import ROOT, REVISION, MODEL, load

os.environ.setdefault("RAYON_NUM_THREADS", "4")
SEED, LENGTH, EOS = 20261220, 512, 151643
BUDGET = {"ur": 7_168_000, "en": 3_072_000}
SOURCES = {
    "urdu.parquet": [
        "https://huggingface.co/datasets/large-traversaal/urdu-instruct/resolve/ef3bd1c37d13702335f57801d459f8c3818152c7/data/train-00000-of-00001.parquet",
        "ed1647978e13ebe5a631421661c5af7831b18618a08be649e0f80b2d7677c255",
    ],
    "dolly.jsonl": [
        "https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a/databricks-dolly-15k.jsonl",
        "2df9083338b4abd6bceb5635764dab5d833b393b55759dffb0959b6fcbf794ec",
    ],
    "aya.parquet": [
        "https://huggingface.co/datasets/CohereForAI/aya_dataset/resolve/f9ea04583f02a8f86404ff6c58bf75fe637df8a2/data/train-00000-of-00001.parquet",
        "51baa85043b569ba117f41516b32d1b0e4e2647fb203a08933f98a556fb1fb06",
    ],
    "wiki103.parquet": [
        "https://huggingface.co/datasets/Salesforce/wikitext/resolve/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-103-raw-v1/train-00000-of-00002.parquet",
        "74da360f23826045b3e6ac6375411fdb15f003030aa74f2596ed08b857cb9212",
    ],
    "wval.parquet": [
        "https://huggingface.co/datasets/Salesforce/wikitext/resolve/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-103-raw-v1/validation-00000-of-00001.parquet",
        "204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c",
    ],
    "pib21.parquet": [
        "https://huggingface.co/datasets/micahchoo/pib-parallel/resolve/b78648882fe057f90fe6611afbca76fcd84d8540/sentences/2021-05.parquet",
        "4aafb2ebe69d534c2adcc9b084f85d98ef4801fc72c0dd55bc63564647f5ce1e",
    ],
    "pib23.parquet": [
        "https://huggingface.co/datasets/micahchoo/pib-parallel/resolve/b78648882fe057f90fe6611afbca76fcd84d8540/sentences/2023-08.parquet",
        "079a5caf291acf54b69f6916fba3d1cf978ee2ac336817ab4187caae84008037",
    ],
    "me.parquet": [
        "https://huggingface.co/datasets/AmazonScience/massive/resolve/refs%2Fconvert%2Fparquet/en-US/train/0000.parquet",
        "9c8b3ce8a96ec3b0d4aee104d8778d9f6bacdbd18f2cea232f6d8333d24401b1",
    ],
    "mu.parquet": [
        "https://huggingface.co/datasets/AmazonScience/massive/resolve/refs%2Fconvert%2Fparquet/ur-PK/train/0000.parquet",
        "2efaf458f633af19d26a5e982f7a4dea24614c522b829db5fbd6ad0bc2414f42",
    ],
    "news.en": [
        "https://raw.githubusercontent.com/MicrosoftTranslator/NTREX/main/NTREX-128/newstest2019-src.eng.txt",
        "389e8f5796c66db4f646dfad33e1ec622d74767af5ef112b42a1f2cd814df3cc",
    ],
    "news.ur": [
        "https://raw.githubusercontent.com/MicrosoftTranslator/NTREX/main/NTREX-128/newstest2019-ref.urd.txt",
        "e069058861f5f285c159dbdcf9c40a75fcf897ab4191ca3fadbdd815048f5abe",
    ],
    "ntdocs": [
        "https://raw.githubusercontent.com/MicrosoftTranslator/NTREX/main/DOCUMENT_IDS.tsv",
        "88a8b0ff1eae47e83f60dcde01075b8c87d75ced59ca09e0af1eb539958e05d5",
    ],
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def fetch(folder):
    folder.mkdir(parents=True, exist_ok=True)
    for name, (url, digest) in SOURCES.items():
        f = folder / name
        if not f.exists():
            data = urlopen(url, timeout=900).read()
            if sha(data) != digest:
                raise ValueError(f"Changed download: {name}")
            f.write_bytes(data)
        if sha(f.read_bytes()) != digest:
            raise ValueError(f"Checksum mismatch: {name}")


def clean(text):
    return " ".join(unicodedata.normalize("NFC", text or "").replace("\u200b", "").split())


def key(s):
    return re.sub(r"[\W_]+", "", s.casefold())


def lang(s, language, threshold=0.84):
    letters = [ch for ch in s if ch.isalpha()]
    count = sum(("\u0600" <= ch <= "\u06ff") if language == "ur" else ch.isascii() for ch in letters)
    return len(letters) >= 2 and count >= len(letters) * threshold


def safe(text):
    return not re.search(r"<\||\|>|\ufffd|https?://|www\.|\S+@\S+|\d{9,}|(.)\1{6}|<[^>]+>", text, re.I)


def nums(text):
    latin = "".join(str(unicodedata.decimal(c)) if c.isdecimal() else c for c in text)
    return sorted(re.findall(r"\d+(?:\.\d+)?", re.sub(r"(?<=\d)[,٬](?=\d{3}\b)", "", latin)))


def signature(words):
    # Repeated word shingles catch obvious scraped menus and repeated paragraphs.
    grams = list(zip(words, words[1:], words[2:]))
    return len(set(grams)) / max(1, len(grams))


def corpus(folder, language, split):
    if language == "ur":
        with (ROOT / "data" / "urdu" / f"{split}.jsonl").open(encoding="utf8") as stream:
            for line in stream:
                yield json.loads(line)["text"]
    else:
        path = folder / ("wiki103.parquet" if split == "train" else "wval.parquet")
        for chunk in pq.ParquetFile(path).iter_batches(batch_size=8192, columns=["text"]):
            for line in chunk.column(0).to_pylist():
                if line and not line.strip().startswith("="):
                    yield line


def encode_cpt(folder, tok, language, excluded):
    outputs, seen, report = {}, set(), {}
    for split, goal in [("val", 65536), ("train", BUDGET[language])]:
        ids, pending, stats = np.empty(goal, dtype="<u4"), [], Counter()
        n = 0
        for raw in corpus(folder, language, split):
            stats["examined"] += 1
            if not 115 <= len(raw) <= 11000:
                continue
            text = clean(raw)
            words = text.split()
            if len(words) < 25 or not safe(text) or not lang(text, language, 0.93):
                continue
            if signature(words) < 0.88 or len(set(words)) < 0.21 * len(words):
                continue
            if language == "ur" and (
                not re.search(r"[۔؟]", text)
                or len(
                    re.findall(
                        r"(?:^|\s)(?:ہے|ہیں|تھا|تھی|تھے|کو|اور|نے|میں|سے|کی|کا|کے)(?=[ ۔،؟]|$)", text
                    )
                )
                < 3
            ):
                continue
            marker = key(text)
            if marker in seen or marker in excluded:
                continue
            seen.add(marker)
            pending.append(text)
            if len(pending) < 96:
                continue
            for enc in tok.encode_batch_fast(pending, add_special_tokens=False):
                row = enc.ids + [EOS]
                take = min(goal - n, len(row))
                ids[n : n + take] = row[:take]
                n += take
                stats["selected"] += 1
                if n == goal:
                    break
            pending.clear()
            if n == goal:
                break
        if n != goal or ids.max() > EOS:
            raise ValueError(f"{language} {split}: packed {n} / {goal} tokens")
        stats["tokens"] = n
        report[split] = dict(stats)
        outputs[f"{language}_{split}.bin"] = ids.tobytes()
    blocks = lambda split: set(
        map(bytes, np.frombuffer(outputs[f"{language}_{split}.bin"], "<u4").reshape(-1, LENGTH))
    )
    if blocks("val") & blocks("train"):
        raise ValueError("CPT validation block in training")
    return outputs, report


def translate(source, target, variant):
    templates = {
        "ur": [
            "اردو میں ترجمہ کریں۔ صرف ترجمہ لکھیں۔",
            "Translate into Urdu. Return only the translation.",
            "اس جملے کا اردو ترجمہ کریں۔",
            "Translate from English to Urdu.",
            "اردو ترجمہ",
            "Translate this to Urdu",
        ],
        "en": [
            "Translate into English. Return only the translation.",
            "انگریزی میں ترجمہ کریں۔ صرف ترجمہ لکھیں۔",
            "Translate this Urdu sentence into English.",
            "اس جملے کا انگریزی ترجمہ کریں۔",
            "English translation",
            "Translate to English",
        ],
    }
    return templates[target][variant] + ("\n\n" if variant < 4 else ": ") + source


def authored_pairs():
    """Synthetic language practice with auditable facts. These stay out of the test set."""
    rng = random.Random(SEED + 57)
    places = [
        ("صدر", "Saddar"),
        ("گلبرگ", "Gulberg"),
        ("کلفٹن", "Clifton"),
        ("انارکلی", "Anarkali"),
        ("لیاقت آباد", "Liaquatabad"),
        ("گلشن اقبال", "Gulshan-e-Iqbal"),
        ("جوہر ٹاؤن", "Johar Town"),
        ("کینٹ", "Cantt"),
        ("ناظم آباد", "Nazimabad"),
        ("شاہدرہ", "Shahdara"),
    ]
    names = [
        ("سارہ", "Sara"),
        ("احمد", "Ahmed"),
        ("زینب", "Zainab"),
        ("فہد", "Fahad"),
        ("مریم", "Maryam"),
        ("وقاص", "Waqas"),
        ("حارث", "Haris"),
        ("عائشہ", "Ayesha"),
        ("حسن", "Hassan"),
        ("جویریہ", "Javeria"),
    ]
    for _ in range(145):
        (a, x), (b, y) = rng.sample(places, 2)
        n, t = rng.randint(2, 9), rng.randint(2, 9)
        price = rng.randrange(100, 3001, 10)
        u, e = rng.choice(names)
        yield f"Please drop me near the market in {x}.", f"براہ کرم مجھے {a} کے بازار کے پاس اتار دیں۔"
        yield f"Is there a direct bus from {x} to {y}?", f"کیا {a} سے {b} تک کوئی براہ راست بس جاتی ہے؟"
        yield f"{e} bought {n} notebooks for {price} rupees.", f"{u} نے {price} روپے میں {n} کاپیاں خریدیں۔"
        yield f"The shop in {x} does not open before {t} pm.", f"{a} کی دکان دوپہر کے بعد {t} بجے سے پہلے نہیں کھلتی۔"
        yield f"Please ask {e} to wait outside the office in {x}.", f"{u} سے کہیں کہ {a} کے دفتر کے باہر انتظار کریں۔"
        yield f"We still owe the mechanic {price} rupees.", f"ہمیں ابھی مستری کو {price} روپے اور دینے ہیں۔"
        yield f"Neither the school in {x} nor the one in {y} is closed today.", f"آج نہ {a} کا اسکول بند ہے نہ {b} کا۔"
        yield f"Could you keep {n} seats for us near the front?", f"کیا آپ ہمارے لیے آگے کی طرف {n} نشستیں رکھ سکتے ہیں؟"
        yield f"The parcel reached {x} after {n} days.", f"پارسل {n} دن بعد {a} پہنچا۔"
        yield f"I gave {e} the receipt for {price} rupees yesterday.", f"میں نے کل {u} کو {price} روپے کی رسید دی تھی۔"
        yield f"Do not send the order to {x}. Send it to {y} instead.", f"آرڈر {a} نہ بھیجیں۔ اس کی جگہ {b} بھیجیں۔"
        yield f"Has {e} received the timetable for room {n}?", f"کیا {u} کو کمرہ نمبر {n} کا ٹائم ٹیبل مل گیا ہے؟"


def source_pairs(folder):
    for en, ur in authored_pairs():
        yield "authored_pairs", en, ur, "own"
    # IDs are aligned across locales. Reject localized slots (e.g. a different city).
    en = {r["id"]: r for r in pq.read_table(folder / "me.parquet").to_pylist()}
    for r in pq.read_table(folder / "mu.parquet").to_pylist():
        e, j = en[r["id"]], r["judgments"]
        if r["intent"] != e["intent"] or r["partition"] != "train" or e["partition"] != "train":
            continue
        if any(x != "translation" for x in r["slot_method"]["method"]):
            continue
        if (
            j["intent_score"].count(1) < 2
            or sum(j["grammar_score"]) < 11
            or sum(j["spelling_score"]) < 6
            or j["language_identification"].count("target") < 3
        ):
            continue
        if not re.search(r"دنن|مہربانی کر کہ|تمم|موسم کے حال|حجم بڑھا|گانا لگا دو دو", r["utt"]):
            yield "massive", e["utt"], r["utt"], r["id"]
    for i, r in enumerate(pq.read_table(folder / "urdu.parquet").to_pylist()):
        if r["category"] != "translation":
            continue
        quoted = re.search(r"""['"“‘](.{5,})['"”’][.۔?]?$""", clean(r["instruction"]))
        if not quoted:
            continue
        src, tgt = quoted.group(1), r["output"]
        if lang(src, "ur"):
            src, tgt = tgt, src
        yield "traversaal", src, tgt, str(i)
    for name in ["pib.parquet", "pib21.parquet", "pib23.parquet"]:
        rows = pq.read_table(folder / name, filters=[("lang", "=", "ur")]).to_pylist()
        for r in rows:
            if (
                r["confidence"] == "normal"
                and r["similarity"] >= 0.90
                and len(re.findall(r"\b[A-Z][A-Za-z]+", r["en"])) <= 5
                and not re.search(
                    r"\b(Shri|Mantri|Smt|Kumar|Minister|Secretary|president)\b", r["en"], re.I
                )
                and r["numbers_agree"] is not False
                and not r["google_copy"]
            ):
                yield "pib", r["en"], r["text"], str(r["en_prid"])


def news(folder):
    def lines(path):
        return (folder / path).read_text(encoding="utf-8-sig").splitlines()

    pairs = list(zip(lines("news.en"), lines("news.ur"), lines("ntdocs"), strict=True))
    assert len(pairs) == 1997
    rng = random.Random(SEED)
    order = list(range(len(pairs)))
    rng.shuffle(order)
    used, questions, excluded = set(), [], set()
    for i in order:
        en, ur, doc = pairs[i]
        excluded.update([key(en), key(ur)])
        if (
            doc in used
            or len(used) >= 100
            or not (5 <= len(en.split()) <= 30 and 4 <= len(ur.split()) <= 48)
            or not lang(en, "en")
            or not lang(ur, "ur")
            or not safe(en + ur)
        ):
            continue
        used.add(doc)
        for target, src, ref in [("ur", en, ur), ("en", ur, en)]:
            questions.append(
                dict(
                    id=f"news-{i+1}-{target}",
                    task="translation",
                    lang=target,
                    prompt=translate(src, target, 0),
                    reference=ref,
                    document=doc,
                )
            )
    assert len(questions) == 200
    return questions, excluded


def aligned(en, ur):
    return (
        3 <= len(en.split()) <= 40
        and 3 <= len(ur.split()) <= 55
        and 0.48 <= len(ur.split()) / len(en.split()) <= 2.3
        and lang(en, "en", 0.96)
        and lang(ur, "ur", 0.91)
        and nums(en) == nums(ur)
        and safe(en + " " + ur)
        and not re.search(r"\b(?:www|http|com)\b", en, re.I)
    )


def pairs(folder, excluded, reviewed):
    import csv

    # Split canonical pairs (and PIB documents) before generating both directions.
    # Every non-empty review overrides or rejects the identified source pair.
    corrections, custom = {}, []
    if reviewed:
        with reviewed.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                action = row["action"].strip().lower()
                if not action:
                    continue
                if action == "add":
                    custom.append(("original", row["english"], row["urdu"], "own"))
                elif action in ("accept", "edit", "reject"):
                    corrections[row["id"]] = row
                else:
                    raise ValueError("Use accept, edit, reject, add or leave action blank")
    rng = random.Random(SEED)
    pools = defaultdict(list)
    all_rows = list(source_pairs(folder))
    rng.shuffle(all_rows)
    used = set()
    for name, en, ur, group in custom + all_rows:
        en, ur = clean(en), clean(ur)
        uid = sha(f"{name}|{en}|{ur}".encode())[:20]
        if uid in corrections:
            row = corrections[uid]
            used.add(uid)
            if row["action"].strip().lower() == "reject":
                continue
            en, ur = clean(row["english"]), clean(row["urdu"])
        if not aligned(en, ur):
            if name == "original" or uid in corrections:
                raise ValueError(f"Review row fails alignment rules: {uid}")
            continue
        ek, uk = key(en), key(ur)
        if ek in excluded or uk in excluded:
            continue
        excluded.update([ek, uk])
        group = group if name == "pib" else uid
        bucket = int(sha(f"{name}/{group}".encode())[:8], 16) % 100
        pools[name].append(
            (
                uid,
                en,
                ur,
                "val" if bucket < 3 and name not in ("original", "authored_pairs") else "train",
            )
        )
    assert used == set(corrections), "Review sheet does not match source files"
    # Do not let formal press releases dominate everyday language.
    return {k: r[: min(len(r), 6000) if k == "pib" else len(r)] for k, r in pools.items()}


def tasks(folder):
    for r in pq.read_table(folder / "aya.parquet", filters=[("language_code", "=", "urd")]).to_pylist():
        if r["annotation_type"] == "original-annotations":
            yield "aya", "ur", "instruction", r["inputs"], r["targets"]
    for r in pq.read_table(folder / "urdu.parquet").to_pylist():
        kind = {"generation": "writing", "qa": "qa", "reasoning": "reasoning"}.get(r["category"])
        if kind:
            yield "traversaal", "ur", kind, r["instruction"], r["output"]
    with (folder / "dolly.jsonl").open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            task = {
                "creative_writing": "writing",
                "brainstorming": "writing",
                "open_qa": "qa",
                "closed_qa": "qa",
                "general_qa": "qa",
                "summarization": "summary",
            }.get(r["category"])
            if not task or (task == "summary" and not r["context"]):
                continue
            prompt = clean(r["instruction"])
            if r["context"]:
                prompt += "\n\n" + clean(r["context"])
            yield "dolly", "en", task, prompt, r["response"]


def local_examples():
    # Authored patterns with deterministic facts. Use only for training and validation.
    # A single record creates a pair of grounded QA and summary tasks.
    rng = random.Random(SEED)
    cities = list(
        zip(
            "ملتان لاہور پشاور حیدرآباد سکھر گوجرانوالہ راولپنڈی کوئٹہ فیصل‌آباد بہاولپور سیالکوٹ مری".split(),
            "Multan Lahore Peshawar Hyderabad Sukkur Gujranwala Rawalpindi Quetta Faisalabad Bahawalpur Sialkot Murree".split(),
        )
    )
    days = list(
        zip(
            "پیر منگل بدھ جمعرات جمعہ ہفتہ اتوار".split(),
            "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split(),
        )
    )
    for i in range(680):
        (u, e), (v, f) = rng.sample(cities, 2)
        day, d = rng.choice(days)
        n = rng.randint(11, 97)
        t = rng.randint(7, 11)
        if i % 4 == 0:
            ur = (
                f"{u} سے {v} کی بس {day} کو روانہ ہوگی۔ روانگی کا وقت صبح {t} بجے ہے۔ مسافروں کو آدھا گھنٹہ پہلے پہنچنا ہوگا۔",
                "بس کس شہر سے روانہ ہوگی؟",
                u,
                f"{day} کو صبح {t} بجے بس {u} سے {v} روانہ ہوگی۔",
            )
            en = (
                f"The bus to {f} leaves {e} on {d}. Departure is at {t} am. Passengers should arrive half an hour early.",
                "Which city does the bus leave from?",
                e,
                f"The bus from {e} to {f} leaves at {t} am on {d}.",
            )
        elif i % 4 == 1:
            ur = (
                f"{u} میں {day} کو کتاب میلہ شروع ہوا۔ میلے میں {n} ناشر شریک ہوئے۔ داخلہ مفت تھا۔",
                "کتنے ناشر شریک ہوئے؟",
                f"{n} ناشر۔",
                f"{u} میں {day} کو شروع ہونے والے کتاب میلے میں {n} ناشر شریک ہوئے۔",
            )
            en = (
                f"A book fair opened in {e} on {d}. It attracted {n} publishers. Admission was free.",
                "How many publishers attended?",
                f"{n} publishers.",
                f"The book fair in {e} opened on {d} with {n} publishers.",
            )
        elif i % 4 == 2:
            ur = (
                f"{u} کی مرکزی منڈی میں مرمت جاری ہے۔ {day} کو صبح {t} بجے تک بجلی بند رہے گی۔ دکانداروں کو اطلاع دے دی گئی ہے۔",
                "بجلی کس وقت تک بند رہے گی؟",
                f"صبح {t} بجے تک۔",
                f"مرمت کی وجہ سے {u} کی مرکزی منڈی میں {day} کو صبح {t} بجے تک بجلی بند رہے گی۔",
            )
            en = (
                f"Repairs are underway at the main market in {e}. The power will be off until {t} am on {d}. Shopkeepers have been informed.",
                "When will the power return?",
                f"At {t} am on {d}.",
                f"Repairs will interrupt power at the main market in {e} until {t} am on {d}.",
            )
        else:
            ur = (
                f"{u} میں بارش کے باعث کھیل کا میدان بند تھا۔ {day} کو میدان دوبارہ کھل گیا۔ پہلے دن {n} کھلاڑی آئے۔",
                "میدان کیوں بند تھا؟",
                "بارش کی وجہ سے۔",
                f"{u} کا میدان بارش کے بعد {day} کو دوبارہ کھلا تو {n} کھلاڑی آئے۔",
            )
            en = (
                f"Rain closed the sports ground in {e}. It reopened on {d}. On the first day {n} players came.",
                "Why was the ground closed?",
                "Because of rain.",
                f"The ground in {e} reopened on {d} after rain and welcomed {n} players.",
            )
        for language, (context, q, a, s) in [("ur", ur), ("en", en)]:
            summary = "ایک جملے میں خلاصہ لکھیں۔" if language == "ur" else "Summarize in one sentence."
            yield language, "summary", summary + "\n\n" + context, s
            yield language, "qa", context + "\n\n" + q, a


def prepare_sft(folder, tok, excluded, reviewed, out):
    import csv

    rng = random.Random(SEED)
    splits = {"train": [], "val": []}
    prompts = set()

    def add(split, source, lang, task, q, a, uid):
        if key(q) in prompts:
            return False
        prefix = f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n"
        x = tok.encode(prefix, add_special_tokens=False).ids
        y = tok.encode(a, add_special_tokens=False).ids + [EOS]
        if len(x) + len(y) > LENGTH:
            return False
        assert EOS not in x and x.count(151644) == 2 and x.count(151645) == 1
        prompts.add(key(q))
        splits[split].append(dict(source=source, lang=lang, task=task, id=uid, ids=x + y, start=len(x)))
        return True

    pools = pairs(folder, excluded, reviewed)
    samples = []
    for source, pool in sorted(pools.items()):
        for uid, en, ur, split in pool:
            variant = rng.choice([0, 0, 0, 1, 1, 2, 3, 4, 5])
            for target, src, tgt in [("ur", en, ur), ("en", ur, en)]:
                ok = add(split, source, target, "translation", translate(src, target, variant), tgt, uid)
                if not ok:
                    raise ValueError(f"Invalid aligned pair: {uid}")
            if split == "train":
                samples.append([uid, source, en, ur, ""])
    if not reviewed:
        with (out / "review.csv").open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["id", "source", "english", "urdu", "action"])
            rng2 = random.Random(SEED + 2)
            for name in sorted(pools):
                candidates = [
                    x for x in samples if x[1] == name and not x[2].startswith(("=", "+", "-", "@"))
                ]
                writer.writerows(rng2.sample(candidates, min(50, len(candidates))))
    counts = Counter()
    limits = {
        ("traversaal", "qa"): 4400,
        ("traversaal", "writing"): 1500,
        ("traversaal", "reasoning"): 1600,
        ("aya", "instruction"): 500,
        ("dolly", "qa"): 2300,
        ("dolly", "writing"): 620,
        ("dolly", "summary"): 680,
    }
    rows = list(tasks(folder))
    rng.shuffle(rows)
    for source, language, task, q, a in rows:
        if counts[source, task] >= limits[source, task]:
            continue
        q = "\n\n".join(clean(x) for x in q.split("\n\n") if clean(x))
        a = clean(a)
        if (
            not 10 <= len(q) <= 2400
            or not 3 <= len(a) <= 1400
            or not safe(q + " " + a)
            or not lang(q, language)
            or not lang(a, language)
            or key(q) == key(a)
        ):
            continue
        markers = {key(q), key(q.split("\n\n")[-1]), key(a)}
        if markers & excluded or (len(a.split()) > 20 and signature(a.split()) < 0.83):
            continue
        uid = sha(q.encode())[:20]
        split = "val" if int(uid[:8], 16) % 100 < 3 else "train"
        if add(split, source, language, task, q, a, uid):
            excluded.update(markers)
            counts[source, task] += 1
    for language, task, q, a in local_examples():
        if key(q) not in excluded and key(q.split("\n\n")[0]) not in excluded:
            ctx = q.split("\n\n")[-1 if task == "summary" else 0]
            split = "val" if int(sha(ctx.encode())[:8], 16) % 100 < 5 else "train"
            add(split, "authored_templates", language, task, q, a, sha(q.encode())[:20])
    info = {}
    for split, rows in splits.items():
        rng.shuffle(rows)
        info[split] = dict(
            rows=len(rows),
            tokens=sum(len(r["ids"]) for r in rows),
            targets=sum(len(r["ids"]) - r["start"] for r in rows),
            by_source=dict(Counter(r["source"] for r in rows)),
            tasks=dict(Counter(r["lang"] + "_" + r["task"] for r in rows)),
        )
    assert not ({r["id"] for r in splits["train"]} & {r["id"] for r in splits["val"]})
    return splits, info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / ".cache" / "v3")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "v3")
    parser.add_argument(
        "--review", type=Path, help="CSV with accepted, edited, rejected or additional pairs"
    )
    parser.add_argument("--v2", type=Path, default=ROOT / "runs/sft/urdubot-v2-results.zip")
    args = parser.parse_args()
    target = args.out / "urdubot-v3.zip"
    if target.exists():
        raise FileExistsError("Use a fresh --out to keep the previous run reproducible")
    args.out.mkdir(parents=True, exist_ok=True)
    fetch(args.cache)
    _, tok = load()
    news_bank, excluded = news(args.cache)
    test = json.loads((ROOT / "prompts_v3.json").read_bytes())
    assert len(test) == len({q["id"] for q in test}) == 60
    for q in test + json.loads((ROOT / "prompts.json").read_bytes()):
        excluded.update(key(s) for s in [q["prompt"], q["prompt"].split("\n\n")[-1], q["reference"]])
    manifest = dict(
        model=MODEL,
        revision=REVISION,
        seed=SEED,
        length=LENGTH,
        sources=SOURCES,
        cpt={},
        review_sha256=sha(args.review.read_bytes()) if args.review else None,
    )
    with zipfile.ZipFile(args.v2) as old:
        baseline = old.read("cpt_sft/adapter/adapter_model.safetensors")
        assert sha(baseline) == json.loads(old.read("cpt_sft.json"))["spec"]["adapter"]
        assert json.loads(old.read("run.json"))["settings"]["experiment"] == "v2"
    payload = {"v2.safetensors": baseline}
    for language in ("ur", "en"):
        blocks, stats = encode_cpt(args.cache, tok, language, excluded)
        manifest["cpt"][language] = stats
        payload.update(blocks)
        print(language, stats, flush=True)
    splits, manifest["sft"] = prepare_sft(args.cache, tok, excluded, args.review, args.out)
    for split, rows in splits.items():
        payload[split + ".jsonl"] = b"".join(
            (json.dumps(r, separators=(",", ":")) + "\n").encode() for r in rows
        )
        print(split, manifest["sft"][split], flush=True)
    payload["test.json"] = json.dumps(test + news_bank, ensure_ascii=False).encode()
    manifest["hashes"] = {k: sha(v) for k, v in payload.items()}
    manifest["local_inputs"] = {
        name: sha((ROOT / name).read_bytes())
        for name in ["data/urdu/manifest.json", "prompts.json", "prompts_v3.json"]
    }
    with zipfile.ZipFile(target, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=4) as z:
        for name, value in payload.items():
            z.writestr(name, value)
        z.writestr("manifest.json", json.dumps(manifest, indent=2))
    print(target, sha(target.read_bytes()))


if __name__ == "__main__":
    main()
