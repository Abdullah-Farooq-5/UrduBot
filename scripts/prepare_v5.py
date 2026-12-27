"""Prepare private Qwen teacher inputs or screen the generated V5 examples locally."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re
import unicodedata
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/v5"
SEED = 41705
TARGETS = dict(qa=5000, reading=5000, reasoning=4000, dialogue=3000,
               summary=3000, translation=15000, english=5000)
NAMES = "حسن حنا سعد مریم عدیل انعم حمزہ اریبہ علی نور فہد فاطمہ بلال ثنا دانش زینب".split()
NUMBERS = "صفر ایک دو تین چار پانچ چھ سات آٹھ نو دس گیارہ بارہ تیرہ چودہ پندرہ سولہ سترہ اٹھارہ انیس بیس".split()
DAYS = "پیر منگل بدھ جمعرات جمعہ ہفتہ اتوار".split()
KAGGLE_TEACHERS = {
    "unsloth/Qwen3-32B-bnb-4bit": "7f721e74a6a8cc9ee352f7e49303a2c1705f9083",
    "unsloth/Qwen3-14B-bnb-4bit": "b455922269e4678c84f854fe38a6993d73614a1e",
}


def norm(s):
    return re.sub(r"[\W_]", "", unicodedata.normalize("NFKC", s).casefold())


def uid(s):
    return hashlib.sha256(s.encode()).hexdigest()[:20]


def heldout():
    with ZipFile(ROOT / "data/v4/urdubot-v4.zip") as z:
        rows = json.loads(z.read("test.json"))
        texts = [s for r in json.loads(z.read("dev.json")) for s in r[2:]]
        texts += [s for r in json.loads(z.read("check.json")) for s in r[:2]]
    with ZipFile(ROOT / "runs/sft/urdubot-v4-results.zip") as z:
        rows += json.loads(z.read("blind.json"))
    rows += json.loads((ROOT / "prompts.json").read_bytes())
    rows += json.loads((ROOT / "prompts_v3.json").read_bytes())
    for row in rows:
        texts.extend([row["prompt"], row["prompt"].split("\n\n")[-1], row["reference"]])
    return {norm(s) for s in texts if norm(s)}


def display(n, rng):
    if 0 <= n <= 20 and rng.random() < .4:
        return NUMBERS[n]
    if rng.random() < .35:
        return str(n).translate(str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹"))
    return str(n)


def example(family, rng):
    a, b, c = rng.sample(NAMES, 3)
    x, y = rng.sample(range(3, 61), 2)
    if family == "age":
        x, y = rng.randint(15, 48), rng.randint(1, 12)
        older = rng.choice([True, False])
        adj = "زیادہ" if older else "کم"
        q = f"{a} کی عمر {display(x,rng)} سال ہے۔ {b} کی عمر {a} سے {display(y,rng)} سال {adj} ہے۔ {b} کی عمر کتنی ہے؟"
        return q, f"{x+y if older else x-y} سال", [x, y, older]
    if family == "change":
        price, qty = rng.randint(10, 150), rng.randint(2, 9)
        paid = (price*qty//100 + 1)*100
        q = f"{a} نے {display(qty,rng)} قلم خریدے۔ ہر قلم کی قیمت {price} روپے ہے۔ دکاندار کو {paid} روپے دیے تو کتنے روپے واپس ملے؟"
        return q, f"{paid-price*qty} روپے", [price, qty, paid]
    if family == "duration":
        start = rng.randint(8*60, 10*60+45)
        end = rng.randint(start+5, 11*60+59)
        q = f"سبق صبح {start//60}:{start%60:02d} پر شروع ہوا اور {end//60}:{end%60:02d} پر ختم ہوا۔ سبق کتنے منٹ جاری رہا؟"
        return q, f"{end-start} منٹ", [start,end]
    if family == "week":
        day, offset = rng.randrange(7), rng.randint(1, 180)
        q = f"آج {DAYS[day]} ہے۔ آج سے {display(offset,rng)} دن بعد ہفتے کا کون سا دن ہوگا؟"
        return q, DAYS[(day+offset)%7], [day,offset]
    if family == "quantity":
        give = rng.randint(1, x+y-1)
        q = f"{a} کے پاس {display(x,rng)} ٹکٹ تھے۔ مزید {display(y,rng)} ٹکٹ ملے۔ پھر {display(give,rng)} ٹکٹ {b} کو دے دیے۔ کتنے ٹکٹ باقی ہیں؟"
        return q, f"{x+y-give} ٹکٹ", [x,y,give]
    if family == "order":
        high = rng.choice([True,False])
        adj = "زیادہ" if high else "کم"
        q = f"{b} کے نمبر {a} کے نمبروں سے کم اور {c} کے نمبروں سے زیادہ ہیں۔ سب سے {adj} نمبر کس کے ہیں؟ صرف نام لکھیں۔"
        return q, a if high else c, [a,b,c,high]
    if family == "eligibility":
        minimum = rng.randint(6, 40)
        age = minimum + rng.choice([-3,-2,-1,0,1,2])
        q = f"داخلے کے لیے کم از کم عمر {display(minimum,rng)} سال ہے۔ {a} کی عمر {display(age,rng)} سال ہے۔ کیا {a} کی عمر کافی ہے؟ صرف ہاں یا نہیں لکھیں۔"
        return q, "ہاں" if age>=minimum else "نہیں", [minimum,age]
    groups, each = rng.randint(2, 18), rng.randint(2, 45)
    q = f"{a} نے {display(groups*each,rng)} بسکٹ {display(groups,rng)} بچوں میں برابر تقسیم کیے۔ ہر بچے کو کتنے بسکٹ ملے؟"
    return q, f"{each} بسکٹ", [groups*each,groups]


def build(blocked):
    rng = random.Random(SEED)
    seen, rows = set(blocked), []
    for family in ("age","change","duration","week","quantity","order","eligibility","division"):
        facts = set()
        for _ in range(20000):
            q,a,params = example(family,rng)
            signature = tuple(params) if family != "eligibility" else (q.split("۔")[1].split()[0], *params)
            if norm(q) in seen or signature in facts:
                continue
            seen.add(norm(q))
            facts.add(signature)
            rows.append(dict(id=uid(q), source="programmatic", task="reasoning", family=family,
                             prompt=q, answer=a, inputs=params, status="candidate"))
            if len(facts)==500:
                break
        if len(facts)!=500:
            raise ValueError(f"Insufficient variation in {family}")
    rng.shuffle(rows)
    return rows


def language_ok(s, lang):
    letters = [c for c in s if c.isalpha()]
    if not letters:
        return False
    hits = sum(("\u0600" <= c <= "\u06ff") if lang == "ur" else c.isascii() for c in letters)
    return hits / len(letters) >= .75



def packed(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def jsonl(rows):
    return b"".join(packed(r) + b"\n" for r in rows)


def save(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Preserve the previous version of {path} before rebuilding.")
        return
    with path.open("xb") as stream:
        stream.write(data)


def clean(t):
    return " ".join(t.split())


def safe(t):
    return not re.search(r"<\||\|>|[/\\@#{}<>]|https?:|www\.|(?:\d[\s-]*){7}|(.)\1{4}|�", t, re.I)


def digits(t):
    return re.findall(r"\d+", "".join(str(unicodedata.decimal(c, c)) for c in t))


def row(task, q, a, lang, source, ref):
    return dict(id=uid(norm(q)), task=task, prompt=q, answer=a, lang=lang, source=source,
                ref=ref, status="candidate")


def pair(en, ur, source, ref):
    qs = [
        ("اردو میں ترجمہ کریں۔ صرف ترجمہ لکھیں۔", "Translate into English. Return only the translation."),
        ("Translate from English to Urdu.", "انگریزی میں ترجمہ کریں۔"),
        ("اس جملے کا اردو ترجمہ کریں۔", "Translate this Urdu sentence into English."),
    ]
    a, b = qs[int(uid(en),16) % len(qs)]
    return [row("translation", a+"\n\n"+en, ur, "ur", source, ref),
            row("translation", b+"\n\n"+ur, en, "en", source, ref)]


def read_v3(tok, blocked):
    english = []
    with ZipFile(ROOT / "data/v3/urdubot-v3.zip") as z:
        for split in ("val", "train"):
            for line in z.open(split+".jsonl"):
                r = json.loads(line)
                if split == "train" and (r["lang"] != "en" or r["task"] == "translation"):
                    continue
                ids, start = r["ids"], r["start"]
                q = tok.decode(ids[3:start-5])
                a = tok.decode(ids[start:-1])
                if split == "val":
                    blocked.update(norm(t) for t in (q, q.split("\n\n")[-1], a))
                elif safe(q+a) and language_ok(q, "en") and language_ok(a, "en"):
                    english.append(row("english", q, a, "en", r["source"], r["id"]))
    return english


def passages(blocked):
    # At most one passage per training document. Reject fragments and likely boilerplate.
    skip = re.compile(r"[a-zA-Z@<>#\[\]{}/|!?؟]|(?:\d[\s-]*){5}|(.)\1{3}|۔۔|کلک|رابطہ کریں|فیس بک|آن لائن|واٹس ایپ|ویب سائٹ|اشتہار|درج ذیل|ڈاؤن لوڈ|پاس ورڈ|فون نمبر|قتل|دہشت|گرفتار|دھماک|جنسی|مریض|علاج|دوائی|گولی|مقدمہ|حادث|زخمی|خودکشی|زیادتی|الزام|جاں بحق|ہلاک|لاش|فحش|تشدد|سوشل میڈیا")
    starts = tuple(w+" " for w in "اس ان اور انہوں اُسے اسی یہ اسے تاہم لیکن وہ میں پھر جبکہ جو کہ آپ ہم".split())
    with (ROOT/"data/urdu/train.jsonl").open(encoding="utf8") as stream:
        for line in stream:
            doc = json.loads(line)
            for t in doc["text"].splitlines():
                if not 200 <= len(t) <= 500 or not t.endswith("۔") or not 3 <= t.count("۔") <= 5:
                    continue
                if t.startswith(starts) or not 48 <= len(t.split()) <= 94 or skip.search(t):
                    continue
                if len(set(t.split())) < .62*len(t.split()) or not safe(t):
                    continue
                sentences = [clean(x)+"۔" for x in t.split("۔") if x.strip()]
                if min(len(x.split()) for x in sentences) < 5:
                    continue
                keys = {norm(x) for x in sentences + [t]}
                if keys & blocked:
                    continue
                blocked.update(keys)
                yield doc["id"], " ".join(sentences)
                break


TOPICS = """library loan|school trip|bicycle repair|community garden|train journey|bus timetable|study group|university admission|grocery order|electricity outage|water supply|sports day|lost notebook|class schedule|science fair|book club|family picnic|wedding invitation|neighbourhood cleanup|online class|assignment deadline|job interview|tailor visit|repair appointment|mobile data plan|computer lab|teacher meeting|rain delay|stationery shop|parcel delivery|hostel move|art workshop|museum tour|language class|cricket practice|kitchen supplies|learning to cook|school uniform|exam preparation|bus pass|plant care|team project|school canteen|volunteer work|typing practice|family visit|fruit market|street lighting|recycling drive|photography walk|lunch break|weekend travel|local bakery|class presentation|bus stop|craft exhibition|summer camp|poetry evening|early closure|power saving""".split("|")
INTENTS = """request advice|politely decline|write a reminder|ask for clarification|explain a delay|suggest alternatives|make a simple plan|apologise for a mistake|compare two options|thank someone|change a booking|offer help|resolve a misunderstanding|write a notice|follow up on a request""".split("|")
AUDIENCES = ["a classmate", "a neighbour", "a family member", "a colleague", "a teacher"]


def prepare(tok):
    rng = random.Random(SEED)
    blocked = heldout()
    english = read_v3(tok, blocked)
    base = build(blocked)
    reserved = set(blocked) | {norm(x["prompt"]) for x in base}
    with ZipFile(ROOT / "data/v4/urdubot-v4.zip") as z:
        replay = json.loads(z.read("replay.json"))
        pairs = {(s,i):(en,ur) for s,i,en,ur in json.loads(z.read("pairs.json"))}
    with ZipFile(ROOT / "runs/sft/urdubot-v4-results.zip") as z:
        chosen = json.loads(z.read("selection.json"))
    rng.shuffle(english)
    english += [row("english",q,a,"en","practice",uid(q)) for q,a,lang,src in replay
                if lang=="en" and src=="practice"]
    n = 0
    for r in english:
        keys = {norm(r["prompt"]), norm(r["prompt"].split("\n\n")[-1])}
        if keys & reserved:
            continue
        reserved.update(keys)
        base.append(r)
        n += 1
        if n == TARGETS["english"]:
            break

    # Replay high-similarity translations. Keep both directions under one source ID.
    n = 0
    for r in sorted(chosen, key=lambda x:-x["cosine"]):
        key = r["source"],r["line"]
        en,ur = pairs[key]
        if key[0]=="OpenSubtitles" or r["cosine"] < .80 or {norm(en),norm(ur)} & reserved:
            continue
        reserved.update([norm(en),norm(ur)])
        base.extend(pair(en,ur,key[0],str(key[1])))
        n += 1
        if n == 5000:
            break
    print("Base", Counter(x["task"] for x in base))
    jobs = []
    def add(kind, ref, text):
        jobs.append(dict(kind=kind, ref=ref, text=text, id=uid(kind+"\n"+ref+"\n"+text)))

    # Only give the teacher a source sentence. Never supply an old translation as the answer.
    used = {(r["source"], r["line"]) for r in chosen}
    unseen = [k for k in pairs if k not in used]
    rng.shuffle(unseen)
    unseen.sort(key=lambda k:k[0]=="OpenSubtitles")
    for k in unseen:
        en,_ = pairs[k]
        if not 7 <= len(en.split()) <= 25 or not safe(en) or norm(en) in reserved:
            continue
        if re.search(r"\b(kill|sex|gun|murder|die|ass|hell|damn|bloody|bastard|died|dead|death|drugs|stupid|idiot|police)\b",en,re.I):
            continue
        add("to_ur",f"{k[0]}:{k[1]}",en)
        reserved.add(norm(en))
        if len(jobs) == 1700:
            break
    pool = list(passages(reserved))
    rng.shuffle(pool)
    print(len(pool),"eligible Assignment 1 training documents")
    for ref,t in pool[:6500]:
        add("passage",ref,t)
    n = 0
    for ref,t in pool[6500:]:
        first = t.split("۔")[0]+"۔"
        if 9 <= len(first.split()) <= 27 and language_ok(first, "ur"):
            add("to_en",ref,first)
            n += 1
            if n == 1700:
                break
    scenes = [f"{topic}, {intent}, audience is {who}" for topic in TOPICS
              for intent in INTENTS for who in AUDIENCES]
    rng.shuffle(scenes)
    for scene in scenes[:3600]:
        add("dialogue",uid(scene),scene)
    rng.shuffle(jobs)
    # Interleave tasks in small length-matched batches so partial runs cover every task.
    batches = []
    for kind in sorted({j["kind"] for j in jobs}):
        group = [j for j in jobs if j["kind"] == kind]
        group.sort(key=lambda j:len(j["text"])//60)
        batches.extend(group[i:i+8] for i in range(0,len(group),8))
    rng.shuffle(batches)
    jobs = [j for group in batches for j in group]
    if len({j["id"] for j in jobs}) != len(jobs):
        raise ValueError("Duplicate generation job")
    rng.shuffle(base)
    save(OUT/"base.jsonl", jsonl(base))
    raw = jsonl(jobs)
    from io import BytesIO
    from zipfile import ZipInfo, ZIP_DEFLATED
    buf = BytesIO()
    with ZipFile(buf,"w") as z:
        z.writestr(ZipInfo("v5-jobs.jsonl"), raw, compress_type=ZIP_DEFLATED)
    save(OUT/"v5-input.zip",buf.getvalue())
    print("Queue",Counter(x["kind"] for x in jobs), hashlib.sha256(raw).hexdigest())
    print("Attach privately:",OUT/"v5-input.zip")

def extract(job, raw, teacher):
    """Yield only candidate labels. Filters cannot guarantee semantic correctness."""
    t = re.sub(r"^\s*<think>.*?</think>", "", raw, flags=re.S).strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t).strip()
    ref = job["ref"]+"/"+job["id"]
    text, kind = job["text"], job["kind"]
    if not t:
        return
    if kind in ("to_ur", "to_en"):
        en, ur = (text,t) if kind=="to_ur" else (t,text)
        if (not safe(t) or "\n" in t or not language_ok(en,"en") or not language_ok(ur,"ur")
                or not .5 <= len(ur.split())/len(en.split()) <= 2.2
                or digits(en)!=digits(ur) or ("?" in en)!=bool(re.search("[؟?]",ur))
                or re.match(r"^(translation|ترجمہ|اردو|english|urdu)\s*[:：]",t,re.I)):
            return
        neg_en = re.search(r"\b(not|never|neither|no|nothing|nobody)\b|n['’]t\b", en, re.I)
        neg_ur = re.search(r"\b(نہیں|نہ|مت|نہی)\b",ur)
        if bool(neg_en) != bool(neg_ur):
            return
        yield from pair(en,ur,teacher,ref)
        return
    try:
        obj = json.loads(t)
    except ValueError:
        return
    if not isinstance(obj,dict):
        return

    def field(key):
        value = obj.get(key)
        if isinstance(value,str) and safe(value) and language_ok(value, "ur"):
            return clean(value)
        return ""

    if kind=="dialogue":
        q, a = field("request"), field("reply")
        if 4 <= len(q.split()) <= 75 and 4 <= len(a.split()) <= 90 and norm(q)!=norm(a):
            yield row(kind,q,a,"ur",teacher,ref)
        return
    for task, suffix in (("qa",""),("reading","2")):
        q, a = field("question"+suffix),field("answer"+suffix)
        if (4 <= len(q.split()) <= 42 and 1 <= len(a.split()) <= 50 and norm(q)!=norm(a)
                and (task!="qa" or a in text) and set(digits(a)) <= set(digits(text))):
            yield row(task,"عبارت کی روشنی میں جواب دیں۔\n\n"+text+"\n\n"+q,a,"ur",teacher,ref)
    summary = field("summary")
    if 7 <= len(summary.split()) < .72*len(text.split()) and set(digits(summary)) <= set(digits(text)):
        yield row("summary","اس عبارت کا ایک جملے میں خلاصہ لکھیں۔\n\n"+text,summary,"ur",teacher,ref)


def merge(path,tok):
    with ZipFile(OUT/"v5-input.zip") as z:
        raw = z.read("v5-jobs.jsonl")
    digest = hashlib.sha256(raw).hexdigest()
    jobs = {r["id"]:r for r in map(json.loads,raw.splitlines())}
    base = list(map(json.loads,(OUT/"base.jsonl").read_bytes().splitlines()))
    blocked = heldout()
    read_v3(tok,blocked)
    seen = set(blocked)
    answers = set()
    for r in base:
        seen.update(norm(s) for s in (r["prompt"],r["prompt"].split("\n\n")[-1]))
        if r["task"]=="translation":
            seen.add(norm(r["answer"]))
    counts = Counter(r["task"] for r in base)
    outputs = {}
    teachers = set()
    for line in path.read_bytes().splitlines():
        r = json.loads(line)
        teacher = r["source"]
        if (r["id"] not in jobs or r["queue"] != digest or teacher not in KAGGLE_TEACHERS
                or r["revision"] != KAGGLE_TEACHERS[teacher] or r["id"] in outputs
                or not isinstance(r["raw"],str)):
            raise ValueError("Unexpected teacher, duplicate job or mismatched generation file.")
        teachers.add(teacher)
        outputs[r["id"]] = r["raw"]
    if len(teachers)!=1:
        raise ValueError("Expected one Qwen teacher and at least one generation.")
    added = []
    for key,job in jobs.items():
        if key not in outputs:
            continue
        drafts = list(extract(job,outputs[key],teacher))
        if job["kind"].startswith("to_"):
            if len(drafts)!=2 or any(norm(r["answer"]) in seen for r in drafts):
                continue
        for r in drafts:
            task, q, a = r["task"],r["prompt"],r["answer"]
            keys = {norm(q),norm(q.split("\n\n")[-1])}
            if (keys & seen or norm(a) in blocked or counts[task] >= TARGETS[task]
                    or norm(q)==norm(a) or (task!="translation" and norm(a) in answers)
                    or len(tok.encode(q).ids)+len(tok.encode(a).ids)+10>512):
                continue
            seen.update(keys)
            if task!="translation" and len(a.split())>=5:
                answers.add(norm(a))
            added.append(r)
            counts[task]+=1
    if not added:
        raise ValueError("No teacher examples passed. Inspect raw outputs.")
    rows = base+added
    random.Random(SEED).shuffle(rows)
    if len({x["id"] for x in rows})!=len(rows):
        raise ValueError("Duplicate training prompt.")
    out = OUT/("v5-candidates-"+hashlib.sha256(path.read_bytes()).hexdigest()[:12]+".jsonl")
    save(out,jsonl(rows))
    print(len(outputs),"jobs returned,",len(added),"teacher examples retained,",len(rows),"total")
    print(counts)
    print("Review for translation accuracy, factual support and fluency before training:",out)


def original_examples():
    """Each bilingual source is one group. Keep all variants together in any future split."""
    source = json.loads((ROOT/"v5_examples.json").read_bytes())
    for en, ur in source["translations"]:
        yield pair(en, ur, "assistant_original", "pair-"+uid(en))
    for q, a in source["dialogue"]:
        yield [row("dialogue", q, a, "ur", "assistant_original", "dialogue-"+uid(q))]

    cities = ["Lahore", "Karachi", "Quetta", "Multan", "Peshawar"]
    ur_cities = "لاہور کراچی کوئٹہ ملتان پشاور".split()
    days = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()
    girls, boys = ["Hina", "Maryam", "Sana", "Zainab", "Noor"], ["Ali", "Bilal", "Fahad", "Saad", "Hamza"]
    for family, pattern in enumerate(source["passages"]):
        group = "passage-"+uid(pattern[0])
        for i in range(5):
            # Keep agreement plural, remaining pages even, and times within one hour.
            c, g, bidx = (i+family)%5, (2*i+family)%5, (3*i+family)%5
            day = (2*i+family)%7
            other = (day+2)%7
            k = [4, 6, 5, 8, 7][g]
            left = [6, 8, 12, 10, 4][bidx]
            a, diff = [3, 5, 4, 6, 7][i], [2, 4, 3, 5, 6][c]
            fare, cost = [50, 120, 80, 60, 100][i], [150, 200, 180, 240, 210][g]
            paid = [600, 750, 900, 500, 800][bidx]
            hour, mins = [7, 8, 9, 10, 6][i], [15, 20, 25, 30, 35][c]
            fields = dict(d=days[day], e=days[other], u=DAYS[day], v=DAYS[other], city=cities[c],
                          شہر=ur_cities[c], girl=girls[g], boy=boys[bidx],
                          لڑکی="حنا مریم ثنا زینب نور".split()[g], لڑکے="علی بلال فہد سعد حمزہ".split()[bidx],
                          a=a, b=a+diff, diff=diff, n=k+left, k=k, left=left, half=left//2,
                          paid=paid, cost=cost, fare=fare, prior=paid+fare, balance=paid-cost-fare,
                          twice=2*fare, hour=hour, later=hour+1, mins=mins, arrival=10+mins, riders=k*a)
            en, ur, q, answer, q2, answer2, summary = [x.format_map(fields) for x in pattern]
            def weekday(text):
                return text.replace("جمعہ کو", "جمعے کو").replace("ہفتہ کو", "ہفتے کو")
            ur, q, answer, q2, answer2, summary = map(weekday, (ur, q, answer, q2, answer2, summary))
            src = "assistant_template"
            rows = pair(en, ur, src, group)
            for task, question, label in (("qa", q, answer), ("reading", q2, answer2)):
                rows.append(row(task, "عبارت کے مطابق جواب دیں۔\n\n"+ur+"\n\n"+question,
                                label, "ur", src, group))
            rows.append(row("summary", "اس عبارت کا ایک جملے میں خلاصہ لکھیں۔\n\n"+ur,
                            summary, "ur", src, group))
            for r in rows:
                r["variant"] = i
            yield rows


def relabelled_pairs():
    """Private source material stays out of the public example bank."""
    labels = json.loads((OUT/"translation-labels.json").read_bytes())
    with ZipFile(OUT/"v5-input.zip") as z:
        data = z.read("v5-jobs.jsonl")
    if labels["queue"] != hashlib.sha256(data).hexdigest():
        raise ValueError("Mismatched source queue")
    jobs = {r["id"]:r for r in map(json.loads, data.splitlines())}
    for key, target in labels["labels"].items():
        job = jobs[key]
        if target is None:
            continue
        if job["kind"] not in ("to_en", "to_ur"):
            raise ValueError("Unexpected source type")
        src = labels.get("cleaned_sources", {}).get(key, job["text"])
        en, ur = (src, target) if job["kind"]=="to_ur" else (target, src)
        yield pair(en, ur, "assistant_retranslation", job["ref"]+"/"+key)


def curate(tok):
    """Build one alternative to the raw teacher merge. Never concatenate the two exports."""
    blocked = heldout()
    read_v3(tok, blocked)
    base = list(map(json.loads, (OUT/"base.jsonl").read_bytes().splitlines()))
    for r in base:
        if r["source"] == "programmatic":
            r.update(lang="ur", ref="reasoning-"+r["family"]+"-"+r["id"])
    seen = {norm(r["prompt"]) for r in base}
    used_text = {norm(r["answer"]) for r in base if r["task"]=="translation"}
    used_text.update(norm(r["prompt"].split("\n\n")[-1]) for r in base)
    added, skipped = [], Counter()
    from itertools import chain
    for group in chain(original_examples(), relabelled_pairs()):
        keys = {norm(r["prompt"]) for r in group}
        texts = {norm(r["answer"]) for r in group if r["task"]=="translation"}
        if len(keys) != len(group) or keys & seen or texts & used_text:
            skipped["duplicate_group"] += 1
            continue
        # Short answers such as a weekday can recur in unrelated passages.
        if (keys | texts) & blocked or any(
            norm(r["answer"]) in blocked and len(r["answer"].split()) >= 4 for r in group
        ):
            skipped["heldout_group"] += 1
            continue
        for r in group:
            q, a = r["prompt"], r["answer"]
            if not (safe(q) and safe(a) and language_ok(a, r["lang"]) and norm(q)!=norm(a)):
                raise ValueError(f"Check text {r['ref']}: {a}")
            if len(tok.encode(q).ids) + len(tok.encode(a).ids) + 10 > 512:
                raise ValueError(f"Too long: {r['ref']}")
            if r["task"]=="translation":
                sentence = q.split("\n\n")[-1]
                if digits(sentence) != digits(a) or ("?" in sentence or "؟" in sentence) != ("?" in a or "؟" in a):
                    raise ValueError(f"Number or question mismatch: {r['ref']}")
        added.extend(group)
        seen.update(keys)
        used_text.update(texts)
    rows = base + added
    if len({x["id"] for x in rows})!=len(rows) or len(seen)!=len(rows):
        raise ValueError("Duplicate training prompt or ID")
    random.Random(SEED).shuffle(rows)
    data = jsonl(rows)
    path = OUT/("v5-curated-"+hashlib.sha256(data).hexdigest()[:12]+".jsonl")
    save(path, data)
    print("New rows",len(added),Counter(r["source"] for r in added),Counter(r["task"] for r in added))
    print("Excluded",dict(skipped))
    print("Combined candidates",len(rows),path)


def sft_bundle(tok):
    """Freeze V5 training rows and keep validation and previous benchmark answers separate."""
    from io import BytesIO
    from zipfile import ZipInfo, ZIP_DEFLATED
    from qwen import MODEL, REVISION

    digest = "83d853dcb40187166a2d65b9659d46858ee740a5c040ff568df6af37ad6049bb"
    raw = (OUT/f"v5-curated-{digest[:12]}.jsonl").read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("Expected the reviewed V5 candidate export")
    train = list(map(json.loads, raw.splitlines()))
    with ZipFile(ROOT/"data/v4/urdubot-v4.zip") as z:
        pairs, check, replay, test = [json.loads(z.read(n+".json")) for n in ("dev","check","replay","test")]
    with ZipFile(ROOT/"runs/sft/urdubot-v4-results.zip") as z:
        extra = [r for r in json.loads(z.read("blind.json")) if r["id"].startswith("fresh-")]
        test += [{k:r[k] for k in ("id","prompt","reference","task","lang")} for r in extra]
        v4 = json.loads(z.read("outputs.json"))["v4"]
    old = {"v4":v4}
    with ZipFile(ROOT/"runs/sft/urdubot-v3-results.zip") as z:
        for name in ("base","instruct","direct_sft","cpt_sft"):
            answers = json.loads(z.read(name+".json"))["answers"]
            old[name] = {i:a["text"] for i,a in answers.items()}
    common = {q["id"] for q in test if not q["id"].startswith("fresh-")}
    assert len(test)==292 and len(common)==260 and set(v4)=={q["id"] for q in test}
    assert all(set(old[name])==common for name in old if name!="v4")

    dev = []
    for _,_,en,ur in pairs:
        dev.append(["translation","ur","اردو میں ترجمہ کریں۔ صرف ترجمہ لکھیں۔\n\n"+en,ur])
        dev.append(["translation","en","Translate into English. Return only the translation.\n\n"+ur,en])
    dev += [["instruction",lang,q,a] for q,a,lang,_ in check]
    assert len(dev)==552
    blocked = heldout()
    read_v3(tok,blocked)
    seen = set()
    for r in train:
        q = r["prompt"]
        if norm(q) in seen or norm(q) in blocked or norm(q.split("\n\n")[-1]) in blocked:
            raise ValueError(f"Duplicate or held-out training prompt {r['id']}")
        if r["task"]=="translation" and norm(r["answer"]) in blocked:
            raise ValueError("Held-out translation target")
        seen.add(norm(q))
    # Add V4's public Urdu instructions to balance the new English replay and arithmetic.
    # Skip practice and template rows. No new teacher calls or random validation split.
    previous = len(train)
    for q,a,lang,source in replay:
        if lang!="ur" or source not in ("aya","traversaal"):
            continue
        if (norm(q) in seen or norm(q) in blocked or norm(q.split("\n\n")[-1]) in blocked
                or norm(a) in blocked or norm(a)==norm(q) or not safe(q+a)
                or not language_ok(q,"ur") or not language_ok(a,"ur")
                or len(q.split())<3 or len(a.split())<2):
            continue
        seen.add(norm(q))
        train.append(row("ur_instruction",q,a,lang,source,"v4-"+uid(q)))
    assert len({r["id"] for r in train})==len(train)
    # Same ChatML prefix, assistant mask and native EOS as the demo.
    def encode(q,a):
        if "<|" in q+a or not q.strip() or not a.strip():
            raise ValueError("Unsafe delimiter or empty text")
        prefix = f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n"
        x = tok.encode(prefix,add_special_tokens=False).ids
        y = tok.encode(a,add_special_tokens=False).ids+[151643]
        if len(x)+len(y)>512 or 151643 in x+y[:-1]:
            raise ValueError("Invalid sequence or training example above the context limit")
        return [x+y,len(x)]

    train_ids = [encode(r["prompt"],r["answer"]) for r in train]
    dev_ids = [[kind,lang,*encode(q,a)] for kind,lang,q,a in dev]
    files = {"v5-train.jsonl":jsonl(train_ids),"v5-dev.json":packed(dev_ids),
             "v5-benchmark.json":packed(dict(cases=test,baselines=old))}
    info = dict(base=MODEL,revision=REVISION,curated=digest,curated_count=previous,
                ur_replay=len(train)-previous,n=len(train),
                cpt_manifest="4e53c584b818ebf6feb3e9dea41a69f115904286846c5d30b567b016a8c96ac2",
                tasks=dict(Counter(r["task"] for r in train)),sources=dict(Counter(r["source"] for r in train)),
                tokens=sum(len(x) for x,_ in train_ids),targets=sum(len(x)-s for x,s in train_ids),
                hashes={n:hashlib.sha256(b).hexdigest() for n,b in files.items()})
    files["v5-sft.json"]=packed(info)
    buf=BytesIO()
    with ZipFile(buf,"w") as z:
        for name,data in files.items():
            z.writestr(ZipInfo(name),data,compress_type=ZIP_DEFLATED)
    save(OUT/"v5-sft.zip",buf.getvalue())
    print(info)
    print("Manifest",hashlib.sha256(files["v5-sft.json"]).hexdigest(),"ZIP bytes",buf.tell())


if __name__ == "__main__":
    from qwen import load
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--sft", action="store_true", help="Build the private input for 07_v5_sft.ipynb.")
    modes.add_argument("--curate", action="store_true", help="Build the offline assistant-authored alternative.")
    modes.add_argument("--merge",type=Path,help="Screen partial or complete qwen-v5.jsonl and combine with the local base.")
    args = parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    _,tokenizer = load()
    if args.sft:
        sft_bundle(tokenizer)
    elif args.curate:
        curate(tokenizer)
    elif args.merge:
        merge(args.merge,tokenizer)
    else:
        prepare(tokenizer)
