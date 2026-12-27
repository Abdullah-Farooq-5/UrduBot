"""Build the private V6 input from frozen training data and completed runs."""
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data/v6/urdubot-v6.zip"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def main():
    files = {}
    with ZipFile(ROOT / "data/v3/urdubot-v3.zip") as z:
        v3 = json.loads(z.read("manifest.json"))
        for name in ("train.jsonl", "val.jsonl"):
            data = z.read(name)
            assert sha(data) == v3["hashes"][name]
            files["v3-" + name] = data

    with ZipFile(ROOT / "runs/sft/urdubot-v4-results.zip") as z:
        training = json.loads(z.read("training.json"))
        selected = json.loads(z.read("selection.json"))
    with ZipFile(ROOT / "data/v4/urdubot-v4.zip") as z:
        raw = z.read("v4-manifest.json")
        assert sha(raw) == training["run"]["bundle"]
        v4 = json.loads(raw)

        def read(name):
            data = z.read(name)
            assert sha(data) == v4["hashes"][name]
            return json.loads(data)

        # Preserve the original LaBSE selection order, including the sampled dialogue rows.
        pool = read("pairs.json")
        lookup = {(p[0], p[1]): p for p in pool}
        assert len(lookup) == len(pool)
        pairs = [lookup[s["source"], s["line"]] for s in selected]
        assert len(pairs) == len({tuple(p[:2]) for p in pairs}) == 18000
        files["v4-data.json"] = encode(dict(pairs=pairs, replay=read("replay.json"),
                                            dev=read("dev.json"), held=read("check.json")))

    with ZipFile(ROOT / "runs/cpt/full-cpt-results.zip") as z:
        cpt = json.loads(z.read("run.json"))
        cfg = json.loads(z.read("best/adapter_config.json"))
        assert cpt["history"][-1]["step"] == cpt["best_step"] == 27186
        assert min(cpt["history"], key=lambda row: row["score"])["step"] == 27186
        assert cfg["r"] == 32 and cfg["lora_alpha"] == 64
        assert set(cfg["target_modules"]) == set(cpt["settings"]["modules"])
        assert cfg["base_model_name_or_path"] == v3["model"] == training["base"] == cpt["corpus"]["model"]
        assert v3["revision"] == training["revision"] == cpt["corpus"]["revision"]
        files["v6-start.safetensors"] = z.read("best/adapter_model.safetensors")

    with ZipFile(ROOT / "data/v5/v5-sft.zip") as z:
        benchmark = json.loads(z.read("v5-benchmark.json"))
    with ZipFile(ROOT / "runs/sft/urdubot-v5-results.zip") as z:
        parent = json.loads(z.read("training.json"))["run"]["parent"]
        assert parent["sha256"] == sha(files["v6-start.safetensors"])
        outputs = json.loads(z.read("outputs.json"))
        assert all(outputs[k] == v for k, v in benchmark["baselines"].items())
        assert len(outputs["v5"]) == len(benchmark["cases"]) == 292
        benchmark["baselines"] = outputs
        files["v6-benchmark.json"] = encode(benchmark)

    meta = dict(base=v3["model"], revision=v3["revision"], parent=parent,
                modules=cpt["settings"]["modules"], selection=sha(encode(selected)),
                hashes={k: sha(v) for k, v in files.items()})
    files["v6-manifest.json"] = encode(meta)
    DEST.parent.mkdir(parents=True, exist_ok=True)
    tmp = DEST.with_suffix(".tmp")
    with ZipFile(tmp, "w") as z:
        for name, data in files.items():
            z.writestr(ZipInfo(name), data, compress_type=ZIP_DEFLATED, compresslevel=3)
    with ZipFile(tmp) as z:
        assert z.testzip() is None and all(z.read(k) == v for k, v in files.items())
    tmp.replace(DEST)
    print(DEST, DEST.stat().st_size, "bytes")
    print("Manifest SHA-256", sha(files["v6-manifest.json"]))


if __name__ == "__main__":
    main()
