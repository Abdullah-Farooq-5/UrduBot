"""Pack the V3 direct checkpoint, V6 refinement rows and frozen evaluation data."""
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data/v6/urdubot-v6-direct.zip"
DIRECT = "74ee90a6d451454439fc023b4dc6191c3e491d96c43a4d7b88ce931d1fc09aec"
V6 = "0912d250c99c5470e1f19e9505ebc8e00b0829aa070e63df1a3954cd0c71694c"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def main():
    with ZipFile(ROOT / "runs/sft/urdubot-v3-results.zip") as z:
        spec = json.loads(z.read("direct_sft.json"))["spec"]
        cfg = spec["settings"]
        weights = z.read("direct_sft/adapter/adapter_model.safetensors")
        assert spec["name"] == "direct_sft" and spec["adapter"] == sha(weights) == DIRECT
        assert json.loads(z.read("direct_sft/metrics.json"))[-1]["step"] == 2722

    with ZipFile(ROOT / "runs/sft/urdubot-v6-results.zip") as z:
        run = json.loads(z.read("training.json"))["run"]
        assert run["tag"] == "v6" and sha(z.read("adapter/adapter_model.safetensors")) == V6
        outputs = json.loads(z.read("outputs.json"))
        assert cfg["model"] == run["base"] and cfg["revision"] == run["revision"]
        assert (cfg["rank"], cfg["alpha"], cfg["modules"]) == (32, 64, run["modules"])
        first, refinement = run["stages"]
        for key in ("batch", "micro", "seed", "epochs", "eos_weight"):
            assert cfg[key] == first[key]
        assert cfg["sft_lr"] == first["peak_lr"] and first["steps"] == 2722

    with ZipFile(ROOT / "data/v6/urdubot-v6.zip") as z:
        manifest = z.read("v6-manifest.json")
        assert sha(manifest) == run["data"]
        hashes = json.loads(manifest)["hashes"]
        for name in ("train.jsonl", "val.jsonl"):
            assert cfg["hashes"][name] == hashes["v3-" + name]
        rows, benchmark = z.read("v4-data.json"), z.read("v6-benchmark.json")
        assert sha(rows) == hashes["v4-data.json"]
        assert sha(benchmark) == hashes["v6-benchmark.json"]
        bank = json.loads(benchmark)
        assert all(outputs[k] == v for k, v in bank["baselines"].items())
        ids = {q["id"] for q in bank["cases"]}
        assert len(ids) == 292 and set(outputs["v6"]) == set(outputs["v4"]) == ids
        bank["baselines"] = outputs

    files = {"v3-direct.safetensors": weights, "v4-data.json": rows,
             "direct-benchmark.json": encode(bank)}
    meta = dict(base=run["base"], revision=run["revision"], modules=run["modules"],
                parent=dict(arm="direct_sft", sft_steps=2722, cpt_steps=0, sha256=DIRECT),
                v6_manifest=run["data"], v6_adapter=V6, refinement=refinement,
                hashes={k: sha(v) for k, v in files.items()})
    files["v6-direct.json"] = encode(meta)
    # Fixed ZIP timestamps keep the input reproducible. Refuse to overwrite another bundle.
    if not DEST.exists():
        with ZipFile(DEST, "x") as z:
            for name, data in files.items():
                z.writestr(ZipInfo(name), data, compress_type=ZIP_DEFLATED, compresslevel=3)
    with ZipFile(DEST) as z:
        assert z.testzip() is None and set(z.namelist()) == files.keys()
        assert all(z.read(k) == v for k, v in files.items())
    print(DEST, DEST.stat().st_size, "bytes")
    print("Manifest SHA-256", sha(files["v6-direct.json"]))


if __name__ == "__main__":
    main()
