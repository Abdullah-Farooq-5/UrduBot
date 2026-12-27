"""Run with streamlit run app.py from the UrduBot project."""

from pathlib import Path
import json
import zipfile
from threading import Lock

import streamlit as st

ROOT = Path(__file__).resolve().parent
BASE = "Qwen/Qwen2.5-0.5B"
REV = "060db6499f32faf8b98477b0a26969ef7d8b9987"
ARCHIVES = ROOT / "runs" / "sft"
V4 = ARCHIVES / "urdubot-v4-results.zip"
V4_SHA = "dcd6d7186ce7003be12b149314ac51544d277ed4f63b26528aac728853520fed"
V5 = ARCHIVES / "urdubot-v5-results.zip"
V5_SHA = "060aa7a8894c67a38a031f285afde77cb63d8851886fb2420dd921f4de10ee7b"
V6 = ARCHIVES / "urdubot-v6-results.zip"
V6_HUB_REV = "e053b1a21e09c0147163dbba6ab649addc53e399"
V6_SHA = "0912d250c99c5470e1f19e9505ebc8e00b0829aa070e63df1a3954cd0c71694c"
DIRECT = ARCHIVES / "urdubot-v6-direct-results.zip"
DIRECT_SHA = "4f884e2337753b23e531500af39644b380503f6af2145777728ce68f07166c43"
ADAPTER_HASHES = {"v4": V4_SHA, "v5": V5_SHA, "v6": V6_SHA, "v6_direct": DIRECT_SHA}
LABELS = {"cpt_sft": "CPT + SFT", "direct_sft": "Direct SFT"}

st.set_page_config(page_title="UrduBot", page_icon="✦", layout="centered")
st.markdown(
    """
<style>
.block-container {max-width: 50rem; padding-top: 3.5rem;}
.eyebrow {font: 650 .74rem/1.5 system-ui; letter-spacing: .13em; color: #108b79;}
.brand {display:flex; justify-content:space-between; align-items:baseline;
        font-size: 2.45rem; margin: .15rem 0 .5rem; font-weight:700;}
.brand span {font-weight:500; color:#108b79; font-size:2.1rem;}
[data-testid="stChatMessage"] {border-radius: 1rem; padding:1rem;}
[data-testid="stChatMessage"] p {line-height:1.9; white-space:pre-wrap;}
</style>
<div class="eyebrow">URDU  /  ENGLISH &nbsp; · &nbsp; QWEN 0.5B</div>
<div class="brand">UrduBot <span lang="ur" dir="rtl">اردو بوٹ</span></div>
""",
    unsafe_allow_html=True,
)


def previous_archive():
    for name in (
        "urdubot-v3-results.zip",
        "urdubot-v3-generations.zip",
        "urdubot-v2-results.zip",
        "urdubot-v2-models.zip",
        "pilot.zip",
    ):
        path = ARCHIVES / name
        if path.is_file():
            return path
    return None


def read_adapter(path, arm):
    import hashlib
    from safetensors.torch import load

    modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    shape = (32, 64)
    if arm == "v6" and not path.is_file():
        from huggingface_hub import hf_hub_download

        artifact = hf_hub_download(
            "doooodaaaahhhh/UrduBot-V6", "adapter_model.safetensors", revision=V6_HUB_REV, token=False
        )
        data = Path(artifact).read_bytes()
        expected = V6_SHA
        run = {"settings": {"experiment": arm}, "repetition_penalty": 1.08}
    else:
        with zipfile.ZipFile(path) as archive:
            if arm in ADAPTER_HASHES:
                training = json.loads(archive.read("training.json"))
                cfg = json.loads(archive.read("adapter/adapter_config.json"))
                if (
                    training["base"] != BASE or training["revision"] != REV
                    or training["run"]["tag"] != arm
                    or cfg["base_model_name_or_path"] != BASE
                    or (cfg["r"], cfg["lora_alpha"]) != shape
                    or set(cfg["target_modules"]) != set(modules)
                ):
                    raise ValueError(f"Incompatible {arm.upper()} adapter")
                data = archive.read("adapter/adapter_model.safetensors")
                expected = ADAPTER_HASHES[arm]
                run = {"settings": {"experiment": arm}, "repetition_penalty": 1.08}
            else:
                run = json.loads(archive.read("run.json"))
                cfg = run["settings"]
                if cfg.get("experiment") != "v3":
                    modules, shape = ["q_proj", "v_proj"], (8, 16)
                if (
                    (cfg["model"], cfg["revision"]) != (BASE, REV)
                    or (cfg["rank"], cfg["alpha"]) != shape
                    or cfg.get("modules", modules) != modules
                ):
                    raise ValueError("Incompatible adapter configuration")
                expected = json.loads(archive.read(arm + ".json"))["spec"]["adapter"]
                data = archive.read(arm + "/adapter/adapter_model.safetensors")
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("The adapter checksum does not match this run.")
    return load(data), (tuple(modules), shape), run


def build_model(spec):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    modules, shape = spec
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(BASE, revision=REV)
    base = AutoModelForCausalLM.from_pretrained(
        BASE, revision=REV, dtype=dtype, use_safetensors=True, attn_implementation="sdpa"
    )
    model = get_peft_model(
        base,
        LoraConfig(
            task_type="CAUSAL_LM",
            r=shape[0],
            lora_alpha=shape[1],
            target_modules=list(modules),
            lora_dropout=0.0,
            bias="none",
            inference_mode=True,
        ),
    )
    return model.eval().to(device), tok


class DemoRuntime:
    """One base model per server, with a single replaceable LoRA adapter."""

    def __init__(self):
        self.lock = Lock()
        self.active = self.spec = self.model = self.tok = self.run = None

    def select(self, path, arm):
        from peft import get_peft_model_state_dict, set_peft_model_state_dict

        key = (path, path.stat().st_mtime_ns if path.is_file() else V6_HUB_REV, arm)
        if key == self.active:
            return
        weights, spec, run = read_adapter(path, arm)
        if spec != self.spec:
            # Older pilot adapters have a different rank and target modules.
            if self.model is not None:
                import gc

                self.model = self.tok = self.spec = self.active = None
                gc.collect()
            self.model, self.tok = build_model(spec)
            self.spec = spec
        current = get_peft_model_state_dict(self.model)
        if weights.keys() != current.keys() or any(
            weights[k].shape != current[k].shape for k in current
        ):
            raise ValueError("Incomplete or incompatible adapter")
        # Never serve a partially updated adapter if copying the weights fails.
        self.active = None
        set_peft_model_state_dict(self.model, weights)
        self.run = run
        self.active = key


@st.cache_resource(show_spinner=False)
def shared_runtime():
    return DemoRuntime()


def answer(text, arm, path):
    runtime = shared_runtime()
    # Streamlit shares the model across tabs. Keep one adapter active for the entire reply.
    with runtime.lock:
        runtime.select(path, arm)
        return generate(text, runtime.model, runtime.tok, runtime.run)


def generate(text, model, tok, run):
    import torch

    prefix = f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n"
    batch = tok(prefix, return_tensors="pt", add_special_tokens=False, return_token_type_ids=False).to(
        model.device
    )
    length = batch.input_ids.shape[1]
    limit = 512 if run["settings"].get("experiment") in ("v3", *ADAPTER_HASHES) else 384
    cap = 160 if limit == 512 else 128
    if length > limit:
        raise ValueError(f"Shorten your question to fit the {limit}-token demo input limit.")
    with torch.inference_mode():
        output = model.generate(
            **batch,
            max_new_tokens=cap,
            do_sample=False,
            use_cache=True,
            repetition_penalty=run.get("repetition_penalty", 1.0),
            pad_token_id=tok.eos_token_id,
            eos_token_id=[151645, tok.eos_token_id],
        )[0, length:].tolist()
    limited = len(output) == cap and output[-1] not in (151645, tok.eos_token_id)
    return tok.decode(output, skip_special_tokens=True).strip(), limited


def show(role, text, limited=False):
    import html

    with st.chat_message(role):
        # Escape all model and user text before adding direction-aware markup.
        st.markdown(f'<p dir="auto">{html.escape(text)}</p>', unsafe_allow_html=True)
        if limited:
            st.caption("Reached the response token limit.")


def main():
    previous = previous_archive()
    options = {"v6": ("V6 · Full CPT + two-stage SFT", V6)}
    if DIRECT.is_file():
        options["v6_direct"] = ("V6 Direct · Two-stage SFT without CPT", DIRECT)
    if V4.is_file():
        options["v4"] = ("V4 · Short CPT + two-stage SFT", V4)
    if V5.is_file():
        options["v5"] = ("V5 · Full CPT + SFT", V5)
    if previous:
        version = "V3" if "-v3-" in previous.name else "V2" if "-v2-" in previous.name else "Pilot"
        for key, label in LABELS.items():
            options[key] = (f"{version} · {label}", previous)
    left, right = st.columns([3, 1], vertical_alignment="bottom")
    arm = left.selectbox("Model", list(options), format_func=lambda key: options[key][0])
    path = options[arm][1]
    st.caption({
        "v6": "278M pretraining tokens · Two supervised stages",
        "v6_direct": "No additional pretraining · Same two supervised stages",
        "v4": "10.24M pretraining tokens · Same two supervised stages",
    }.get(arm, "Selected archive · " + path.name))
    if right.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
    if st.session_state.get("arm") != arm:
        st.session_state.arm = arm
        st.session_state.messages = []
    if arm == "v6" and not path.is_file():
        st.caption("The first question downloads V6 and its base model from Hugging Face.")
    if path.name == "pilot.zip":
        st.warning("Pilot checkpoint · Responses often repeat or switch languages.")
    st.caption(
        "Each question is independent. Check translations carefully, especially dates, amounts and names."
    )
    for message in st.session_state.messages:
        show(*message)
    example = None
    if not st.session_state.messages:
        st.write("Try a prompt")
        for suggestion in [
            "کینیا کس براعظم میں واقع ہے؟",
            "Translate into English. Return only the translation.\n\nکیا آپ کلاس کے بعد مجھے نوٹس بھیج سکتے ہیں؟",
            "اردو میں ترجمہ کریں۔ صرف ترجمہ لکھیں۔\n\nPlease refund the extra 80 rupees.",
            "Summarize in one sentence. The library closed for renovations in March. It reopened in May with a new reading room.",
        ]:
            if st.button(suggestion, use_container_width=True):
                example = suggestion
    text = st.chat_input("Ask a question  ·  اپنا سوال لکھیں", max_chars=1500) or example
    if not text or not text.strip():
        return
    if "<|" in text or "|>" in text:
        st.warning("Please enter plain text without chat template markers.")
        return
    try:
        with st.spinner("Generating…"):
            response, limited = answer(text.strip(), arm, path)
    except (MemoryError, OSError, ValueError, KeyError, RuntimeError, zipfile.BadZipFile) as exc:
        if isinstance(exc, MemoryError) or getattr(exc, "winerror", None) == 1455 or "os error 1455" in str(exc):
            st.error("Windows ran out of available memory. Close other model sessions and retry.")
        else:
            st.error(str(exc))
        return
    response = response or "No text was generated."
    st.session_state.messages.extend([("user", text, False), ("assistant", response, limited)])
    st.rerun()


if __name__ == "__main__":
    main()
