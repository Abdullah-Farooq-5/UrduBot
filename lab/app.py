"""UrduBot Lab. Run the same single-turn prompt on one or two LoRA adapters."""
import os
import time
from functools import lru_cache
from html import escape
from pathlib import Path

import spaces
import torch
import gradio as gr
from huggingface_hub import snapshot_download
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = "Qwen/Qwen2.5-0.5B"
BASE_REV = "060db6499f32faf8b98477b0a26969ef7d8b9987"
OWNER = "doooodaaaahhhh"
RELEASE = "e053b1a21e09c0147163dbba6ab649addc53e399"
ADAPTER_REV = "3d33674c6b92656cc511eac5de6b2e0c5f80042c"
MODELS = {
    "V6": ("v6", "Full CPT · two supervised stages"),
    "V6 Direct": ("v6_direct", "No CPT · two supervised stages"),
    "V5": ("v5", "Full CPT · alternative instruction mix"),
    "V4": ("v4", "Short CPT · two supervised stages"),
    "V3 CPT": ("v3_cpt", "Short CPT · first supervised stage"),
    "V3 Direct": ("v3_direct", "No CPT · first supervised stage"),
}
TASKS = {
    "Ask a question": "",
    "Urdu → English": "Translate into English. Return only the translation.\n\n",
    "English → Urdu": "اردو میں ترجمہ کریں۔ صرف ترجمہ لکھیں۔\n\n",
    "Summarize in English": "Summarize in one sentence. ",
    "Summarize in Urdu": "درج ذیل عبارت کا خلاصہ ایک جملے میں لکھیں۔\n\n",
}
EXAMPLES = [
    ("Geography", "Ask a question", "کینیا کس براعظم میں واقع ہے؟"),
    ("Class notes", "Urdu → English", "کیا آپ کلاس کے بعد مجھے نوٹس بھیج سکتے ہیں؟"),
    ("Refund", "English → Urdu", "Please refund the extra 80 rupees."),
    ("Ages", "Ask a question", "حسن کی عمر 14 سال ہے۔ ندا اس سے 3 سال بڑی ہے۔ ندا کی عمر کتنی ہے؟"),
    ("Library", "Summarize in English", "The library closed for renovations in March. It reopened in May with a new reading room."),
]
COMPARE, SINGLE = "Compare models", "Single model"
DEVICE = "cuda" if os.getenv("SPACE_ID") or torch.cuda.is_available() else "cpu"


def weights(name, revision):
    local = os.getenv("URDUBOT_WEIGHTS")
    if local:
        return Path(local) / name
    return Path(snapshot_download(
        f"{OWNER}/{name}", revision=revision, token=False,
        allow_patterns=["*adapter_config.json", "*adapter_model.safetensors"],
    ))


@lru_cache(maxsize=1)
def load():
    tok = AutoTokenizer.from_pretrained(BASE, revision=BASE_REV)
    base = AutoModelForCausalLM.from_pretrained(
        BASE, revision=BASE_REV, use_safetensors=True, attn_implementation="sdpa",
        dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
    )
    model = PeftModel.from_pretrained(base, str(weights("UrduBot-V6", RELEASE)), adapter_name="v6", torch_device="cpu")
    others = weights("UrduBot-Adapters", ADAPTER_REV)
    for name, _ in MODELS.values():
        if name != "v6":
            model.load_adapter(str(others / name), adapter_name=name, is_trainable=False, torch_device="cpu")
    return tok, model.eval().to(DEVICE)


def encode(task, text):
    if task not in TASKS or not text or not text.strip():
        raise gr.Error("Enter a question or choose an example.")
    if len(text) > 3000 or "<|" in text or "|>" in text:
        raise gr.Error("Use plain text up to 3,000 characters without chat markers.")
    prompt = f"<|im_start|>user\n{TASKS[task]}{text.strip()}<|im_end|>\n<|im_start|>assistant\n"
    tokenizer, _ = load()
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    if len(ids) > 512:
        raise gr.Error(f"Prompt uses {len(ids)} tokens. Shorten it to 512 including instructions.")
    return ids


def infer(ids, names):
    tokenizer, model = load()
    batch = torch.tensor([ids], device=DEVICE)
    stops = [151645, tokenizer.eos_token_id]
    replies = []
    for label in names:
        model.set_adapter(MODELS[label][0])
        model.eval()
        start = time.perf_counter()
        with torch.inference_mode():
            result = model.generate(
                input_ids=batch, attention_mask=torch.ones_like(batch),
                do_sample=False, use_cache=True, max_new_tokens=160,
                repetition_penalty=1.08, eos_token_id=stops, pad_token_id=tokenizer.eos_token_id,
            )[0, len(ids):].tolist()
        elapsed = time.perf_counter() - start
        answer = tokenizer.decode(result, skip_special_tokens=True).strip()
        capped = len(result) == 160 and result[-1] not in stops
        replies.append((label, answer, len(result), elapsed, capped))
    return replies


def result_html(label, answer="", count=None, seconds=None, capped=False):
    description = MODELS[label][1]
    if count is None:
        body = '<span class="muted">Your response will appear here.</span>'
        caption = "Ready"
    else:
        body = escape(answer) or '<span class="muted">No text generated. Try rephrasing.</span>'
        caption = f"{count} tokens &nbsp;·&nbsp; {seconds:.1f} s" + (" &nbsp;·&nbsp; Limit reached" if capped else "")
    return (
        f'<div class="detail">{description}</div>'
        f'<div class="answer" dir="auto">{body}</div>'
        f'<div class="stats"><b>{escape(label)}</b><span>{caption}</span></div>'
    )


@spaces.GPU(duration=55)
def run(mode, task, text, a, b):
    if mode not in (COMPARE, SINGLE) or a not in MODELS or b not in MODELS:
        raise gr.Error("Choose models from the list.")
    if mode == COMPARE and a == b:
        raise gr.Error("Choose two different models, or switch to Single model.")
    names = [a, b] if mode == COMPARE else [a]
    replies = infer(encode(task, text), names)
    return result_html(*replies[0]), result_html(*replies[1]) if len(replies) == 2 else ""


CSS = """
.gradio-container {max-width:1120px!important;margin:auto!important;padding:22px 28px 36px!important;
 --ink:#172f37;--sub:#516470;--sea:#006b61;--pale:#e6f6f1;--line:#d8e3e1;
 --panel:#fff;--wash:#f5f8f7;--body-background-fill:var(--wash)}
.dark .gradio-container {--ink:#eef6f4;--sub:#a9c2c6;--sea:#73e1cb;--pale:#143d39;--line:#345050;--panel:#14262c;--wash:#102024}
#mast {display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap;padding:3px 0 17px;border-bottom:1px solid var(--line)}
#mast strong {font-size:21px;letter-spacing:-.6px;color:var(--ink)}
#mast .logo {display:inline-flex;align-items:center;gap:11px}
#mast .ur {font-size:22px;color:var(--sea);padding-inline-start:8px}
#mast nav {display:flex;align-items:center;gap:18px}
#mast a, .foot a {text-decoration:none!important;color:var(--sea)!important;font-weight:600;font-size:14px}
#mast a:hover,.foot a:hover{text-decoration:underline!important}
.intro h1 {color:var(--ink);font-weight:650;font-size:clamp(26px,3.4vw,38px);letter-spacing:-1.2px;line-height:1.2;margin:8px 0}
.intro p,.foot {color:var(--sub);font-size:15px;line-height:1.55}
#compose,#leftpanel,#rightpanel {border:1px solid var(--line)!important;border-radius:17px!important;
 background:var(--panel)!important;padding:18px 20px!important;gap:12px!important;box-shadow:0 3px 10px #142f3605}
#mode .wrap {gap:8px!important}
#mode label {padding:9px 15px!important;font-weight:600;border-radius:10px!important}
#mode label:has(input:checked){background:var(--pale)!important;border-color:var(--sea)!important;color:var(--sea)!important}
#mode label:has(input:checked) span{color:var(--sea)!important}
#prompt textarea {font-size:18px!important;line-height:1.65!important;unicode-bidi:plaintext;resize:vertical;padding:12px 14px!important}
#presets {gap:7px!important;align-items:center}
#presets button {flex:0 1 auto!important;min-width:0!important;width:auto!important;white-space:nowrap;
 font-size:13px;background:var(--wash)!important;color:var(--sub)!important;border:1px solid var(--line)!important;
 box-shadow:none!important;border-radius:20px!important;padding:7px 13px!important}
#presets button:hover{border-color:var(--sea)!important;color:var(--sea)!important}
#send {background:#00675e!important;border:1px solid #00675e!important;color:#fff!important;font-size:16px;border-radius:10px;min-height:46px}
#send:hover {background:#07514d!important}
#reset{border-radius:10px!important}
#leftpanel {border-top:3px solid #008b7c!important}
#rightpanel {border-top:3px solid #7661ac!important}
.detail,.stats{font-size:13px;color:var(--sub);line-height:1.5}
.answer {white-space:pre-wrap;overflow-wrap:anywhere;font-size:19px;line-height:1.65;color:var(--ink);padding:18px 0;min-height:112px}
.answer:dir(rtl) {font:24px/1.9 "Noto Naskh Arabic","Segoe UI",serif}
.muted{font-size:15px;color:var(--sub)}
.stats{display:flex;justify-content:space-between;border-top:1px solid var(--line);padding-top:12px}
.stats b{color:var(--ink)}.foot{font-size:13px;padding:6px 0}
@media(max-width:680px){.gradio-container{padding:12px!important}#compose,#leftpanel,#rightpanel{padding:13px!important}
#mast nav{gap:12px}.intro h1{font-size:27px}#presets button{padding:6px 10px!important}}
"""

HEADER = """
<div id="mast">
  <div class="logo">
    <svg width="38" height="38" viewBox="0 0 40 40" aria-hidden="true">
      <rect width="40" height="40" rx="12" fill="#00675e"/>
      <path d="M9 10h16a5 5 0 0 1 5 5v8a5 5 0 0 1-5 5h-4l-7 5v-5a5 5 0 0 1-5-5Z" stroke="white" stroke-width="2" fill="none"/>
      <path d="M14 16h11m-11 6h7" stroke="#a2efd9" stroke-width="2.6" stroke-linecap="round"/>
    </svg>
    <strong>UrduBot Lab</strong><span class="ur" dir="rtl" lang="ur">اردو بوٹ</span>
  </div>
  <nav>
    <a target="_blank" rel="noopener" href="https://github.com/Abdullah-Farooq-5/UrduBot">GitHub ↗</a>
    <a target="_blank" rel="noopener" href="https://github.com/Abdullah-Farooq-5/UrduBot/blob/main/report/UrduBot.pdf">Report ↗</a>
    <a target="_blank" rel="noopener" href="https://huggingface.co/doooodaaaahhhh/UrduBot-Adapters">Adapters ↗</a>
  </nav>
</div>
<div class="intro">
  <h1>How does pretraining change an answer?</h1>
  <p>Try a prompt in Urdu or English. Compare any two of six Qwen2.5-0.5B variants with identical decoding.</p>
</div>
"""


def panels(mode, a, b):
    compare = mode == COMPARE
    return (
        gr.update(visible=compare),
        gr.update(value="Compare answers  →" if compare else "Generate answer  →"),
        result_html(a), result_html(b),
    )


def preset(task, text):
    def select(a, b):
        return task, text, result_html(a), result_html(b)
    return select


def build_ui():
    with gr.Blocks(title="UrduBot Lab · Urdu and English") as demo:
        gr.HTML(HEADER)
        with gr.Column(elem_id="compose"):
            with gr.Row(equal_height=False):
                mode = gr.Radio([COMPARE, SINGLE], value=COMPARE, show_label=False,
                                container=False, elem_id="mode", scale=2, min_width=280)
                task = gr.Dropdown(list(TASKS), value=EXAMPLES[0][1], label="Task",
                                   min_width=210, scale=1, filterable=False)
            prompt = gr.Textbox(
                value=EXAMPLES[0][2], lines=2, max_lines=6, elem_id="prompt",
                label="Prompt", placeholder="Ask in English or Urdu…", max_length=3000,
            )
            with gr.Row(elem_id="presets"):
                examples = [gr.Button(label, size="sm", min_width=60) for label, _, _ in EXAMPLES]
            with gr.Row():
                send = gr.Button("Compare answers  →", variant="primary", elem_id="send", scale=5)
                reset = gr.Button("Clear", elem_id="reset", scale=1, min_width=80)

        with gr.Row(equal_height=True):
            with gr.Column(elem_id="leftpanel", min_width=285):
                a = gr.Dropdown(list(MODELS), value="V6", label="Model A", filterable=False)
                left = gr.HTML(result_html("V6"))
            with gr.Column(elem_id="rightpanel", min_width=285) as second:
                b = gr.Dropdown(list(MODELS), value="V6 Direct", label="Model B", filterable=False)
                right = gr.HTML(result_html("V6 Direct"))
        gr.HTML(
            '<div class="foot">Each prompt starts a new conversation. Check facts, amounts and names. '
            'Times measure generation only. Shared GPU access may involve a queue.</div>'
        )
        with gr.Accordion("What are we comparing?", open=False):
            gr.Markdown(
                "**V6 vs V6 Direct** compares the same two supervised stages with and without "
                "278 million tokens of continual pretraining (CPT). Both start from Qwen2.5-0.5B Base.\n\n"
                "**V3 CPT vs V3 Direct** compares short CPT against no CPT before a single supervised stage. "
                "**V4** adds translation refinement after short CPT. **V5** uses full CPT with a different instruction mix.\n\n"
                "All six adapters use rank 32. The app runs each selection live with greedy decoding, "
                "a repetition penalty of 1.08, up to 512 input tokens and 160 output tokens. "
                "The translation and summary tasks add a short instruction to both inputs.\n\n"
                "Built by **Abdullah Farooq** and **Huzaifa Ali Satti** · "
                "[V6 model card](https://huggingface.co/doooodaaaahhhh/UrduBot-V6)"
            )

        mode.input(panels, [mode, a, b], [second, send, left, right], queue=False, api_visibility="private")
        for control in (a, b, task):
            control.input(lambda x, y: (result_html(x), result_html(y)), [a, b], [left, right],
                          queue=False, api_visibility="private")
        for button, (_, name, value) in zip(examples, EXAMPLES):
            button.click(preset(name, value), [a, b], [task, prompt, left, right],
                         queue=False, api_visibility="private")
        reset.click(lambda x, y: ("", result_html(x), result_html(y)), [a, b], [prompt, left, right],
                    queue=False, api_visibility="private")
        gr.on(
            triggers=[send.click, prompt.submit], fn=run, inputs=[mode, task, prompt, a, b],
            outputs=[left, right], api_name="generate", concurrency_id="inference",
            concurrency_limit=1, show_progress="full",
        )
    return demo


if __name__ == "__main__":
    demo = build_ui()
    print("Launching UrduBot Lab", flush=True)
    demo.queue(max_size=12).launch(
        theme=gr.themes.Soft(primary_hue="teal", neutral_hue="slate"),
        css=CSS, footer_links=[], show_error=False, ssr_mode=False,
    )
