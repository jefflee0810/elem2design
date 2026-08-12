"""Write out the accumulated multi-turn conversation each model actually receives.

A run stores only the *new* user message per turn (`turn_NN/planner_prompt.txt`), because that is
all the orchestrator hands over. What the model sees is the whole conversation rebuilt from every
turn so far -- so the saved files look far shorter than the real input, and the growth is invisible.
This reconstructs the real thing, byte for byte, using the same code paths the pipeline uses:

  planner    `servers.planner_server.build_prompt`, a raw `<|im_start|>` string with no system
             message, `<image>` already replaced by `<|vision_start|><|image_pad|><|vision_end|>`
  predictor  `llava.conversation.layout_conv`, the committed turns replayed in order

Both keep one image list that grows with the conversation, and the k-th image binds to the k-th
placeholder across the *whole* conversation, so the manifest is printed in that order too.

Each half runs in its own env, because each tokenizer only loads there -- hence `--who`:

    conda run -n e2d_junhwan python PIPELINE_NEW/dump_conversation.py --who planner \
        --run /data/jaeho/jaeho/RESULTS/PIPELINE_TEST/run2 \
        --design 5a13faffd8141396fe9968a2 --out PIPELINE_NEW/examples
    python PIPELINE_NEW/dump_conversation.py --who predictor ...    # e2d

Token counts are best-effort: if the tokenizer will not load the text is still written, with "-"
in the count column. `--no-tokens` skips the load entirely.
"""
import argparse
import json
import os
import sys

POSTERGEN_SRC = "/home/cvlab19/project/junhwan/POSTERGEN/Qwen-VL-Series-Finetune/src"
REPO_ROOT = "/home/cvlab19/project/jaeho/elem2design"
QWEN_BASE = ("/data/jaeho/huggingface/hub/models--Qwen--Qwen3-VL-8B-Instruct/snapshots/"
             "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b")
LLAVA_CKPT = "/data/jaeho/TRAINED_MODEL/Llama-3.1-8B_group_planning_multiturn_discretized_final/checkpoint-2840"

for p in (POSTERGEN_SRC, REPO_ROOT, os.path.dirname(os.path.abspath(__file__))):
    if p not in sys.path:
        sys.path.insert(0, p)


def _tokenizer(path):
    try:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(path)
    except Exception as exc:
        print(f"[dump] 토크나이저 로드 실패 ({path}): {type(exc).__name__}; 토큰 수는 생략")
        return None


def turns_of(run, did):
    d = os.path.join(run, did)
    return sorted(t for t in os.listdir(d) if t.startswith("turn_"))


def _label(path, meta):
    """What this image is, for the manifest."""
    for i, a in enumerate(meta["asset_paths"]):
        if os.path.abspath(a) == os.path.abspath(path):
            return f"element {i}"
    if "crello_images_revised" in path:
        return "reference"
    if path.endswith("canvas.png") or "/turn_" in path:
        return "canvas (직전 turn 결과)"
    return "?"


def planner_text(run, did, meta, count_tokens):
    from servers.planner_server import build_prompt

    tok = _tokenizer(QWEN_BASE) if count_tokens else None
    turns, growth = [], []
    for t in turns_of(run, did):
        td = os.path.join(run, did, t)
        turns.append({
            "user_text": open(os.path.join(td, "planner_prompt.txt")).read(),
            "images": json.load(open(os.path.join(td, "planner_images.json"))),
        })
        prompt, images = build_prompt(turns)
        growth.append((t, len(turns), len(prompt),
                       len(tok(prompt)["input_ids"]) if tok else None,
                       prompt.count("<|image_pad|>")))
        # the *parsed* plan is what re-enters the history, not the raw generation
        plan = json.load(open(os.path.join(td, "planner_plan.json")))["turn_plan"]
        turns[-1]["assistant_text"] = json.dumps({"turn_plan": plan}, ensure_ascii=False)

    return prompt, images, growth, tok


def predictor_text(run, did, meta, count_tokens):
    from llava.conversation import layout_conv

    tok = _tokenizer(LLAVA_CKPT) if count_tokens else None
    # the eos string is what layout_conv separates turns with; read it without transformers so the
    # text is still exact when the tokenizer cannot be loaded in this env
    with open(os.path.join(LLAVA_CKPT, "tokenizer_config.json")) as fh:
        eos = json.load(fh)["eos_token"]
        eos = eos["content"] if isinstance(eos, dict) else eos

    hist, images, growth = [], [], []
    for t in turns_of(run, did):
        td = os.path.join(run, did, t)
        user = open(os.path.join(td, "predictor_prompt.txt")).read()
        images += json.load(open(os.path.join(td, "predictor_images.json")))
        conv = layout_conv.copy()
        conv.sep2 = eos
        for u, a in hist:
            conv.append_message("human", u)
            conv.append_message("gpt", a)
        conv.append_message("human", user)
        conv.append_message("gpt", None)      # open turn, this is where generation starts
        prompt = conv.get_prompt()
        growth.append((t, len(hist) + 1, len(prompt),
                       len(tok(prompt)["input_ids"]) if tok else None,
                       prompt.count("<image>")))
        hist.append([user, open(os.path.join(td, "accepted.txt")).read().strip()])
    return prompt, images, growth, tok


def render(title, note, prompt, images, growth, meta, run, did):
    out = ["=" * 88, title, f"design {did}   split {meta['split']}   canvas {meta['canvas']}",
           f"run {run}", "=" * 88, "", note, "",
           "turn 별 누적 크기 (매 turn 이전 전체가 접두로 남는다)",
           f"  {'turn':<9}{'대화 turn':>10}{'문자':>10}{'토큰':>9}{'placeholder':>13}"]
    for t, n, chars, ntok, slots in growth:
        out.append(f"  {t:<9}{n:>10}{chars:>10}{(ntok if ntok is not None else '-'):>9}{slots:>13}")
    out += ["", f"이미지 {len(images)}장 — placeholder 순서와 1:1 대응", ""]
    for k, p in enumerate(images):
        out.append(f"  [{k:>2}]  {_label(p, meta):<26} {p}")
    out += ["", "-" * 88,
            "아래가 마지막 turn 에 모델이 실제로 받는 문자열 전체다 (가공 없음)",
            "-" * 88, "", prompt]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--design", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-tokens", action="store_true")
    ap.add_argument("--who", choices=("planner", "predictor", "both"), default="both")
    args = ap.parse_args()

    meta = json.load(open(os.path.join(args.run, args.design, "meta.json")))
    os.makedirs(args.out, exist_ok=True)
    count = not args.no_tokens

    for who, fn, note in (
        ("planner", planner_text,
         "planner 서버의 build_prompt() 결과다. system 메시지가 없는 raw <|im_start|> 문자열이고,\n"
         "<image> 는 이미 <|vision_start|><|image_pad|><|vision_end|> 로 치환돼 있다.\n"
         "<|image_pad|> 는 이미지당 1개로 보이지만 processor 가 패치 수만큼 펼친다."),
        ("predictor", predictor_text,
         "llava 의 layout_conv 로 조립한 문자열이다. 마지막 'ASSISTANT:' 뒤가 생성 지점이고,\n"
         "채택된 후보(accepted.txt)만 히스토리에 들어간다 — 버려진 후보와 judge 판단은 안 들어간다."),
    ):
        if args.who not in (who, "both"):
            continue
        prompt, images, growth, tok = fn(args.run, args.design, meta, count)
        body = render(f"{who.upper()} — 누적 multi-turn conversation (마지막 turn 입력)",
                      note, prompt, images, growth, meta, args.run, args.design)
        path = os.path.join(args.out, f"{args.design}_{who}.txt")
        with open(path, "w") as fh:
            fh.write(body)
        n = f"{len(tok(prompt)['input_ids'])} tok" if tok is not None else ""
        print(f"{who:<10} turns {len(growth)}  images {len(images)}  "
              f"{len(prompt)} chars  {n}  -> {path}")


if __name__ == "__main__":
    main()
