"""Re-run the predictor for one turn with the judge's rewritten layout_instruction.

When the judge answers `retry_with_feedback` it is saying the plan was right and the predictor
executed it badly. Testing that claim means actually asking the predictor again -- with the same
group, the same elements, the same conversation history, and only the instruction changed.

WHAT THE PREDICTOR SEES

Exactly what it saw the first time. The turns before this one are replayed from the run's own
`accepted.txt` and `canvas.png`, so the conversation, the images and the canvas are identical; the
only difference is the `layout_instruction` inside this turn's `current group` block. That is what
makes the comparison mean anything -- any change in the output comes from the instruction.

COST

This loads the predictor (8B) onto a GPU, so it is not part of the one-API-call loop the rest of
the lab is built around. Load it once and reuse it across cases:

    from retry import RetryRunner
    runner = RetryRunner(gpu="5")
    out = runner.run(case, "new instruction ...", n=5)
"""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from common import renderer_env  # noqa: E402,F401  -- pin flags before opencole is imported

import actions  # noqa: E402


def run_predictor(run: str) -> str:
    """The checkpoint that produced this run, or "" if it did not record one."""
    p = os.path.join(run, "run_config.json")
    return (json.load(open(p)).get("predictor_model") or "") if os.path.exists(p) else ""


def _plan_of(run, dirname, turn):
    p = os.path.join(run, dirname, turn, "planner_plan.json")
    return (json.load(open(p)).get("turn_plan") or {}) if os.path.exists(p) else {}


class RetryRunner:
    """Holds the predictor so a batch of retries pays for loading it once."""

    _render = None      # bound below, after the helper is defined

    def __init__(self, model_path: str | None = None, *, gpu: str | None = None,
                 device: str = "cuda"):
        if gpu is not None:
            os.environ["CUDA_VISIBLE_DEVICES"] = gpu       # must precede the torch import
        from predictor_session import DEFAULT_MODEL, load_predictor

        self.model_path = model_path or DEFAULT_MODEL
        self.proc, self.model = load_predictor(self.model_path, device=device)

    def _session(self, case, history=None, history_render=None):
        """A session whose history is this run's, up to but not including `case.turn`.

        `history` replaces the committed turns' TEXT with rewritten ones -- a judge that moves an
        element in z renumbers elements placed in earlier turns, and the predictor has to read the
        new numbers, not the ones still on disk.

        `history_render` is the same turns carrying global ranks. When a previously placed element
        moves, the canvases those turns produced are stale too, so they are redrawn from it rather
        than loaded from disk -- the canvas is what actually shows the predictor the state it is
        continuing from.
        """
        from common import design_data
        from predictor_session import QwenPredictorSession

        split = case.meta.get("split") or "test"
        record = design_data.load_records(split, [case.design_id])[case.design_id]
        sess = QwenPredictorSession(self.model, self.proc, record)

        ddir = os.path.join(case.run, case.dirname)
        turns = sorted(t for t in os.listdir(ddir) if t.startswith("turn_"))
        redrawn = self._redraw(case, history_render) if history_render else {}
        for k, t in enumerate(turns[: case.turn_index]):
            plan = _plan_of(case.run, case.dirname, t)
            accepted = (history[k] if history and k < len(history)
                        else open(os.path.join(ddir, t, "accepted.txt"), encoding="utf-8").read())
            canvas = redrawn.get(k) or os.path.join(ddir, t, "canvas.png")
            sess.replay(plan, plan.get("elements") or [], accepted, canvas)
        return sess, record

    def _redraw(self, case, chunks) -> dict:
        """{turn position: canvas png} for a history whose z-order changed."""
        out = {}
        base = os.path.join(self.scratch, case.dirname, case.turn)
        for k in range(len(chunks)):
            p = actions.render_chunks(case, chunks[: k + 1],
                                      os.path.join(base, f"canvas_{k:02d}.png"),
                                      order_mode="global")
            if p:
                out[k] = p
        return out

    def _mismatch(self, run: str) -> tuple[str, str]:
        """(blocking warning, harmless note) about replaying another checkpoint's turns.

        What matters is not the checkpoint but the training run behind it, because that is what
        fixes the meaning of `order`. Two checkpoints of the same run agree on it, so replaying one
        and resampling with the other is fine and only worth a note. Checkpoints from different
        training runs do not, and then a difference in the output says as much about the swap as
        about the instruction.
        """
        theirs = run_predictor(run)
        if not theirs or os.path.normpath(theirs) == os.path.normpath(self.model_path):
            return "", ""
        train_a = os.path.basename(os.path.dirname(os.path.normpath(theirs)))
        train_b = os.path.basename(os.path.dirname(os.path.normpath(self.model_path)))
        if train_a == train_b:
            note = (f"replaying {os.path.basename(theirs)} with "
                    f"{os.path.basename(self.model_path)} -- same training run ({train_a}), so "
                    f"`order` means the same thing in both")
            print(f"[retry] {note}")
            return "", note
        msg = (f"this run was predicted by {train_a}/{os.path.basename(theirs)}, the retry uses "
               f"{train_b}/{os.path.basename(self.model_path)}; different training runs disagree "
               f"about what `order` means")
        print(f"[retry] WARNING: {msg}")
        return msg, ""

    def run(self, case, layout_instruction: str, *, n: int = 5, temperature: float = 1.0,
            top_p: float = 0.95, out_dir: str | None = None, order_mode: str | None = None,
            history: list[str] | None = None, history_render: list[str] | None = None):
        """Sample this turn again under a new instruction. Returns the candidates and renders."""
        plan = dict(case.plan)
        before = plan.get("layout_instruction", "")
        plan["layout_instruction"] = layout_instruction

        mismatch, ckpt_note = self._mismatch(case.run)
        self.scratch = out_dir or os.path.join(HERE, "OUT", "retry")
        sess, record = self._session(case, history, history_render)
        cands, _prompt, _images = sess.sample(plan, case.target_ids, n=n,
                                              temperature=temperature, top_p=top_p)

        # the run's own typography, so a retry candidate and the candidate it is compared against
        # differ by the instruction and nothing else
        from run_pipeline import gt_text_attrs
        attrs = gt_text_attrs(record)

        renders, texts = [], []
        for k, raw in enumerate(cands):
            cand = _sanitise(raw, case, record, attrs)
            texts.append(cand.line)
            if out_dir:
                os.makedirs(out_dir, exist_ok=True)
                p = os.path.join(out_dir, f"retry_cand_{k}.png")
                renders.append(self._render(case, cand.line, p, history_render, order_mode))
        out = {
            "case": case.label,
            "layout_instruction_before": before,
            "layout_instruction_after": layout_instruction,
            "elements": case.target_ids,
            "raw": cands,
            "texts": texts,
            "renders": renders,
            "model": self.model_path,
            "temperature": temperature,
            "history_rewritten": history is not None,
        }
        if mismatch:
            out["checkpoint_mismatch"] = mismatch
        if ckpt_note:
            out["checkpoint_note"] = ckpt_note
        if out_dir:
            with open(os.path.join(out_dir, "retry.json"), "w", encoding="utf-8") as fh:
                json.dump(out, fh, ensure_ascii=False, indent=2)
        return out


def _render(self, case, line, out_path, history_render, order_mode):
    """The new candidate stacked on the history the session replayed.

    A fresh prediction numbers `order` within its own group while a rewritten history carries
    global ranks, and one render string cannot hold both -- so when the history was rewritten,
    everything is renumbered together before drawing.
    """
    if history_render is None:
        return actions.render_chunks(case, actions.previous_chunks(case) + [line], out_path,
                                     order_mode=order_mode)
    import zorder

    chunks = list(history_render) + [line]
    gmap = zorder.global_map([zorder.elements_of(c) for c in chunks])
    return actions.render_chunks(case, [zorder.renumber(c, gmap) for c in chunks], out_path,
                                 order_mode="global")


def _sanitise(raw, case, record, attrs):
    """Same cleanup the pipeline applies before rendering, so the pictures are comparable."""
    from common import parsing

    cand = parsing.sanitize_prediction(raw, case.target_ids, record, attrs)
    parsing.fill_missing(cand, case.target_ids, record, attrs,
                         next_order=900 + case.turn_index * 10)
    return cand


def main():
    import argparse

    import cases as cases_mod

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--design", required=True, help="directory name inside the run")
    ap.add_argument("--turn", required=True, help="e.g. turn_02")
    ap.add_argument("--instruction", required=True, help="the rewritten layout_instruction")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--gpu", default=None)
    ap.add_argument("--out", default=None, help="default: JUDGE_DEBUG/OUT/retry/<design>/<turn>")
    a = ap.parse_args()

    case = cases_mod.load_case(a.run, a.design, a.turn)
    if case is None:
        raise SystemExit(f"no case at {a.design}/{a.turn}")
    out_dir = a.out or os.path.join(HERE, "OUT", "retry", a.design, a.turn)

    runner = RetryRunner(gpu=a.gpu)
    res = runner.run(case, a.instruction, n=a.n, temperature=a.temperature, out_dir=out_dir,
                     order_mode=actions.run_order_mode(a.run))
    print(f"\n{res['case']}  elements {res['elements']}")
    print(f"  before: {res['layout_instruction_before'][:120]}")
    print(f"  after : {res['layout_instruction_after'][:120]}")
    for k, t in enumerate(res["texts"]):
        print(f"  cand {k}: {t[:120]}")
    print(f"\nwrote {out_dir}")


if __name__ == "__main__":
    main()


RetryRunner._render = _render
