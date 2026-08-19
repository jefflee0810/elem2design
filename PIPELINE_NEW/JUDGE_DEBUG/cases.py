"""One judged turn, loaded back out of a finished run directory.

A "case" is everything the judge saw (or could have seen) at one turn: the plan, the canvas before
it, every candidate's render AND its raw element JSON, plus what the original run actually chose.
Loading from disk rather than re-running the pipeline is the whole point -- iterating on a prompt
should cost one API call, not a planner and a predictor.

Directory names may be `<index>_<design_id>` (newer runs) or a bare `<design_id>`; the design id
always comes from meta.json rather than from the name.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field


def _load(path, default=None):
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh) if path.endswith(".json") else fh.read()
    except Exception:
        return default


@dataclass
class Candidate:
    k: int
    png: str
    text: str                      # the predictor's raw element JSON for this candidate
    coverage: float | None = None
    meta: dict = field(default_factory=dict)


@dataclass
class Case:
    run: str
    dirname: str                   # what it is called on disk
    design_id: str
    turn: str                      # "turn_02"
    turn_index: int
    canvas: tuple[int, int]
    plan: dict                     # the `turn_plan` object
    plan_full: dict                # planner_plan.json in full (repairs, forced, ...)
    target_ids: list[int]
    render_text: list[str]
    candidates: list[Candidate]
    previous_canvas: str | None    # canvas as it stood before this turn, if any
    accepted_text: str             # what the run committed for this turn
    original_choice: int | None
    original_mode: str | None
    original_pool: list[int] | None = None   # `[CANDIDATE k]` in the run's prompt was pool[k]
    meta: dict = field(default_factory=dict)

    @property
    def label(self) -> str:
        return f"{self.dirname}/{self.turn}"

    @property
    def run_labels_were_shifted(self) -> bool:
        """Did the original run's `[CANDIDATE k]` mean something other than cand_k.png?

        run_pipeline judges only the candidates that pass the coverage gate and numbers them by
        their position in that pool, so a filtered pool renumbers the labels. Rare (2 of 1561
        turns) but it makes the saved prompt read wrong. The lab always labels by the real
        candidate index, so this only ever describes the run being compared against.
        """
        pool = self.original_pool
        return bool(pool) and pool != list(range(len(self.candidates)))

    def target_lines(self, *, asset_marker: bool = True) -> str:
        """`element 16: kind=text, text="..."` / `element 22: kind=image, asset=<image:asset:22>`.

        The image elements carry a real picture slot, exactly as the predictor's inventory does --
        the judge should see what each element actually is, not just where it landed. The marker is
        keyed so `build_prompt` can resolve it in text order; pass `asset_marker=False` for a
        text-only inventory.
        """
        out = []
        for i in self.target_ids:
            t = self.render_text[i] if i < len(self.render_text) else ""
            if t == "":
                if asset_marker and i in dict(self.group_assets()):
                    out.append(f"element {i}: kind=image, asset=<image:asset:{i}>")
                else:
                    out.append(f"element {i}: kind=image")
            else:
                out.append(f"element {i}: kind=text, text={json.dumps(t, ensure_ascii=False)}")
        return "\n".join(out)

    def previous_accepted(self) -> str:
        """Every element committed BEFORE this turn, as the run wrote it.

        Read back from each earlier turn's accepted.txt rather than from prediction.txt, so the
        values are the ones that were actually rendered onto the canvas this turn started from.
        """
        ddir = os.path.join(self.run, self.dirname)
        turns = sorted(t for t in os.listdir(ddir) if t.startswith("turn_"))
        out = []
        for t in turns[: self.turn_index]:
            p = os.path.join(ddir, t, "accepted.txt")
            if os.path.exists(p):
                out.append(open(p, encoding="utf-8").read().strip())
        return "\n".join(x for x in out if x)

    def previous_element_ids(self) -> list[int]:
        """Element indices placed before this turn, in the order they were committed."""
        seen, out = set(), []
        for m in re.finditer(r"\{[^{}]*\}", self.previous_accepted()):
            try:
                o = json.loads(m.group(0))
            except Exception:
                continue
            i = o.get("index")
            if isinstance(i, int) and i not in seen:
                seen.add(i)
                out.append(i)
        return out

    def assets_for(self, indices) -> list[tuple[int, str]]:
        """(element index, asset png) for the image elements among `indices`, in that order."""
        paths = self.meta.get("asset_paths") or []
        out = []
        for i in indices:
            t = self.render_text[i] if i < len(self.render_text) else ""
            if t == "" and i < len(paths) and paths[i] and os.path.exists(paths[i]):
                out.append((i, paths[i]))
        return out

    def element_lines(self, indices, *, asset_marker: bool = True) -> str:
        """`element 16: kind=text, text="..."` / `element 22: kind=image, asset=<image:asset:22>`.

        Image elements carry a real picture slot by default -- the judge cannot tell "this element
        is missing" from "this element is tiny" without seeing what it is supposed to be. Pass
        `asset_marker=False` for a text-only inventory.
        """
        have = dict(self.assets_for(indices)) if asset_marker else {}
        out = []
        for i in indices:
            t = self.render_text[i] if i < len(self.render_text) else ""
            if t == "":
                out.append(f"element {i}: kind=image, asset=<image:asset:{i}>" if i in have
                           else f"element {i}: kind=image")
            else:
                out.append(f'element {i}: kind=text, text={json.dumps(t, ensure_ascii=False)}')
        return "\n".join(out)

    def candidate_text_block(self) -> str:
        """The candidates' element JSON, labelled -- for prompts that judge the numbers too."""
        return "\n\n".join(f"[CANDIDATE {c.k} ELEMENTS]\n{c.text.strip()}" for c in self.candidates)

    def group_assets(self) -> list[tuple[int, str]]:
        """(element index, asset png) for the image elements of this group.

        These are the very pictures the predictor was shown for `asset=<image>`. The judge is not
        given them by the pipeline -- see `assets_block`.
        """
        paths = self.meta.get("asset_paths") or []
        out = []
        for i in self.target_ids:
            t = self.render_text[i] if i < len(self.render_text) else ""
            if t == "" and i < len(paths) and paths[i] and os.path.exists(paths[i]):
                out.append((i, paths[i]))
        return out

    def assets_block(self) -> str:
        """`[ELEMENT k ASSET]` + an <image> per image element, or "" when the group has none."""
        assets = self.group_assets()
        if not assets:
            return ""
        head = ("[WHAT THE IMAGE ELEMENTS OF THIS GROUP ACTUALLY ARE]\n"
                "The source artwork for each image element, before placement.\n\n")
        return head + "\n".join(f"[ELEMENT {i} ASSET]\n<image>\n" for i, _ in assets)


def _turn_dirs(design_dir: str) -> list[str]:
    return sorted(t for t in os.listdir(design_dir) if t.startswith("turn_"))


def load_case(run: str, dirname: str, turn: str) -> Case | None:
    ddir = os.path.join(run, dirname)
    tdir = os.path.join(ddir, turn)
    meta = _load(os.path.join(ddir, "meta.json"), {}) or {}
    plan_full = _load(os.path.join(tdir, "planner_plan.json"), {}) or {}
    plan = plan_full.get("turn_plan") or {}
    if not plan:
        return None

    cmeta = _load(os.path.join(tdir, "cand_meta.json"), {}) or {}
    per_cand = cmeta.get("candidates") or []
    cands, k = [], 0
    while os.path.exists(os.path.join(tdir, f"cand_{k}.png")):
        cm = per_cand[k] if k < len(per_cand) else {}
        cands.append(Candidate(
            k=k,
            png=os.path.join(tdir, f"cand_{k}.png"),
            text=_load(os.path.join(tdir, f"cand_{k}.txt"), "") or "",
            coverage=cm.get("coverage"),
            meta=cm,
        ))
        k += 1
    if not cands:
        return None

    turns = _turn_dirs(ddir)
    ti = turns.index(turn)
    prev = None
    if ti > 0:
        p = os.path.join(ddir, turns[ti - 1], "canvas.png")
        prev = p if os.path.exists(p) else None

    judge = _load(os.path.join(tdir, "judge.json"), {}) or {}
    canvas = meta.get("canvas") or [0, 0]
    return Case(
        run=run,
        dirname=dirname,
        design_id=meta.get("design_id") or dirname.split("_", 1)[-1],
        turn=turn,
        turn_index=ti,
        canvas=(int(canvas[0]), int(canvas[1])),
        plan=plan,
        plan_full=plan_full,
        target_ids=[int(i) for i in (plan.get("elements") or [])],
        render_text=meta.get("render_text") or [],
        candidates=cands,
        previous_canvas=prev,
        accepted_text=_load(os.path.join(tdir, "accepted.txt"), "") or "",
        original_choice=judge.get("chosen"),
        original_mode=judge.get("mode"),
        original_pool=judge.get("pool"),
        meta=meta,
    )


def design_dirs(run: str) -> list[str]:
    """Design directories, in dataset order when the run recorded an index prefix."""
    out = [d for d in os.listdir(run)
           if os.path.isdir(os.path.join(run, d))
           and os.path.exists(os.path.join(run, d, "meta.json"))]

    def key(d):
        head, _, _tail = d.partition("_")
        return (0, int(head), d) if head.isdigit() else (1, 0, d)

    return sorted(out, key=key)


def list_cases(run: str) -> list[tuple[str, str, int, object]]:
    """(dirname, turn, n_candidates, run's choice) for every judged turn -- cheaply.

    `iter_cases` builds a full Case, which opens meta.json, planner_plan.json, cand_meta.json and
    every cand_*.txt. That is ~10 files per turn and a run has ~1600 turns, so using it just to
    fill a dropdown made the browser take minutes to start. This reads one small json per turn and
    counts pngs by name.
    """
    out = []
    for dirname in design_dirs(run):
        ddir = os.path.join(run, dirname)
        for turn in _turn_dirs(ddir):
            tdir = os.path.join(ddir, turn)
            try:
                names = os.listdir(tdir)
            except OSError:
                continue
            n = sum(1 for f in names if f.startswith("cand_") and f.endswith(".png"))
            if n < 2:
                continue
            judge = _load(os.path.join(tdir, "judge.json"), {}) or {}
            out.append((dirname, turn, n, judge.get("chosen")))
    return out


def iter_cases(run: str, *, designs: list[str] | None = None, limit: int = 0,
               min_candidates: int = 2, only_distinct: bool = True):
    """Cases worth judging: at least `min_candidates`, and by default not all-identical.

    A turn whose candidates came out byte-identical tells you nothing about a prompt change, and
    those are common early in a design -- one background element, every sample the same.
    """
    n = 0
    for dirname in (designs or design_dirs(run)):
        ddir = os.path.join(run, dirname)
        if not os.path.isdir(ddir):
            continue
        for turn in _turn_dirs(ddir):
            case = load_case(run, dirname, turn)
            if case is None or len(case.candidates) < min_candidates:
                continue
            if only_distinct and len({c.text.strip() for c in case.candidates}) < 2:
                continue
            yield case
            n += 1
            if limit and n >= limit:
                return
