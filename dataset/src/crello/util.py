import io
import os
import re
from copy import deepcopy
from pathlib import Path

import datasets as ds
from common.io import read_json, read_pkl, write_pkl
from langchain.output_parsers import PydanticOutputParser
from layoutlib.hfds import sample_example
from layoutlib.hfds.crello import ADDITIONAL_FONT_PROPERTIES
from layoutlib.hfds.util import fill_missing_values
from layoutlib.schema import element_schema_factory, get_element_pydantic_model
from layoutlib.util import list_of_dict_to_dict_of_list
from opencole.renderer.auto_line import wrap_text_to_fit_box
from opencole.renderer.renderer import ExampleRenderer
from PIL import Image
from tqdm import tqdm


ROLE2INDEX = {"Background": 0, "Underlay": 1, "Logo/Image": 2, "Logo": 2, "Image": 2, "Text": 3, "Embellishment": 4}


INDEX2ROLE = {0: "Background", 1: "Underlay", 2: "Logo/Image", 3: "Text", 4: "Embellishment"}


CRELLO_ROLE_PATH = Path(__file__).parent.parent.parent / "dataset" / "role" / "crello_role.pkl"


def role_factory(folder: str = None, overwrite: bool = False):
    role_path = CRELLO_ROLE_PATH
    if role_path.exists() and not overwrite:
        role = read_pkl(role_path)
    else:
        assert folder is not None
        folder = Path(folder)
        role = {}
        for sub_folder in tqdm(folder.glob("*"), desc="process role..."):
            idx = sub_folder.stem
            role[idx] = list()
            for ele in sorted(sub_folder.glob("*.json"), key=lambda x: int(x.stem)):
                ele = read_json(ele)
                role[idx].append(ROLE2INDEX.get(ele["role"], 4))
        write_pkl(role_path, role)
    return role


def ele_image_factory(folder: str):
    folder = Path(folder)
    image_path = {}
    for sub_folder in tqdm(folder.glob("*"), desc="processing ele image..."):
        idx = sub_folder.stem
        image_path[idx] = sorted(sub_folder.glob("ele_*.png"), key=lambda x: int(x.stem.replace("ele_", "")))
        image_path[idx] = [str(Path(*path.parts[-2:])) for path in image_path[idx]]
    return image_path


CRELLO_FEATURES = ds.Features(
    {
        "id": ds.Value("string"),
        "length": ds.Value("int32"),
        "canvas_width": ds.Value("int32"),
        "canvas_height": ds.Value("int32"),
        "preview": ds.Image(),
        "type": ds.Sequence(ds.Value("string")),
        "left": ds.Sequence(ds.Value("float32")),
        "top": ds.Sequence(ds.Value("float32")),
        "width": ds.Sequence(ds.Value("float32")),
        "height": ds.Sequence(ds.Value("float32")),
        "angle": ds.Sequence(ds.Value("float32")),
        "image": ds.Sequence(ds.Image()),
        "text": ds.Sequence(ds.Value("string")),
        "font": ds.Sequence(ds.Value("string")),
        "font_size": ds.Sequence(ds.Value("float32")),
        "font_bold": ds.Sequence(ds.Sequence(ds.Value("bool"))),
        "font_italic": ds.Sequence(ds.Sequence(ds.Value("bool"))),
        "text_color": ds.Sequence(ds.Sequence(ds.Value("string"))),
        "text_line": ds.Sequence(ds.Sequence(ds.Value("int32"))),
        "text_align": ds.Sequence(ds.Value("string")),
        "capitalize": ds.Sequence(ds.Value("bool")),
        "line_height": ds.Sequence(ds.Value("float32")),
        "letter_spacing": ds.Sequence(ds.Value("float32")),
        # predictions carry no opacity, but the renderer reads it whenever OPENCOLE_APPLY_OPACITY
        # is set -- without the field the whole render raises KeyError and the canvas comes out blank
        "opacity": ds.Sequence(ds.Value("float32")),
    }
)


def convert_for_renderer(example: dict):
    example_new = deepcopy(example)
    N = example_new["length"]

    # set initial values
    example_new["text_color"] = [[] for _ in range(N)]
    example_new.setdefault("opacity", [1.0] * N)   # fully opaque: a prediction has none to apply
    example_new["text_line"] = [[] for _ in range(N)]
    example_new["type"] = [None for _ in range(N)]
    for key in ADDITIONAL_FONT_PROPERTIES:
        example_new[f"font_{key}"] = [[] for _ in range(N)]

    for i in range(example_new["length"]):
        color = example_new["color"][i]
        example_new["angle"][i] = example_new["angle"][i] or 0.0
        if example_new["text"][i] != "":
            text = example_new["text"][i]
            example_new["type"][i] = "textElement"

            text_line, line_index = [], 0
            for char in text:
                if char == "\n":
                    line_index += 1
                text_line.append(line_index)
            example_new["text_line"][i] = text_line

            try:
                example_new["text_color"][i] = [f"rgba({int(color[0])}, {int(color[1])}, {int(color[2])}, 1)" for _ in range(len(text))]
            except:
                example_new["text_color"][i] = ["rgba(255, 255, 255, 1)" for _ in range(len(text))]

            for key, prop in ADDITIONAL_FONT_PROPERTIES.items():
                example_new[f"font_{key}"][i] = [prop["default"] for _ in range(len(text))]
        else:
            example_new["type"][i] = "imageElement"

    example_new["capitalize"] = [num == "true" for num in example_new["capitalize"]]

    del example_new["color"]

    return example_new


_, features = sample_example("crello")
renderer = ExampleRenderer(features=CRELLO_FEATURES)
element_parser = PydanticOutputParser(  # type: ignore
    pydantic_object=get_element_pydantic_model(
        schema=element_schema_factory("vista"),
    )
)


NUM_POS_BINS = 224
_POS_TOKEN_RE = re.compile(r"^pos_(\d+)$")


def unmap_pos_tokens(element_str, canvas_width, canvas_height, num_bins=NUM_POS_BINS):
    """Convert discretized bbox tokens (pos_<bin>) back to pixel coords for rendering.

    left/width are unmapped over canvas_width, top/height over canvas_height. No-op when the
    element contains no pos_ tokens (i.e. normal numeric bbox), so it is safe on any prediction.
    """
    if "pos_" not in element_str:
        return element_str
    import json
    try:
        d = json.loads(element_str)
    except Exception:
        return element_str
    axis_dim = {"left": canvas_width, "width": canvas_width,
                "top": canvas_height, "height": canvas_height}
    changed = False
    for k, dim in axis_dim.items():
        v = d.get(k)
        if isinstance(v, str):
            m = _POS_TOKEN_RE.match(v)
            if m:
                d[k] = round(int(m.group(1)) / (num_bins - 1) * dim)
                changed = True
    return json.dumps(d) if changed else element_str


def render(prediction, image_base, render_image, render_text, canvas_width, canvas_height, text_from="GT", auto_newline=False):
    layout = []
    elements = re.findall(r"{.*?}", prediction, re.DOTALL)

    for element in elements:
        if element != "{}":
            try:
                element = unmap_pos_tokens(element, canvas_width, canvas_height)
                element = element_parser.parse(element)
                element = element.dict()
                if text_from == "GT":
                    element["text"] = render_text[element["index"]]
                elif text_from == "pred":
                    assert "text" in element and element["text"] is not None

                if auto_newline:
                    element["text"] = element["text"].replace("\n", " ")
                    element["text"] = wrap_text_to_fit_box(
                        element["width"], element["text"], element["font"], element["font_size"], element["letter_spacing"], element["capitalize"]
                    )
                try:
                    element["image"] = Image.open(os.path.join(image_base, render_image[element["index"]]))
                except:
                    element["image"] = Image.open("app/placeholder.png")
                layout.append(element)
            except Exception as e:
                print(e)
                pass

    hfds = list_of_dict_to_dict_of_list(layout)
    hfds["length"] = len(hfds["index"])
    hfds["canvas_width"] = canvas_width
    hfds["canvas_height"] = canvas_height
    image_bytes = renderer.render(example=fill_missing_values(convert_for_renderer(hfds), features), max_size=max(canvas_width, canvas_height))
    image = Image.open(io.BytesIO(image_bytes))
    return image


def reorder_elements_by_order(prediction):
    """Reorder elements for rendering by their predicted "order" field.

    render() draws elements in the sequence they appear in the prediction string. This
    returns an equivalent string where, within each layer ("$$$$$"-delimited chunk), the
    element JSONs are sorted by their integer "order" field ascending (0 = drawn first).
    For multi-turn the order is the per-layer rank; for single-turn (one chunk) it is the
    global render order. Elements without an "order" key keep their position (key 0, stable).
    """
    import json

    def _key(elem):
        try:
            return json.loads(elem).get("order", 0)
        except Exception:
            return 0

    rebuilt = []
    for chunk in prediction.split("$$$$$"):
        elems = [e for e in re.findall(r"{.*?}", chunk, re.DOTALL) if e.strip() != "{}"]
        if not elems:
            rebuilt.append(chunk)
            continue
        rebuilt.append(" ##### " + " ".join(sorted(elems, key=_key)) + " ")
    return "$$$$$".join(rebuilt)


def reorder_elements_by_order_global(prediction):
    """GLOBAL z-order render: collapse EVERY turn chunk and sort ALL elements by 'order' ascending.

    For group-multiturn the 'order' field is a GLOBAL z-rank, but elements are predicted group by
    group and groups interleave in z (~72% of designs). reorder_elements_by_order sorts only within
    each turn chunk and stacks groups in turn order, so the global order is lost. This flattens the
    whole accumulated prediction into ONE chunk sorted by 'order' -> correct global stacking, and it
    re-sorts the FULL running prediction each turn so intermediate canvases are also correct.
    Missing 'order' -> 0 (stable). (Role-multiturn keeps the per-layer chunk-wise reorder instead.)
    """
    import json

    def _key(elem):
        try:
            return json.loads(elem).get("order", 0)
        except Exception:
            return 0

    elems = [e for e in re.findall(r"{.*?}", prediction, re.DOTALL) if e.strip() != "{}"]
    if not elems:
        return prediction
    return " ##### " + " ".join(sorted(elems, key=_key)) + " $$$$$ "


def reorder_elements_by_index(prediction):
    """Reorder ALL predicted elements for rendering by their "index" field ascending.

    For the 'semantic order' variant the multi-turn PREDICTION order (bg, logo, text, underlay,
    embellishment) differs from the RENDER z-order, but the element index is still the original
    role-sorted z-order (index ascending == background-most .. front-most). render() draws in
    appearance order, so we collapse every layer into ONE chunk sorted by "index" to restore the
    original stacking (e.g. a late-predicted underlay is drawn beneath the earlier text). Global
    sort (not per-layer) because z-order spans layers. Missing "index" -> 0 (stable).
    """
    import json

    def _key(elem):
        try:
            return json.loads(elem).get("index", 0)
        except Exception:
            return 0

    elems = [e for e in re.findall(r"{.*?}", prediction, re.DOTALL) if e.strip() != "{}"]
    if not elems:
        return prediction
    return " ##### " + " ".join(sorted(elems, key=_key)) + " $$$$$ "


def reorder_elements_by_relation(prediction):
    """Reorder elements for rendering from a predicted topological z-order graph.

    The prediction holds a {"Topological Relationship": [...]} object plus the element JSONs.
    Each relation "element i back element j" means i is rendered behind j (drawn first);
    "element i front element j" means the opposite. Elements are topologically sorted so every
    'back' element precedes the element it sits behind; unconstrained pairs keep appearance order
    (stable tie-break). Cycles fall back to appearance order. Returns a render-ready string with
    the elements in stacking order (the relation object is dropped).
    """
    import heapq
    import json

    rebuilt = []
    for chunk in prediction.split("$$$$$"):
        objs = [o for o in re.findall(r"{.*?}", chunk, re.DOTALL) if o.strip() != "{}"]
        rels, elems, idx_of = [], [], {}
        for o in objs:
            try:
                d = json.loads(o)
            except Exception:
                continue
            if "Topological Relationship" in d:
                rels = d["Topological Relationship"]
            elif "index" in d:
                elems.append(o)
                idx_of[d["index"]] = o
        if not elems:
            rebuilt.append(chunk)
            continue

        appear = {idx: p for p, idx in enumerate(json.loads(e)["index"] for e in elems)}
        edges = {}                       # a -> set(b): a drawn before b
        indeg = {idx: 0 for idx in idx_of}
        seen = set()
        for r in rels:
            m = re.match(r"\s*element\s+(\d+)\s+(back|front)\s+element\s+(\d+)", str(r))
            if not m:
                continue
            i, kind, j = int(m.group(1)), m.group(2), int(m.group(3))
            if i not in indeg or j not in indeg:
                continue
            a, b = (i, j) if kind == "back" else (j, i)   # a before b
            if a == b or (a, b) in seen:
                continue
            seen.add((a, b))
            edges.setdefault(a, set()).add(b)
            indeg[b] += 1

        heap = [(appear[n], n) for n in indeg if indeg[n] == 0]
        heapq.heapify(heap)
        placed = []
        while heap:
            _, n = heapq.heappop(heap)
            placed.append(n)
            for b in edges.get(n, ()):
                indeg[b] -= 1
                if indeg[b] == 0:
                    heapq.heappush(heap, (appear[b], b))
        if len(placed) < len(indeg):     # cycle: append leftovers in appearance order
            placed += sorted((n for n in indeg if n not in set(placed)), key=lambda n: appear[n])

        rebuilt.append(" ##### " + " ".join(idx_of[n] for n in placed) + " ")
    return "$$$$$".join(rebuilt)


def reorder_elements_by_relation_v2(prediction):
    """Reorder elements for rendering from a predicted compact z-edge list `{"z": "A>B, ..."}`.

    Each edge "A>B" means element A is rendered IN FRONT OF B (A drawn after B). We topologically
    sort so every B precedes the A in front of it; unconstrained pairs keep appearance order
    (stable tie-break); cycles fall back to appearance order. Returns a render-ready string with
    the elements in stacking order (the `z` object is dropped).
    """
    import heapq
    import json

    rebuilt = []
    for chunk in prediction.split("$$$$$"):
        objs = [o for o in re.findall(r"{.*?}", chunk, re.DOTALL) if o.strip() != "{}"]
        zstr, elems, idx_of = None, [], {}
        for o in objs:
            try:
                d = json.loads(o)
            except Exception:
                continue
            if "z" in d and "index" not in d:
                zstr = d["z"]
            elif "index" in d:
                elems.append(o)
                idx_of[d["index"]] = o
        if not elems:
            rebuilt.append(chunk)
            continue

        appear = {idx: p for p, idx in enumerate(json.loads(e)["index"] for e in elems)}
        edges = {}                       # b -> set(a): b drawn before a  (a in front of b)
        indeg = {idx: 0 for idx in idx_of}
        seen = set()
        for m in re.finditer(r"(\d+)\s*>\s*(\d+)", zstr or ""):
            a, b = int(m.group(1)), int(m.group(2))   # "a>b": a in front of b -> b before a
            if a not in indeg or b not in indeg or a == b or (b, a) in seen:
                continue
            seen.add((b, a))
            edges.setdefault(b, set()).add(a)
            indeg[a] += 1

        heap = [(appear[n], n) for n in indeg if indeg[n] == 0]
        heapq.heapify(heap)
        placed = []
        while heap:
            _, n = heapq.heappop(heap)
            placed.append(n)
            for w in edges.get(n, ()):
                indeg[w] -= 1
                if indeg[w] == 0:
                    heapq.heappush(heap, (appear[w], w))
        if len(placed) < len(indeg):     # cycle: append leftovers in appearance order
            placed += sorted((n for n in indeg if n not in set(placed)), key=lambda n: appear[n])

        rebuilt.append(" ##### " + " ".join(idx_of[n] for n in placed) + " ")
    return "$$$$$".join(rebuilt)
