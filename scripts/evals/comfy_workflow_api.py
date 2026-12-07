"""A ComfyUI UI workflow (the new frontend format, with `definitions.subgraphs`) to the API format `POST /prompt` takes.

Written for the Colab candidates of `video-enhance-vhs-refs`: Lightricks publishes its LTX-2.5 tiled-fusion workflows
only in the UI format, and the frontend (not the server) expands subgraphs, so a headless run needs this conversion.

How it works. Everything is a link in a table — the workflow's own at the top level, each subgraph definition's table
inside it — and every link becomes an edge or a value once node ids are made unique (inner ids are namespaced
`instance.inner`, so two instances of one subgraph cannot clash):
  - A link between ordinary nodes is an edge `[source id, source slot]`.
  - A link whose target is a boundary output (`target_id: -20`, slot = the definition output's index) says where an
    instance's output slot comes from; the outside links arriving at the instance are rewired to that inner source.
  - A link whose origin is a boundary input (`origin_id: -10`, slot = the definition input's index) is the instance's
    own input: its outside link when that input was wired, or one of the instance's `widgets_values` injected into the
    inner node's slot when it was left as a widget. One boundary input can feed several inner nodes (fan-out): every
    inner link from the same boundary slot gets it.
  - A `Reroute` is collapsed by following its single input link; a reroute inside a definition may lead back to that
    definition's boundary, which is the instance's input again.
Widget *values* are the other half: the UI keeps an unnamed `widgets_values` array per node, in the class's
INPUT_TYPES order (required then optional, socket-typed inputs taking no slot), and an input with
`control_after_generate` takes two slots (its value, then the control mode, which the API does not want). A widget the
UI wired as a link keeps a stale value in the array: the slot is still consumed, the link wins. The orders are read
from ComfyUI and ComfyUI-LTXVideo themselves (the same INPUT_TYPES() the server reads), not guessed from examples.

    uv run python scripts/evals/comfy_workflow_api.py WORKFLOW.json --comfy /tmp/ComfyUI --ltx /tmp/ComfyUI-LTXVideo \
        [--set NODE.INPUT=VALUE ...] [--text PLACEHOLDER=TEXT ...] [--out WORKFLOW.api.json]

`--set` applies an override after the conversion (numbers become ints/floats): `--set 5606.ic_lora=new.safetensors`.
`--text PLACEHOLDER=TEXT` writes TEXT into every PrimitiveStringMultiline whose own value is exactly PLACEHOLDER (set
the workflow's two text boxes to `POSITIVE` and `NEGATIVE` first, and this fills them per clip). Prints the API JSON
to stdout unless --out is given; unresolved or valueless inputs are listed on stderr as a check.

ComfyUI and ComfyUI-LTXVideo are clones, not installed packages: importing their classes needs what the server needs
(torch, diffusers, kornia, av, comfy-aimdo, comfy_kitchen, torchsde, simpleeval, aiohttp...), so run this in a venv
that has them. Nothing here touches the GPU.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
import types

# socket-carried types take no slot in widgets_values; everything else (INT, FLOAT, STRING, BOOLEAN, a list of options)
# is a widget. A list of options is a combo widget, so only a plain uppercase name here is a socket.
SOCKET_TYPES = {
    "IMAGE",
    "LATENT",
    "VAE",
    "MODEL",
    "CONDITIONING",
    "CLIP",
    "SAMPLER",
    "SIGMAS",
    "AUDIO",
    "VIDEO",
    "MASK",
    "CONTROL_NET",
    "CONTROL_APPLY",
    "WEBCAM",
    "UPLOAD",
    "PIPE_LINE",
}

LTX_MODULES = (
    "tiled_fusion_sampler",
    "tiled_fusion_sizes",
    "guide",
    "iclora",
    "latents",
    "easy_samplers",
    "conditioning_loader",
    "gemma_api_conditioning",
    "tiled_vae_decode",
    "audio_only",
    "gemma_encoder",
    "utiltily_nodes",
    "embeddings_connector",
    "dynamic_conditioning",
    "decoder_noise",
    "looping_sampler",
    "low_vram_loaders",
    "pyramid_blending",
    "sparse_tracks",
    "stg",
    "text_embeddings_connectors",
    "tiled_sampler",
    "tiled_fusion_plan",
    "iclora_attention",
    "latent_norm",
    "q8_nodes",
    "vanish_nodes",
)

CORE_V3 = {  # classes the video workflows use that register through ComfyUI's v3 extension, not NODE_CLASS_MAPPINGS
    "comfy_extras.nodes_video": ("LoadVideo", "SaveVideo", "GetVideoComponents", "CreateVideo"),
    "comfy_extras.nodes_audio": ("EmptyAudio", "AudioMerge"),
    "comfy_extras.nodes_images": ("GetImageSize",),
    "comfy_extras.nodes_math": ("ComfyMathExpression",),
    "comfy_extras.nodes_logic": ("ComfySwitchNode",),
    "comfy_extras.nodes_string": ("StringContains",),
    "comfy_extras.nodes_preview_any": ("PreviewAny",),
    "comfy_extras.nodes_primitive": ("PrimitiveStringMultiline",),
    "comfy_extras.nodes_custom_sampler": ("KSamplerSelect", "ManualSigmas"),
    "comfy_extras.nodes_textgen": ("TextGenerateLTX2Prompt",),
}


def load_classes(comfy_dir, ltx_dir):
    """class name -> {widgets: [(name, control_after_generate)], sockets: [name]}, in INPUT_TYPES order."""
    sys.path.insert(0, comfy_dir)
    ltxpkg = types.ModuleType("ltxnodes")  # the repo dir's name has a dash: make it importable under this name
    ltxpkg.__path__ = [ltx_dir]
    sys.modules["ltxnodes"] = ltxpkg
    import asyncio

    import nodes

    try:
        asyncio.run(nodes.init_extra_nodes())
    except Exception:  # a coroutine in some builds, plain in others; the classes we need are imported below anyway
        pass
    cls = dict(nodes.NODE_CLASS_MAPPINGS)
    for m in LTX_MODULES:
        try:
            __import__(f"ltxnodes.{m}")
        except Exception:  # a module that needs more than inference does (the HDR packs, for one)
            pass
    import ltxnodes.nodes_registry as reg

    cls.update(reg.NODE_CLASS_MAPPINGS)
    for mod, names in CORE_V3.items():
        m = importlib.import_module(mod)
        for n in names:
            if getattr(m, n, None) is not None:
                cls[n] = getattr(m, n)
    out = {}
    for name, c in cls.items():
        try:
            it = c.INPUT_TYPES()
        except Exception:  # noqa: S112 - a class whose schema needs more than inference does is simply skipped
            continue
        widgets, sockets = [], []

        def walk(group, widgets=widgets, sockets=sockets):
            """One input group: sockets by name, widgets as (name, control_after_generate, dynamic spec or None).
            A dynamic combo (COMFY_DYNAMICCOMBO_V3) is a widget whose selected key brings its own sub-widgets, so the
            entry carries the options spec for the slot walk to expand once the key's value is known."""
            for k, v in group.items():
                spec = v[0] if isinstance(v, (list, tuple)) and v else v
                opts = v[1] if isinstance(v, (list, tuple)) and len(v) > 1 else {}
                cag = bool(isinstance(opts, dict) and opts.get("control_after_generate"))
                if isinstance(spec, str) and spec in SOCKET_TYPES:
                    sockets.append(k)
                elif isinstance(spec, str) and spec == "COMFY_DYNAMICCOMBO_V3":
                    widgets.append((k, cag, opts))
                else:
                    widgets.append((k, cag, None))

        for gname, group in it.items():
            if gname != "hidden" and group and isinstance(group, dict):  # hidden inputs are the server's, never widgets
                walk(group, widgets, sockets)
        out[name] = dict(widgets=widgets, sockets=sockets)
    return out


class Converter:
    def __init__(self, workflow, classes):
        self.w = workflow
        self.classes = classes
        self.defs = {s["id"]: s for s in workflow.get("definitions", {}).get("subgraphs", [])}
        self.top = {l[0]: l for l in workflow["links"]}  # the workflow's own links: [id, from, fslot, to, tslot, type]
        self.nodes = {}  # id -> {type, title, slots: {widget name -> value}, input_names: [names by the UI's order]}
        self.reroutes = {}  # reroute id -> the link id of its single input
        self.table_of = {}  # reroute id -> None (the workflow's table) or the instance id (that definition's table)
        self.inst = {}  # instance id -> {inputs, by_name, wvals, wpos, links}
        self.defs_of = {}  # instance id -> its definition (for input names, resolved by inst_input)
        self.boundaries = {}  # (instance id, def input index) -> [(inner node id, inner input name), ...]
        self.outputs = {}  # (instance id, def output index) -> (inner node id, inner slot)
        self.edges = {}  # (target id, input name) -> [source id, slot] | a literal value

    # ---- nodes and their widget slots ------------------------------------------------------------------------------------------------------
    def add_node(self, node, prefix=""):
        nid = f"{prefix}{node['id']}"
        names = [i.get("name") for i in node.get("inputs") or []]
        if node["type"] == "Reroute":
            self.reroutes[nid] = next(i.get("link") for i in node.get("inputs") or [] if i.get("link") is not None)
            self.nodes[nid] = dict(type="Reroute", title="Reroute", slots={}, input_names=names)
            return nid
        wv = list(node.get("widgets_values") or [])
        slots, idx = {}, 0
        for name, cag, dyn in self.classes.get(node["type"], {}).get("widgets", []):
            val = wv[idx] if idx < len(wv) else None
            idx += 1
            if cag:
                idx += 1  # the control_after_generate mode that follows a seed is not an input the API takes
            slots[name] = val
            if dyn and isinstance(val, str):  # a dynamic combo: the selected key's own sub-widgets follow it
                for opt in dyn.get("options") or []:
                    if opt.get("key") == val:
                        subs = opt.get("inputs") or {}
                        for sub_group in subs.values():
                            if not isinstance(sub_group, dict):
                                continue
                            for sub, sv in sub_group.items():
                                sopts = sv[1] if isinstance(sv, (list, tuple)) and len(sv) > 1 else {}
                                slots[f"{name}.{sub}"] = wv[idx] if idx < len(wv) else None
                                idx += 1
                                if isinstance(sopts, dict) and sopts.get("control_after_generate"):
                                    idx += 1
                        break
        self.nodes[nid] = dict(
            type=node["type"], title=node.get("title") or node["type"], slots=slots, input_names=names
        )
        return nid

    def name_at(self, nid, slot):
        return self.nodes[nid]["input_names"][slot]

    # ---- where a link really starts -------------------------------------------------------------------------------------------------------
    def source(self, oid, oslot, ctx):
        """('edge', node id, slot) or ('value', v): what the link at (origin, slot) in context `ctx` (None = the
        workflow's own table, else the instance id) delivers."""
        oid = str(oid)
        if ctx is None:
            if oid in self.reroutes:
                l = self.top[self.reroutes[oid]]
                return self.source(l[1], l[2], None)
            if (oid, oslot) in self.outputs:
                inner, islot = self.outputs[(oid, oslot)]
                return self.source(inner, islot, self.inst_of[inner])
            return ("edge", oid, oslot)
        if oid in self.reroutes:  # a reroute inside the definition, whose own input may come from the boundary
            l = self.inst[ctx]["links"][self.reroutes[oid]]
            if l["origin_id"] == -10:
                return self.inst_input(ctx, l["origin_slot"])
            return self.source(f"{ctx}.{l['origin_id']}", l["origin_slot"], ctx)
        return ("edge", oid, oslot)

    def _is_socket(self, t):
        """A definition input's type is socket-carried (no widget slot) unless it is one of the widget scalars."""
        return not (isinstance(t, (list, tuple)) or (isinstance(t, str) and t not in SOCKET_TYPES and t.isupper()))

    def inst_input(self, iid, k):
        """The instance's input k (definition order): its outside link, or its own widget value."""
        name = self.defs_of[iid]["inputs"][k]["name"]
        inp = self.inst[iid]["by_name"].get(name)
        if inp is not None and inp.get("link") is not None:
            l = self.top[inp["link"]]
            return self.source(l[1], l[2], None)
        return ("value", self.inst[iid]["wvals"][self.inst[iid]["wpos"][k]])

    # ---- the walk --------------------------------------------------------------------------------------------------------------------------
    def run(self):
        self.inst_of = {}  # inner node id -> the instance it lives in
        for node in self.w["nodes"]:
            if node["type"] in self.defs:
                self.add_instance(node)
            else:
                nid = self.add_node(node)
                if node["type"] == "Reroute":
                    self.table_of[nid] = None
        # every boundary input is the instance's own input, wired or widget: resolve them all now that every
        # instance's outputs are known (a boundary may source from another instance's output through the outside link)
        for (iid, k), consumers in self.boundaries.items():
            got = self.inst_input(iid, k)
            for inner_id, name in consumers:
                self.edges[(inner_id, name)] = self.deliver(got)
        for l in self.top.values():  # the top-level wires to plain nodes; links into instances went to their boundaries
            oid, oslot, tid, tslot = str(l[1]), l[2], str(l[3]), l[4]
            if tid in self.inst:
                continue  # an instance's wired input: its boundary consumers were resolved above, from this same link
            self.edges[(tid, self.name_at(tid, tslot))] = self.deliver(self.source(oid, oslot, None))

    def deliver(self, got):
        return got[1] if got[0] == "value" else [got[1], got[2]]

    def add_instance(self, inst):
        d = self.defs[inst["type"]]
        iid = str(inst["id"])
        prefix = f"{iid}."
        wvals = list(inst.get("widgets_values") or [])
        inputs = inst.get("inputs") or []
        # the instance's widget values follow the definition's scalar-typed inputs (INT, FLOAT, STRING, BOOLEAN or a
        # list of options) in definition order; the instance's own inputs[] lists only a subset of the definition's
        # (those wired from outside, and a few exposed ones), so widget-ness comes from the definition, by name.
        widget_def = [k for k, di in enumerate(d["inputs"]) if not self._is_socket(di.get("type"))]
        if len(widget_def) != len(wvals):
            raise ValueError(f"instance {inst['id']}: {len(widget_def)} widget inputs, {len(wvals)} values")
        by_name = {i["name"]: i for i in inputs}
        wpos = {k: pos for pos, k in enumerate(widget_def)}
        links = {l["id"]: l for l in d.get("links") or []}
        self.inst[iid] = dict(inputs=inputs, by_name=by_name, wvals=wvals, wpos=wpos, links=links)
        self.defs_of[iid] = d
        for inner in d.get("nodes") or []:
            nid = self.add_node(inner, prefix)
            self.inst_of[nid] = iid
            if inner["type"] == "Reroute":
                self.table_of[nid] = iid
        for l in links.values():
            oid, oslot, tid, tslot = l["origin_id"], l["origin_slot"], l["target_id"], l["target_slot"]
            if tid == -20:  # a boundary output: where outside links to this instance's slot come from
                self.outputs[(iid, tslot)] = (f"{prefix}{oid}", oslot)
            elif oid == -10:  # a boundary input: noted here, delivered when the top-level wires are walked
                self.boundaries.setdefault((iid, oslot), []).append(
                    (f"{prefix}{tid}", self.name_at(f"{prefix}{tid}", tslot))
                )
            else:
                self.edges[(f"{prefix}{tid}", self.name_at(f"{prefix}{tid}", tslot))] = self.deliver(
                    self.source(f"{prefix}{oid}", oslot, iid)
                )

    # ---- the API prompt --------------------------------------------------------------------------------------------------------------------
    def api(self):
        out = {}
        for nid, n in self.nodes.items():
            if n["type"] in ("Reroute", "MarkdownNote", "Note"):
                continue  # UI-only: the server has no such classes, and they execute nothing
            spec = self.classes.get(n["type"], {})
            api_names = {name for name, _cag, _dyn in spec.get("widgets", [])} | set(spec.get("sockets", []))
            for name, _cag, dyn in spec.get("widgets", []):  # a dynamic combo's sub-widgets: flat "group.sub" names
                if isinstance(dyn, dict):
                    for opt in dyn.get("options") or []:
                        for g in (opt.get("inputs") or {}).values():
                            if isinstance(g, dict):
                                api_names |= {f"{name}.{sub}" for sub in g}

            def api_name(ui, api_names=api_names):
                """The server's name for one of the node's inputs: grouped inputs are 'group.sub' in the UI format,
                plain in the class's INPUT_TYPES (ComfyMathExpression's 'values.a' is the class's 'a'), while a
                dynamic combo's sub-widgets keep the dotted name the server itself asks for."""
                if ui in api_names:
                    return ui
                tail = str(ui).rsplit(".", 1)[-1]
                return tail if tail in api_names else ui

            inputs = {}
            for name, _cag, _dyn in spec.get("widgets", []):
                if (nid, name) in self.edges:  # a widget the UI wired: the link wins over the stale slot value
                    inputs[name] = self.edges[(nid, name)]
                elif n["slots"].get(name) is not None:
                    inputs[name] = n["slots"][name]
            for sub in n["slots"]:  # a dynamic combo's sub-widgets, filled above
                if "." in sub and sub not in inputs and n["slots"][sub] is not None:
                    inputs[sub] = n["slots"][sub]
            for ui in n["input_names"]:  # every wired input the node has, under the name the server wants
                if ui is None or (nid, ui) not in self.edges:
                    continue
                inputs[api_name(ui)] = self.edges[(nid, ui)]
            missing = [k for k, v in inputs.items() if v is None]
            if missing:
                print(f"  note: {nid} ({n['type']}) has no value for {missing}", file=sys.stderr)
            out[nid] = dict(
                class_type=n["type"],
                inputs={k: v for k, v in inputs.items() if v is not None},
                _meta=dict(title=n["title"]),
            )
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("workflow")
    ap.add_argument("--comfy", required=True)
    ap.add_argument("--ltx", required=True)
    ap.add_argument("--set", action="append", default=[], metavar="NODE.INPUT=VALUE")
    ap.add_argument("--text", action="append", default=[], metavar="PLACEHOLDER=TEXT")
    ap.add_argument("--out")
    a = ap.parse_args()
    w = json.load(open(a.workflow))
    classes = load_classes(a.comfy, a.ltx)
    c = Converter(w, classes)
    c.run()
    api = c.api()

    def typed(v):
        for cast in (int, float):
            try:
                return cast(v)
            except ValueError:
                pass
        return v

    def parse_set(one):
        """'NODE.INPUT=VALUE': node ids can hold dots (namespaced inner ids) and so can dynamic-combo sub-inputs,
        so split at the last dot that leaves a node the prompt actually has."""
        left, _, val = one.partition("=")
        parts = left.split(".")
        for cut in range(len(parts) - 1, 0, -1):
            node, inp = ".".join(parts[:cut]), ".".join(parts[cut:])
            if node in api:
                return node, inp, val
        raise SystemExit(f"--set {one!r}: no node matches {left!r}")

    for one in a.set:
        node, inp, val = parse_set(one)
        api[node]["inputs"][inp] = typed(val)
    for one in a.text:
        ph, text = one.split("=", 1)
        hit = 0
        for nid, n in c.nodes.items():
            if n["type"] != "PrimitiveStringMultiline":
                continue
            slots = n["slots"]
            if any(v == ph for v in slots.values()):
                for k in slots:
                    api[nid]["inputs"][k] = text
                hit += 1
        if not hit:
            print(f"  note: no PrimitiveStringMultiline holds the placeholder {ph!r}", file=sys.stderr)
    if a.out:
        json.dump(api, open(a.out, "w"), indent=1)
        print(f"{len(api)} nodes -> {a.out}", file=sys.stderr)
    else:
        print(json.dumps(api, indent=1))


if __name__ == "__main__":
    main()
