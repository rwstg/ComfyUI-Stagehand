"""Checks, on a small random layer, that a LoRA reaches exactly its own tokens and that layers are put back.

Run from the ComfyUI folder: python custom_nodes/ComfyUI-Stagehand/tests/test_regions.py
"""
import importlib
import os
import sys
import types

sys.argv = [sys.argv[0], "--cpu"]
sys.path.insert(0, os.getcwd())

import torch

import comfy.options
comfy.options.enable_args_parsing()
import comfy.ops
import comfy.weight_adapter

root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
package = types.ModuleType("moss_canvas_pkg")
package.__path__ = [root]
sys.modules["moss_canvas_pkg"] = package
L = importlib.import_module("moss_canvas_pkg.layout")
R = importlib.import_module("moss_canvas_pkg.regions")
S = importlib.import_module("moss_canvas_pkg.lora_store")

ROWS, COLS, TEXT = 8, 10, 20
DIM = 6
ops = comfy.ops.disable_weight_init


class Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.ModuleDict({"qkv": ops.Linear(DIM, 3 * DIM, bias=False), "ffn_down": ops.Linear(DIM, DIM, bias=False)})


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList([Block()])
        for p in self.parameters():
            torch.nn.init.normal_(p)

    def forward(self, x, timestep, context, transformer_options={}):
        tokens = torch.cat([x.flatten(2).transpose(1, 2), context], dim=1)
        proj = self.layers[0].proj
        return proj["qkv"](tokens), comfy.ops.linear_input_act(proj["ffn_down"], torch.cat([tokens, tokens], -1), "situ")


def adapter(i, o):
    up, down = torch.randn(o, 2), torch.randn(2, i)
    return comfy.weight_adapter.LoRAAdapter(set(), (up, down, None, None, None, None)), up @ down


def check(owner):
    torch.manual_seed(0)
    model = Model()
    a_q, d_q = adapter(DIM, DIM)
    a_v, d_v = adapter(DIM, DIM)
    a_f, d_f = adapter(DIM, DIM)
    first = types.SimpleNamespace(model=S.LoraModule({"layers.0.proj.qkv": [S.Part(a_q, 0, DIM), S.Part(a_v, 2 * DIM, DIM)]}, torch.float32))
    second = types.SimpleNamespace(model=S.LoraModule({"layers.0.proj.ffn_down": [S.Part(a_f, None, None)]}, torch.float32))
    lay = L.parse({"boxes": [{"id": "A", "x": 0, "y": 0, "w": .6, "h": 1, "kind": "character"}, {"id": "B", "x": .4, "y": .25, "w": .6, "h": .75, "kind": "character"}],
                   "overlaps": [{"a": "A", "b": "B", "owner": owner}]})
    regions = R.Regions(lay, COLS * 16, ROWS * 16, [R.Source(0, first, .5), R.Source(1, second, 2.0)], 1.0, 0)
    spans = (((2, 7), (9, 15)), (0, 2))
    x, context = torch.randn(2, DIM, ROWS, COLS), torch.randn(2, TEXT, DIM)
    executor = lambda *args, **kwargs: model(*args[:3])
    executor = type("E", (), {"class_obj": model, "__call__": lambda self, *a, **k: model(*a[:3])})()
    before = model(x, None, context)
    layers = list(model.layers[0].proj.values())
    got = regions.run(executor, x, None, context, {}, **{R.KEY: spans})
    assert list(model.layers[0].proj.values()) == layers
    assert all(torch.equal(p, q) for p, q in zip(before, model(x, None, context)))

    in_a, in_b = torch.zeros(ROWS, COLS), torch.zeros(ROWS, COLS)
    in_a[:, :6], in_b[2:, 4:] = 1, 1
    both = in_a * in_b
    in_a, in_b = (in_a, in_b - both) if owner == "A" else (in_a - both, in_b)
    text_a, text_b = torch.zeros(TEXT), torch.zeros(TEXT)
    text_a[2:7], text_b[9:15] = 1, 1
    at_a = torch.cat([in_a.flatten(), text_a])[None, :, None] * .5
    at_b = torch.cat([in_b.flatten(), text_b])[None, :, None] * 2.0
    tokens = torch.cat([x.flatten(2).transpose(1, 2), context], dim=1)
    want = before[0].clone()
    want[..., :DIM] += tokens @ d_q.T * at_a
    want[..., 2 * DIM:] += tokens @ d_v.T * at_a
    assert torch.allclose(got[0], want, atol=1e-5)
    active = comfy.ops._eager_input_act(torch.cat([tokens, tokens], -1), "situ")
    assert torch.allclose(got[1], before[1] + active @ d_f.T * at_b, atol=1e-4)


def check_attention():
    """Leaving tokens out must give what a mask gives, and nobody may read what is hidden."""
    from comfy.ldm.modules.attention import attention_pytorch
    torch.manual_seed(1)
    text = torch.tensor([0, 0, 1, 1, 1, 0, 2, 2, 0])
    for images in (1, 2):
        level = torch.randint(0, 3, (images, 40, 3), dtype=torch.uint8)
        level[..., 0] = 0
        for back in (torch.zeros_like(level), (level == 2).to(torch.uint8) * 2):
            for text_first, closed in ((False, False), (True, False), (True, True)):
                sep = R.Separation(level, back, text, 1.0, "cpu", text_first, closed)
                for extra in (0, 5):
                    q, k, v = torch.randn(2, 49, 16), torch.randn(2, 49 + extra, 16), torch.randn(2, 49 + extra, 16)
                    got = R._attention(sep, None)(attention_pytorch, q, k, v, 4)
                    assert torch.allclose(got, attention_pytorch(q, k, v, 4, mask=sep.bias(49 + extra, q.dtype)), atol=1e-5)
                    assert not torch.allclose(got, attention_pytorch(q, k, v, 4), atol=1e-3)
                    heads = [x.unflatten(-1, (4, 4)).transpose(1, 2) for x in (q, k, v)]  # the way Krea 2 calls it
                    assert torch.allclose(R._attention(sep, None)(attention_pytorch, *heads, 4, skip_reshape=True), got, atol=1e-5)


def check_int8_attention():
    """The attention that a model file asks for stays in use, with one call for everyone who may read the same."""
    from comfy.ldm.modules.attention import attention_pytorch
    from comfy.ldm.moss_image.model import MOSSImage
    torch.manual_seed(3)
    model = MOSSImage(dim=48, ffn_dim=32, num_heads=2, num_layers=2, text_dim=16, latent_channels=4, fused_qkv=True, dtype=torch.float32, device="cpu", operations=ops)
    for p in model.parameters():
        torch.nn.init.normal_(p, std=.1)
    calls = []

    def fast(*args, **kwargs):
        calls.append(args[0].shape[1])
        return attention_pytorch(*args, **kwargs)
    lay = L.parse({"boxes": [{"x": 0, "y": 0, "w": .4, "h": 1, "kind": "character"}, {"x": .5, "y": 0, "w": .5, "h": 1, "kind": "character"}]})
    x, context, spans = torch.randn(1, 4, ROWS, COLS), torch.randn(1, TEXT, 16), (((2, 7), (9, 15)), (0, 2))
    ex = type("E", (), {"class_obj": model, "__call__": lambda self, *a, **k: model._forward(*a, **k)})()

    def run():
        return R.Regions(lay, COLS * 16, ROWS * 16, [], 1.0, 0).run(ex, x, torch.tensor([.5]), context, {}, **{R.KEY: spans})
    before = run()
    assert not calls
    for block in model.layers:
        block.comfy_attention.function, block.comfy_attention.method = fast, "comfy_kitchen_int8"
    assert torch.allclose(run(), before, atol=1e-5)
    assert len(calls) == 2 * 3 and sum(calls) == 2 * (ROWS * COLS + TEXT), calls  # box 1, box 2, the rest


def check_krea():
    """A LoRA on every kind of Krea 2 layer reaches its own tokens only; placement hides captions outside their box."""
    from comfy.ldm.krea2.model import SingleStreamDiT
    from moss_canvas_pkg.families import Krea2
    torch.manual_seed(2)
    model = SingleStreamDiT(features=64, tdim=16, txtdim=32, heads=2, kvheads=1, multiplier=1, layers=2, txtlayers=3, txtheads=2, txtkvheads=2,
                            device="cpu", dtype=torch.float32, operations=ops)
    for p in model.parameters():
        torch.nn.init.normal_(p, std=.1)
    layers = dict(model.named_modules())
    names = [n for n, m in layers.items() if isinstance(m, torch.nn.Linear) and Krea2.token_scope(n)]
    assert {Krea2.token_scope(n) for n in names} == {"all", "text", "stack", "image"}
    lay = L.parse({"boxes": [{"x": 0, "y": 0, "w": .5, "h": 1, "kind": "character"}, {"x": .5, "y": 0, "w": .5, "h": 1, "kind": "character"}]})
    x, context = torch.randn(2, 16, 1, ROWS * 2, COLS * 2), torch.randn(2, TEXT, 3 * 32)
    spans = (((2, 7), (9, 15)), (0, 2))
    grid = {}

    def hook(name):
        return lambda module, args, out: grid.__setitem__(name, out.detach().clone())

    def forward(regions=None):
        hooks = [layers[n].register_forward_hook(hook(n)) for n in names]
        ex = type("E", (), {"class_obj": model, "__call__": lambda self, *a, **k: model._forward(*a, **k)})()
        args = (x, torch.tensor([.5, .5]), context, None, None, {})
        out = ex(*args) if regions is None else regions.run(ex, *args, **{R.KEY: spans})
        for h in hooks:
            h.remove()
        return out

    plain = forward()
    for name in names:  # one layer at a time, so its input is the same as without the LoRA
        a, delta = adapter(layers[name].in_features, layers[name].out_features)
        patcher = types.SimpleNamespace(model=S.LoraModule({name: [S.Part(a, None, None)]}, torch.float32))
        seen = {}
        normal = layers[name].register_forward_hook(lambda m, args, out: seen.__setitem__("x", args[0].clone()) or seen.__setitem__("base", out.clone()))
        original = R.RegionalLinear.forward
        R.RegionalLinear.forward = lambda self, *a, **k: seen.__setitem__("out", original(self, *a, **k)) or seen["out"]
        out = forward(R.Regions(lay, COLS * 16, ROWS * 16, [R.Source(1, patcher, 2.0)], 0.0, 0, family=Krea2))
        R.RegionalLinear.forward = original
        normal.remove()
        assert not torch.allclose(out, plain)
        assert model.get_submodule(name) is layers[name]
        scope = Krea2.token_scope(name)
        text, image = torch.zeros(TEXT), torch.zeros(ROWS, COLS)
        text[9:15], image[:, 5:] = 2, 2
        at = {"all": torch.cat([text, image.flatten()]), "text": text, "image": image.flatten(), "stack": text.repeat(2)}[scope]
        at = at.reshape(((-1,) if scope == "stack" else (1, -1)) + (1,) * (seen["x"].ndim - (1 if scope == "stack" else 2)))
        assert torch.allclose(seen["out"], seen["base"] + seen["x"] @ delta.T * at, atol=1e-4), name

    # with everything separated, changing the second caption leaves the first person's first-layer view untouched
    regions = R.Regions(lay, COLS * 16, ROWS * 16, [], 1.0, 0, family=Krea2, placement=1.0)
    forward(regions)
    before = grid["blocks.0.attn.wo"]
    context[:, 9:15] = torch.randn(2, 6, 3 * 32)
    forward(regions)
    moved = (grid["blocks.0.attn.wo"] - before).abs().amax((0, 2)) > 1e-6
    image = moved[TEXT:].view(ROWS, COLS)
    assert not image[:, :5].any() and image[:, 5:].all() and not moved[2:7].any() and moved[9:15].all()


    # the planning steps read everything, the steps after it are separated again
    regions = R.Regions(lay, COLS * 16, ROWS * 16, [], 1.0, 0, family=Krea2, placement=0.5, plan_steps=2)
    schedule = torch.tensor([1.0, .9, .7, .4, 0])
    ex = type("E", (), {"class_obj": model, "__call__": lambda self, *a, **k: model._forward(*a, **k)})()
    for step, together in ((1, True), (2, True), (3, False), (4, False)):
        sigma = schedule[step - 1].repeat(2)
        def run():
            return regions.run(ex, x, sigma, context, None, None, {"sigmas": sigma, "sample_sigmas": schedule}, **{R.KEY: spans})
        hidden = regions._plan(2, ROWS, COLS, TEXT, spans, x.device, x.dtype, regions._placing(sigma, schedule), regions._together(sigma, schedule))[1]
        assert (hidden is None) == together
        assert torch.allclose(run(), model._forward(x, sigma, context, None, None, {}), atol=1e-5) == together


with torch.inference_mode():
    check_attention()
    print("ok, separation without a mask")
    for owner in ("A", "B"):
        check(owner)
        print("ok, overlap owned by", owner)
    check_int8_attention()
    print("ok, int8 attention stays on")
    check_krea()
    print("ok, Krea 2 layers, placement and planning steps")
