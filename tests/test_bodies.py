"""Run from the ComfyUI folder: python custom_nodes/ComfyUI-Stagehand/tests/test_bodies.py"""
import importlib
import os
import sys
import types

sys.argv = [sys.argv[0], "--cpu"]
sys.path.insert(0, os.getcwd())

import torch

import comfy.options
comfy.options.enable_args_parsing()

package = types.ModuleType("moss_canvas_pkg")
package.__path__ = [os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
sys.modules["moss_canvas_pkg"] = package
B = importlib.import_module("moss_canvas_pkg.bodies")
R = importlib.import_module("moss_canvas_pkg.regions")


def test_balance():
    inside = torch.rand(2, 3, 32, 32)
    assert torch.equal(B.balance(inside), inside), "a normal picture stays as it is"
    out = B.balance(inside * 3 - 1)
    assert out[:, :, :8].clamp(0, 1).unique().numel() > 100 and (out < 0).float().mean() < 0.02
    print("ok, balance")


def test_clean():
    mask = torch.zeros(100, 100)
    mask[10:90, 20:60] = 1
    mask[40:43, 30:33] = 0  # pinhole
    mask[50:70, 35:50] = 0  # the gap between an arm and the body
    mask[5:7, 90:92] = 1  # speck
    mask[70:80, 70:85] = 1  # a hand behind someone
    out = B.clean(mask)
    assert out[41, 31] == 1 and out[60, 40] == 0 and out[6, 91] == 0 and out[75, 75] == 1
    assert B.clean(torch.zeros(8, 8)).sum() == 0
    print("ok, clean")


def test_trace():
    mask = torch.zeros(64, 64)
    mask[16:48, 8:24] = 1
    points = torch.tensor(B.trace(mask))
    assert points.amin(0).tolist() == [0.125, 0.25] and points.amax(0).tolist() == [0.375, 0.75]
    assert B.trace(torch.zeros(8, 8)) == []
    print("ok, trace")


def test_scan_steps():
    steps = lambda scan_step, total: R.Regions(types.SimpleNamespace(boxes=[]), 64, 64, [], 1.0, 0, scan_step).scan_steps(total)
    assert steps(2, 8) == [2, 4] and steps(2, 12) == [2, 4] and steps(1, 4) == [1, 2]
    assert steps(2, 20) == [3, 6, 12] and steps(2, 40) == [7, 14], "longer renders wait in proportion"
    assert steps(10, 40) == [10, 20] and steps(15, 40) == [15], "a late scan_step is kept"
    assert steps(8, 8) == []
    print("ok, scan steps")


def test_unsure_people_only_fill_empty_boxes():
    person = lambda x0, x1, sure: B.Person((x0, 0, x1, 1), None, sure)
    boxes = [(0, 0, .3, 1), (.35, 0, .65, 1)]
    assert sorted(B.pair([person(0, .3, False), person(.02, .25, True), person(.35, .6, False)], boxes)) == [(1, 0), (2, 1)]
    assert B.pair([], boxes) == []
    print("ok, unsure people")


def test_looks_again_until_everyone_is_found():
    from moss_canvas_pkg import layout as L
    lay = L.parse({"boxes": [{"x": x, "y": 0, "w": .4, "h": 1, "kind": "character", "id": str(x)} for x in (0, .5)]})
    fmt = types.SimpleNamespace(process_out=lambda x: x, latent_rgb_factors_reshape=None, latent_rgb_factors=[[.1] * 3] * 4, latent_rgb_factors_bias=[0, 0, 0])
    schedule = torch.linspace(1, 0, 41)

    def render(right_at, slow=False):
        looks, shown, used = [], [], []

        def detect(image):
            looks.append(step)
            h, w = image.shape[:2]
            out = []
            # the left one is always seen, the right one only at some steps
            for x0, x1, there in ((.1, .3, True), (.6, .8, step in right_at)):
                if there:
                    mask = torch.zeros(h, w)
                    mask[:, int(x0 * w):int(x1 * w)] = 1
                    out.append(B.Person((x0, 0, x1, 1), mask))
            return out
        detect.slow = slow
        regions = R.Regions(lay, 320, 320, [], 1.0, 0, 2, shown.append, detect=detect)
        for step in range(1, 41):
            regions.after_step({"model_options": {"transformer_options": {"sample_sigmas": schedule}}, "sigma": schedule[step - 1:step],
                                "denoised": torch.randn(1, 4, 20, 20), "model": types.SimpleNamespace(latent_format=fmt)})
            if looks and looks[-1] == step:
                used.append(torch.equal(regions._maps(20, 20, 1)[0], boxes))
        return looks, [len(s) for s in shown], used
    boxes = R.Regions(lay, 320, 320, [], 1.0, 0)._maps(20, 20, 1)[0]
    assert render({7, 14}) == ([7, 14], [2, 2], [False, False])
    late = render({13, 14})
    assert late == ([7, 10, 13, 14], [0, 0, 2, 2], [True, True, False, False]), "with someone missing it is the same as box mode"
    assert render({7}) == ([7, 14, 16, 19, 22], [2, 0, 0, 0, 0], [False] + [True] * 4), "early outlines do not outlive a look that misses someone"
    assert render({}, slow=True)[0] == [7, 14, 21]
    print("ok, looks again")


def test_second_preview():
    """MOSS-Image: the decoded picture comes first, the rough one only when someone is missing in it."""
    from comfy.latent_formats import Flux2
    from moss_canvas_pkg import layout as L
    lay = L.parse({"boxes": [{"x": 0, "y": 0, "w": 1, "h": 1, "kind": "character", "id": "a"}]})
    latent = torch.randn(2, 128, 12, 8)

    def sizes(found_in):
        seen = []

        def detect(image):
            seen.append(tuple(image.shape))
            assert image.dtype == torch.uint8
            return [B.Person((0, 0, 1, 1), torch.ones(image.shape[:2]))] if len(seen) in found_in else []
        return seen, [len(covers) for covers, _ in B.scan(latent, Flux2(), lay, (12, 8), detect)]
    seen, found = sizes({1, 3})
    assert seen[0] == (96, 64, 3) == seen[1] != seen[2] and len(seen) == 3 and found == [1, 1]
    seen, found = sizes({})
    assert len(seen) == 4 and found == [0, 0]
    keep, B._decoder = B._decoder, False
    assert B.decode(latent[:1], Flux2()) is None and len(sizes({1, 2})[0]) == 2
    B._decoder = keep
    print("ok, second preview")


def test_draft():
    guider = types.SimpleNamespace(inner_model=types.SimpleNamespace(model_sampling=types.SimpleNamespace(sigma_max=1.0)))
    layout = types.SimpleNamespace(boxes=[])
    seen = []

    def run(draft, sigmas, scan_step=2):
        regions = R.Regions(layout, 64, 64, [], 1.0, 0, scan_step, draft=draft)
        regions.outlines = ["last image"]
        seen.clear()

        def executor(g, s, *args):
            seen.append((len(s) - 1, regions.outlines))
            regions.outlines, regions.scanned = ["found"], {2}
            return len(s)
        return regions.sample(executor, guider, sigmas, "x")

    full = torch.linspace(1, 0, 9)
    assert run(True, full) == 9 and seen == [(2, None), (8, ["found"])]
    assert run(False, full) == 9 and seen == [(8, None)]
    assert run(True, full[4:]) == 5 and seen == [(4, None)], "no draft for the second half of a split render"
    assert run(True, full, 8) == 9 and seen == [(8, None)]
    print("ok, draft")


def test_doubtful():
    def area(x0, y0, x1, y1):
        cover = torch.zeros(20, 20)
        cover[round(y0 * 20):round(y1 * 20), round(x0 * 20):round(x1 * 20)] = 1
        return cover
    a, b = (0, 0, .5, 1), (.5, 0, 1, 1)

    def check(found, boxes={0: a, 1: b}):
        return set(B.doubtful({i: area(*r) for i, r in found.items()}, found, boxes))
    assert check({0: (.1, .1, .4, 1), 1: (.6, .1, .9, 1)}) == set(), "two good outlines"
    assert check({0: (.1, .1, .4, 1)}) == set(), "one person was not found, the other outline is fine"
    assert check({0: (.1, .1, .6, 1)}) == set(), "an arm in the other box"
    assert check({0: (.1, .1, .9, 1)}) == {0}, "two people taken for one"
    assert check({0: (.1, .1, .9, 1), 1: (.1, .1, .9, 1)}) == {0, 1}, "both outlines hold both people"
    assert check({0: (.1, .5, .4, 1), 1: (.6, .1, .9, 1)}) == {0}, "no head"
    print("ok, doubtful outlines")


def test_scan_keeps_the_lora_on_both_people():
    """Two people taken for one: neither may lose their area."""
    from moss_canvas_pkg import layout as L
    lay = L.parse({"boxes": [{"x": x, "y": 0, "w": .5, "h": 1, "kind": "character", "id": str(x)} for x in (0, .5)]})
    fmt = types.SimpleNamespace(process_out=lambda x: x, latent_rgb_factors_reshape=None, latent_rgb_factors=[[.1] * 3] * 4, latent_rgb_factors_bias=[0, 0, 0])

    def merged(image):
        mask = torch.zeros(image.shape[:2])
        mask[10:, 10:-10] = 1
        h, w = mask.shape
        return [B.Person((10 / w, 10 / h, 1 - 10 / w, 1), mask)]
    (covers, lines), = B.scan(torch.randn(1, 4, 20, 20), fmt, lay, (20, 20), merged)
    weights, _ = L.region_weights(lay, 320, 320, 20, 20, 0, covers)
    assert covers == {} == lines and weights[0, :, :10].min() == 1 and weights[1, :, 10:].min() == 1
    print("ok, two people taken for one")


test_doubtful()
test_scan_keeps_the_lora_on_both_people()
test_balance()
test_clean()
test_trace()
test_scan_steps()
test_unsure_people_only_fill_empty_boxes()
test_looks_again_until_everyone_is_found()
test_second_preview()
test_draft()
