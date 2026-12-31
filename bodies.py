"""Finds the people in a half-finished image, so LoRAs can follow bodies instead of boxes.

The model's own guess of the finished image is turned into a preview. For MOSS-Image a tiny decoder draws it (TAEF2,
see the taef2 folder). Where that finds too few people, and for Krea 2, the colors are read straight from the latent
the way ComfyUI draws its quick live previews. That is blurry, and grain in the latent hides people in it.

Two models can do the segmenting. YOLO is small and runs on the CPU, so it takes no video memory from the model.
SAM 3.1 keeps people who touch apart better, and runs on the graphics card through ComfyUI's own support for it.
"""
import logging
import os

import numpy as np
import torch
import torch.nn.functional as F

import comfy.model_management
import comfy.sd
import comfy.utils
import folder_paths

YOLO, SAM = "YOLO", "SAM 3.1"
DECODER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "taef2", "taef2_decoder.safetensors")

_detector = None
_decoder = None  # False when it cannot be used


class Person:
    """Someone in the preview: rect (x0, y0, x1, y1) as fractions, mask [height, width] of 0 and 1."""

    def __init__(self, rect, mask, sure=True):
        self.rect, self.mask, self.sure = rect, mask, sure


def find_detector():
    """A YOLO model that outlines people, from models/ultralytics; None when there is none."""
    for kind in ("segm", "bbox"):
        folder = os.path.join(folder_paths.models_dir, "ultralytics", kind)
        if os.path.isdir(folder):
            names = [n for n in sorted(os.listdir(folder)) if n.lower().startswith("person") and "seg" in n.lower() and n.lower().endswith(".pt")]
            if names:
                # x, l, m, s, n: the bigger the better
                return os.path.join(folder, min(names, key=lambda n: next((i for i, size in enumerate("xlmsn") if size + "-seg" in n.lower()), 9)))
    return None


def yolo(image):
    """The people in an image [height, width, rgb] of bytes."""
    global _detector
    # ComfyUI samples in inference mode. Weights loaded there cannot be used outside of it, and ultralytics switches
    # modes depending on where it was first imported, so loading and running both happen in normal mode.
    with torch.inference_mode(False), torch.no_grad():
        if _detector is None:
            from ultralytics import YOLO as Detector
            _detector = Detector(find_detector())
        found = _detector.predict(image.numpy()[:, :, ::-1].copy(), conf=0.1, classes=[0], retina_masks=True, verbose=False, device="cpu")[0]
    if found.masks is None:
        return []
    # rough previews are grainy, which makes YOLO unsure about people who are plain to see
    return [Person(tuple(float(v) for v in rect), mask.float().cpu(), float(conf) >= 0.25)
            for rect, mask, conf in zip(found.boxes.xyxyn, found.masks.data, found.boxes.conf)]


def find_sam():
    """A SAM 3 checkpoint from models/checkpoints, 3.1 before 3; None when there is none."""
    names = [n for n in folder_paths.get_filename_list("checkpoints") if os.path.basename(n.replace("\\", "/")).lower().startswith("sam3")]
    return folder_paths.get_full_path("checkpoints", min(names, key=lambda n: ("3.1" not in n, n))) if names else None


class Sam:
    """SAM 3.1, asked for every person. Load it before the render: reading the file takes a while."""

    slow = True
    _loaded = None  # (path, model, the encoded word "person")

    def __init__(self, path):
        if Sam._loaded is None or Sam._loaded[0] != path:
            model, clip, *_ = comfy.sd.load_checkpoint_guess_config(path, output_vae=False, output_clip=True)
            if model is None or clip is None:
                raise ValueError("{} is not a complete SAM 3.1 checkpoint. It needs the text encoder inside.".format(os.path.basename(path)))
            Sam._loaded = path, model, clip.encode_from_tokens_scheduled(clip.tokenize("person:16"))  # at most 16 people
        _, self.model, self.words = Sam._loaded

    def __call__(self, image):
        from comfy_extras.nodes_sam3 import SAM3_Detect
        management = comfy.model_management
        rendering = [m.model for m in management.current_loaded_models if m.currently_used and m.model is not None]
        masks, rects = SAM3_Detect.execute(self.model, image[None].float() / 255, self.words, refine_iterations=1, individual_masks=True).args
        # making room for SAM can push the image model out, and the render goes on with it right after this
        fixed = [m for m in rendering if m is not self.model and not m.is_dynamic()]
        if fixed:
            management.load_models_gpu(fixed)
        height, width = image.shape[:2]
        return [Person((r["x"] / width, r["y"] / height, (r["x"] + r["width"]) / width, (r["y"] + r["height"]) / height), mask.float().cpu())
                for r, mask in zip(rects[0], masks)]


def trace(mask, size=256):
    """The outline of the largest piece of a mask, as points in fractions."""
    from scipy import ndimage
    scale = min(1, size / max(mask.shape))
    rows, cols = (max(1, round(n * scale)) for n in mask.shape)
    pieces, count = ndimage.label(F.adaptive_avg_pool2d(mask[None, None], (rows, cols))[0, 0].numpy() > 0.5)
    if count == 0:
        return []
    inside = {(int(y), int(x)) for y, x in zip(*(pieces == ndimage.sum_labels(pieces > 0, pieces, range(1, count + 1)).argmax() + 1).nonzero())}
    # every side of a cell with nothing beyond it, going clockwise; joined up they make closed loops
    steps = {}
    for y, x in inside:
        for beyond, start, end in (((y - 1, x), (x, y), (x + 1, y)), ((y, x + 1), (x + 1, y), (x + 1, y + 1)),
                                   ((y + 1, x), (x + 1, y + 1), (x, y + 1)), ((y, x - 1), (x, y + 1), (x, y))):
            if beyond not in inside:
                steps.setdefault(start, []).append(end)
    loops = []
    while steps:
        at, loop = next(iter(steps)), []
        while at in steps:
            loop.append(at)
            ends = steps[at]
            following = ends.pop()
            if not ends:
                del steps[at]
            at = following
        loops.append(loop)
    return [[round(x / cols, 4), round(y / rows, 4)] for x, y in max(loops, key=len)]


def preview(latent, latent_format):
    """Latent [batch, channels, rows, cols] to uint8 images [batch, height, width, rgb]."""
    latent = latent_format.process_out(latent).float().cpu()
    if latent.ndim == 5:  # video formats have a time axis, a picture is one frame
        latent = latent[:, :, 0]
    if latent_format.latent_rgb_factors_reshape is not None:
        latent = latent_format.latent_rgb_factors_reshape(latent)
    factors = torch.tensor(latent_format.latent_rgb_factors)
    image = torch.einsum("bchw,cr->brhw", latent, factors) + torch.tensor(latent_format.latent_rgb_factors_bias)[None, :, None, None]
    scale = max(1, round(1024 / max(image.shape[-2:])))
    image = F.interpolate(balance((image + 1) / 2), scale_factor=scale, mode="bicubic").clamp(0, 1)
    return (image * 255).byte().movedim(1, -1)


def decode(latent, latent_format):
    """One MOSS-Image latent to a uint8 image [height, width, rgb] at half size, or None when that is not possible."""
    global _decoder
    latent = latent_format.process_out(latent).float()
    try:
        if _decoder is None:
            from comfy.taesd.taesd import DecoderFlux2
            _decoder = DecoderFlux2()
            _decoder.load_state_dict(comfy.utils.load_torch_file(DECODER, safe_load=True))
            # without the last enlargement it takes a quarter of the memory, and segmenters shrink the picture anyway
            _decoder[max(i for i, layer in enumerate(_decoder) if isinstance(layer, torch.nn.Upsample))] = torch.nn.Identity()
            _decoder.float().requires_grad_(False)
        if _decoder is False:
            return None
        try:
            image = _decoder.to(latent.device)(latent)
        except comfy.model_management.OOM_EXCEPTION:
            image = _decoder.to("cpu")(latent.cpu())
        _decoder.to("cpu")
    except Exception as error:
        logging.warning("Canvas: the TAEF2 preview does not work, people are searched in a rougher one: %s", error)
        _decoder = False
        return None
    return (image[0].clamp(0, 1) * 255).byte().movedim(0, -1).cpu()


def balance(images):
    """Fit what is darker than black or lighter than white into the picture.

    Early guesses, above all those of Krea 2, go far beyond it. Cut off, dark clothes turn into one black patch
    in which nobody can tell where one person ends and the next begins.
    """
    flat = images.flatten(1)
    low = torch.quantile(flat, 0.01, dim=1).clamp(max=0)[:, None, None, None]
    high = torch.quantile(flat, 0.99, dim=1).clamp(min=1)[:, None, None, None]
    return (images - low) / (high - low)


def clean(mask):
    """Drop specks and fill pinholes. An arm cut off by someone in front is a piece of its own, so bigger ones stay."""
    from scipy import ndimage
    pieces, count = ndimage.label(mask.numpy() > 0.5)
    if count == 0:
        return mask
    sizes = np.bincount(pieces.ravel())
    sizes[0] = 0
    body = (sizes >= sizes.max() * 0.02)[pieces]
    gaps, _ = ndimage.label(~body)
    small = np.bincount(gaps.ravel()) < body.sum() * 0.005
    small[0] = False
    return torch.from_numpy(body | small[gaps]).float()


def match(found, boxes):
    """Pairs of (person, box) with the best total overlap; both are lists of (x0, y0, x1, y1) as fractions."""
    from scipy.optimize import linear_sum_assignment
    if not found or not boxes:
        return []
    a, b = torch.tensor(found)[:, None], torch.tensor(boxes)[None]
    size = (torch.minimum(a[..., 2:], b[..., 2:]) - torch.maximum(a[..., :2], b[..., :2])).clamp(min=0)
    both = size.prod(-1)
    iou = both / ((a[..., 2:] - a[..., :2]).prod(-1) + (b[..., 2:] - b[..., :2]).prod(-1) - both)
    people, places = linear_sum_assignment(-iou.numpy())
    return [(int(p), int(q)) for p, q in zip(people, places) if iou[p, q] > 0.2]


def pair(people, rects):
    """Pairs of (person, box). People the segmenter is sure of come first, the others only get the boxes that are left."""
    out = []
    for sure in (True, False):
        who = [i for i, person in enumerate(people) if person.sure == sure]
        left = [i for i in range(len(rects)) if i not in {place for _, place in out}]
        out += [(who[p], left[q]) for p, q in match([people[i].rect for i in who], [rects[i] for i in left])]
    return out


def grow(covers):
    """Widen outlines by one token for hair and loose cloth, but never onto another person."""
    out = {}
    for i, cover in covers.items():
        others = sum((c for j, c in covers.items() if j != i), torch.zeros_like(cover)).clamp(max=1)
        out[i] = torch.maximum(cover, F.max_pool2d(cover[None, None], 3, 1, 1)[0, 0] * (1 - others))
    return out


def doubtful(outlines, rects, boxes):
    """The boxes whose outline is likely wrong, with the reason. In a rough picture two people can be taken for one, or a
    body be found without its head. Such an outline takes a LoRA off a face, so the box is the safer mask.

    outlines {box: coverage [rows, cols]}, rects {box: rect of that person}, boxes {box: its rect}, all rects as fractions.
    """
    out = {}
    for i, cover in outlines.items():
        rows, cols = cover.shape
        ys, xs = (torch.arange(rows) + 0.5) / rows, (torch.arange(cols) + 0.5) / cols
        inside = {j: ((ys >= y0) & (ys < y1))[:, None] & ((xs >= x0) & (xs < x1)) for j, (x0, y0, x1, y1) in boxes.items()}
        for j in boxes:
            if j == i:
                continue
            if j in outlines:
                both = torch.minimum(cover, outlines[j]).sum()
                if both > 0.6 * min(cover.sum(), outlines[j].sum()):
                    out[i] = "it is mostly the same as another person's"
            else:
                theirs = inside[j] & ~inside[i]
                if theirs.any() and cover[theirs].mean() > 0.35:
                    out[i] = "it covers someone who was not found"
        x0, y0, x1, y1 = rects[i]
        left, top, right, bottom = boxes[i]
        within = max(0, min(x1, right) - max(x0, left)) * max(0, min(y1, bottom) - max(y0, top))
        if y0 - top > 0.25 * (bottom - top) and within > 0.8 * (x1 - x0) * (y1 - y0):
            out.setdefault(i, "the head seems to be missing")
    return out


def previews(latent, latent_format):
    """The same picture drawn in different ways, the best one first. Detection that fails in one may work in the next."""
    if getattr(latent_format, "taesd_decoder_name", None) == "taef2_decoder":
        image = decode(latent, latent_format)
        if image is not None:
            yield image
    yield preview(latent, latent_format)[0]


def scan(latent, latent_format, layout, grid, detect):
    """For every image of the batch: ({box: coverage [rows, cols]}, {box: outline points as fractions}).

    Both are empty unless every Person box got a good outline. With outlines for some and boxes for the others,
    likeness is worse than with boxes for all.
    """
    wanted = [i for i, box in enumerate(layout.boxes) if box.kind == "character"]
    results = []
    for n in range(len(latent)):
        for image in previews(latent[n:n + 1], latent_format):
            covers, lines = _outline(detect(image), layout, wanted, grid)
            if len(covers) == len(wanted):
                break
        else:
            covers, lines = {}, {}
        results.append((grow(covers), lines))
    return results


def _outline(found, layout, wanted, grid):
    """The people found in one picture, matched to the wanted boxes, without the doubtful ones."""
    covers, lines, rects = {}, {}, {}
    pairs = pair(found, [layout.boxes[i].rect for i in wanted])
    if len(pairs) < len(wanted):
        logging.info("Canvas: the segmenter saw %d people, %d of the %d Person boxes got one", len(found), len(pairs), len(wanted))
    for person, place in pairs:
        mask, box = clean(found[person].mask), wanted[place]
        rects[box] = found[person].rect
        covers[box] = F.adaptive_avg_pool2d(mask[None, None], grid)[0, 0]
        points = trace(mask)
        lines[box] = points[::max(1, len(points) // 120)]
    for box, reason in doubtful(covers, rects, {i: layout.boxes[i].rect for i in wanted}).items():
        logging.info("Canvas: the outline found for box %d is not used, %s", layout.boxes[box].number, reason)
        del covers[box], lines[box]
    return covers, lines
