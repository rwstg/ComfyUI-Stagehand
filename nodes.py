import logging

import torch

import comfy.model_base
import comfy.model_management
import node_helpers

from . import bodies
from . import families
from . import layout as L
from . import lora_store
from .regions import KEY, Regions, Source, patch


def _added_tokens(inner):
    """The text of every token that was added to the vocabulary, such as <|im_start|>.

    Older ComfyUI versions use the tokenizer of transformers, newer ones their own; they offer this in different ways.
    """
    added = set(getattr(inner, "all_special_tokens", None) or ())
    if hasattr(inner, "get_added_vocab"):
        added |= set(inner.get_added_vocab())
    try:
        table = inner.added_tokens_decoder
    except Exception:
        table = None
    entries = table.values() if isinstance(table, dict) else (table or ())
    added |= {getattr(e, "content", e) for e in entries if isinstance(getattr(e, "content", e), str)}
    return added


_BYTE_ALPHABET = None


def _byte_alphabet():
    """The 256 characters a byte-level vocabulary writes the bytes of normal text with."""
    global _BYTE_ALPHABET
    if _BYTE_ALPHABET is None:
        bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
        _BYTE_ALPHABET = {chr(b) for b in bs} | {chr(256 + n) for n in range(256 - len(bs))}
    return _BYTE_ALPHABET


def _byte_lengths(clip, tokens):
    """How many bytes of text every token stands for."""
    wrapper = clip.tokenizer
    outer = getattr(wrapper, getattr(wrapper, "clip", ""), None)
    inner = getattr(outer, "tokenizer", None)
    pieces = getattr(outer, "inv_vocab", None)  # id -> token, in every ComfyUI version
    first = next(iter(tokens.values()))[0][0][0]
    if inner is None or pieces is None or pieces.get(first) != "<|im_start|>":
        raise ValueError("This text encoder does not fit the model. Moss Canvas needs Qwen3.5 9B, loaded as type moss_image; "
                         "Krea 2 Canvas needs Qwen3-VL 4B, loaded as type krea2.")
    added = _added_tokens(inner)
    alphabet = _byte_alphabet()
    lengths = []
    for entry in next(iter(tokens.values()))[0]:
        if not isinstance(entry[0], int):
            lengths.append(0)  # an embedding, not text
            continue
        piece = pieces.get(entry[0], "")
        # byte-level vocabulary: each character of a normal token is one byte; added tokens are plain text
        written = piece not in added and all(c in alphabet for c in piece)
        lengths.append(len(piece) if written else len(piece.encode("utf-8")))
    return lengths


def _encode(clip, prompt, spans=None, scene=None):
    tokens = clip.tokenize(prompt)
    cond = clip.encode_from_tokens_scheduled(tokens)
    if spans is None:
        return cond
    lengths = _byte_lengths(clip, tokens)
    head = len(_before_prompt(clip).encode("utf-8"))
    ranges = L.token_ranges(lengths, head, list(spans) + [scene])
    cut = len(lengths) - cond[0][0].shape[1]  # some encoders drop the tokens of their fixed opening
    ranges = tuple((max(a - cut, 0), max(b - cut, 0)) for a, b in ranges)
    return node_helpers.conditioning_set_values(cond, {KEY: (ranges[:-1], ranges[-1])})


def _before_prompt(clip):
    """The fixed text the encoder puts in front of the prompt."""
    # OpenMOSS's own MOSS-Image nodes, and loaders built on them, have the same opening but do not tell
    template = getattr(clip.tokenizer, "llama_template", "<|im_start|>user\n{}")
    return template.split("{}")[0]


CAPTIONS = 3


def _show_outlines(node):
    """Sends the outlines that were found to the canvas."""
    from . import results
    results.remember(node, {})  # nothing found yet in this render
    return lambda outlines: results.send(node, outlines)


class MossCanvas:
    """Draw boxes; each box is part of the prompt and the area of its own LoRAs."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL", {"tooltip": "A MOSS-Image model. LoRAs for the whole image can also go on it before this node."}),
                "clip": ("CLIP", {"tooltip": "The Qwen3.5 9B text encoder, loaded as type moss_image."}),
                "width": ("INT", {"default": 1024, "min": 256, "max": 4096, "step": 16}),
                "height": ("INT", {"default": 1024, "min": 256, "max": 4096, "step": 16}),
                "scene": ("STRING", {"multiline": True, "default": "", "placeholder": "Scene: the whole picture, setting, light, style",
                                     "tooltip": "Describes the whole image. What each box holds is written in the box."}),
                "negative": ("STRING", {"multiline": True, "default": "worst quality, bad anatomy, watermark, jpeg artifact",
                                        "placeholder": "Negative prompt"}),
                "separation": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05,
                                         "tooltip": "How strictly boxes ignore each other's captions. 1 keeps characters apart, lower it if they should look alike or interact more."}),
                "softness": ("INT", {"default": 0, "min": 0, "max": 256, "step": 16,
                                     "tooltip": "Blends LoRAs over this many pixels at the box edges. 0 follows the boxes exactly."}),
                "batch_size": ("INT", {"default": 1, "min": 1, "max": 64}),
                "follow_bodies": ("BOOLEAN", {"default": True, "label_on": "bodies", "label_off": "boxes",
                                              "tooltip": "Start with the boxes, then segment the people in the unfinished image and create a mask in the shape of each body. From then on every LoRA works inside its person's mask instead of the box."}),
                "scan_step": ("INT", {"default": 2, "min": 1, "max": 50,
                                      "tooltip": "Segment the people and create the body masks after this many steps, and again at two and four times as many. Meant for up to 12 steps: longer renders wait in proportion, so 2 becomes 7 at 40 steps. Higher gives more exact masks but leaves fewer steps to use them."}),
                "draft": ("BOOLEAN", {"default": False, "label_on": "draft first", "label_off": "off",
                                      "tooltip": "Run up to the first scan as a quick draft, then start the picture over with the body masks from step 1. Keeps details off the wrong person when bodies touch. Takes as many extra steps as the first scan waits for."}),
                "segmenter": ([bodies.YOLO, bodies.SAM], {"tooltip": "The model that segments the people. YOLO is fast and uses no video memory. SAM 3.1 makes better masks when people touch, but needs a 1.75 GB checkpoint in models/checkpoints and some video memory."}),
                "canvas": ("MOSS_CANVAS", {}),
            },
            "optional": {
                "caption_{}".format(n): ("STRING", {"forceInput": True, "tooltip": "Replaces the caption of box {}. Empty text keeps the one typed on the canvas.".format(n)})
                for n in range(1, CAPTIONS + 1)
            },
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    RETURN_TYPES = ("MODEL", "CONDITIONING", "CONDITIONING", "LATENT", "MASK", "STRING")
    RETURN_NAMES = ("model", "positive", "negative", "latent", "masks", "prompt")
    OUTPUT_TOOLTIPS = (
        "The model with every LoRA limited to its box.",
        "The scene and boxes, encoded.",
        "The negative prompt, encoded.",
        "An empty latent of the canvas size.",
        "One rectangular mask per box, back to front, at the same pixels as the boxes in the prompt. Not the body masks.",
        "The layout prompt the model reads.",
    )
    FUNCTION = "run"
    CATEGORY = "Stagehand"
    DESCRIPTION = "Draw boxes on a canvas. Each box tells MOSS-Image what goes there and masks its own LoRAs. People are segmented during the render, so the masks follow their bodies."

    @classmethod
    def VALIDATE_INPUTS(cls, canvas):
        try:
            L.parse(canvas)
        except (ValueError, KeyError, TypeError, AttributeError) as e:
            return "The canvas data is damaged: {}".format(e)
        return True

    def run(self, model, clip, width, height, scene, negative, separation, softness, batch_size, follow_bodies, scan_step, draft, segmenter, canvas, unique_id=None, **captions):
        layout, width, height, patched, masks = _prepare(
            families.Moss, "Moss Canvas", model, width, height, canvas, captions, separation, softness, follow_bodies, scan_step, draft, segmenter, unique_id)
        prompt, spans, scene_span = L.build_prompt(layout, scene, width, height)
        positive = _encode(clip, prompt, spans, scene_span)
        latent = torch.zeros([batch_size, 128, height // 16, width // 16], device=comfy.model_management.intermediate_device())
        return {"ui": {"moss_canvas_size": [width, height]},
                "result": (patched, positive, _encode(clip, negative), {"samples": latent}, masks, prompt)}


def _prepare(family, title, model, width, height, canvas, captions, separation, softness, follow_bodies, scan_step, draft, segmenter, unique_id, placement=0.0, plan_steps=0):
    """Reads the canvas and puts its LoRAs on a copy of the model."""
    if not isinstance(model.model, getattr(comfy.model_base, family.model_class)):
        raise ValueError("{} needs a {} model, but got {}.".format(title, family.title, type(model.model).__name__))
    width, height = width // L.TOKEN * L.TOKEN, height // L.TOKEN * L.TOKEN
    layout = L.parse(canvas)
    for box in layout.boxes:
        box.caption = (captions.get("caption_{}".format(box.number)) or "").strip() or box.caption

    # without LoRAs or several people there is nothing an outline could change
    people = [box for box in layout.boxes if box.kind == "character"]
    follow = follow_bodies and len(people) > 0 and (len(people) > 1 or any(box.loras for box in layout.boxes) or layout.scene_scope == "outside")
    detect = bodies.yolo
    if follow and segmenter == bodies.SAM:
        path = bodies.find_sam()
        if path is None:
            raise ValueError("{}: no SAM 3.1 checkpoint was found. Put a file such as sam3.1_multiplex_fp16.safetensors in models/checkpoints, or set segmenter to YOLO.".format(title))
        detect = bodies.Sam(path)
    elif follow and bodies.find_detector() is None:
        logging.warning("[%s] follow_bodies needs a person model such as person_yolov8m-seg.pt in models/ultralytics/segm. Using the boxes.", title)
        follow = False

    wanted = [(None, lora) for lora in layout.scene_loras]
    wanted += [(i, lora) for i, box in enumerate(layout.boxes) for lora in box.loras]
    patchers = lora_store.load(list(dict.fromkeys(lora.name for _, lora in wanted)), model, family)
    sources = [Source(box, patchers[lora.name], lora.strength) for box, lora in wanted]
    model = patch(model, Regions(layout, width, height, sources, separation, softness,
                                 scan_step if follow else 0, _show_outlines(unique_id), family, placement, plan_steps, detect, draft))
    masks = [L.box_coverage(box, width, height, height, width) for box in layout.boxes]
    return layout, width, height, model, torch.stack(masks) if masks else torch.zeros(1, height, width)


class KreaCanvas:
    """The same canvas for Krea 2, which cannot read boxes: the node keeps every caption inside its box instead."""

    @classmethod
    def INPUT_TYPES(cls):
        types = MossCanvas.INPUT_TYPES()
        inputs = {}
        for name, value in types["required"].items():
            inputs[name] = value
            if name == "separation":
                inputs["plan_steps"] = ("INT", {"default": 2, "min": 0, "max": 20,
                                                "tooltip": "For this many steps at the start, the whole picture reads every caption, so Krea 2 knows how many people there are and what they do together. Separation and placement start after that. LoRAs stay in their boxes all the time. 0 turns it off."})
                inputs["placement"] = ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05,
                                                 "tooltip": "For this share of the steps, what a box describes can only appear inside that box. Higher follows the boxes more strictly, lower gives the model more freedom, 0 only tells it in words where things are."})
            if name == "segmenter":
                inputs["prompt_style"] = (["words", "bbox tags"], {"tooltip": "words: the prompt says in plain language where each box is. bbox tags: coordinates, only for the community model Krea 2 BBOX or its LoRA."})
        inputs["model"] = ("MODEL", {"tooltip": "A Krea 2 model, Turbo or Raw. LoRAs for the whole image can also go on it before this node."})
        inputs["clip"] = ("CLIP", {"tooltip": "The Qwen3-VL 4B text encoder, loaded as type krea2."})
        inputs["negative"] = ("STRING", {"multiline": True, "default": "", "placeholder": "Negative prompt (does nothing at cfg 1)"})
        return {**types, "required": inputs}

    RETURN_TYPES = MossCanvas.RETURN_TYPES
    RETURN_NAMES = MossCanvas.RETURN_NAMES
    OUTPUT_TOOLTIPS = ("The model with every LoRA and caption limited to its box.", *MossCanvas.OUTPUT_TOOLTIPS[1:4],
                       "One rectangular mask per box, back to front, at the same pixels as the boxes. Not the body masks.", "The prompt the model reads.")
    FUNCTION = "run"
    CATEGORY = MossCanvas.CATEGORY
    DESCRIPTION = "Draw boxes on a canvas. Each box puts its description in that place of the picture and masks its own LoRAs. People are segmented during the render, so the masks follow their bodies."
    VALIDATE_INPUTS = MossCanvas.VALIDATE_INPUTS

    def run(self, model, clip, width, height, scene, negative, separation, plan_steps, placement, softness, batch_size, follow_bodies, scan_step, draft, segmenter, prompt_style, canvas, unique_id=None, **captions):
        layout, width, height, patched, masks = _prepare(
            families.Krea2, "Krea 2 Canvas", model, width, height, canvas, captions, separation, softness, follow_bodies, scan_step, draft, segmenter, unique_id, placement, plan_steps)
        if prompt_style == "bbox tags":
            prompt, spans, scene_span = L.build_tags(layout, scene, width, height)
        else:
            prompt, spans, scene_span = L.build_prose(layout, scene)
        positive = _encode(clip, prompt, spans, scene_span)
        latent = torch.zeros([batch_size, 16, height // 8, width // 8], device=comfy.model_management.intermediate_device())
        return {"ui": {"moss_canvas_size": [width, height]},
                "result": (patched, positive, _encode(clip, negative), {"samples": latent}, masks, prompt)}


NODE_CLASS_MAPPINGS = {"MossCanvas": MossCanvas, "KreaCanvas": KreaCanvas}
NODE_DISPLAY_NAME_MAPPINGS = {"MossCanvas": "Moss Canvas", "KreaCanvas": "Krea 2 Canvas"}
