# Stagehand

**Draw a box for each person, give each box its own LoRA, and keep everyone's face on the right body.**

Stagehand is a set of ComfyUI nodes built for **MOSS-Image**, with an adapted version for **Krea 2**. Character LoRAs normally affect the whole picture, so two of them blend into one look. On the Stagehand canvas, a box does two jobs at the same spot:

- it tells the model **what goes there**
- it keeps the box's **LoRAs inside it**

**It also segments the people automatically.** A few steps into the render, Stagehand detects each person in the unfinished picture and creates a mask in the exact shape of their body. From then on, each LoRA works inside its person's mask instead of the box. You don't have to draw or connect any masks yourself.

> Stagehand was built for MOSS-Image, which can read boxes. The Krea 2 version was added later, on request. Krea 2 can't read boxes, so results may be worse, especially with several people who touch each other. See [why Krea 2 may give worse results](#why-krea-2-may-give-worse-results).

## Contents

- [The nodes](#the-nodes)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Two ways to write your prompts](#two-ways-to-write-your-prompts)
- [The multi-prompt nodes](#the-multi-prompt-nodes)
- [Using the canvas](#using-the-canvas)
- [Automatic segmentation and masks](#automatic-segmentation-and-masks)
- [Settings](#settings)
- [MOSS-Image and Krea 2](#moss-image-and-krea-2)
- [How it works](#how-it-works)
- [Troubleshooting](#troubleshooting)
- [Limits](#limits)

## The nodes

All of them are in the node menu under **Stagehand**.

| Node | What it does |
| --- | --- |
| **Moss Canvas** | The canvas for MOSS-Image |
| **Krea 2 Canvas** | The same canvas, adapted to Krea 2 |
| **Canvas Prompt Sets** | Splits one text into a scene and box prompts, for one or many pictures |
| **Canvas Prompt List** | A plain list of prompts, one picture each |
| **Canvas Save Image (own prompt only)** | Saves each picture with only its own prompt inside the file |

## Installation

### 1. Install the nodes

**Without Git:**

1. Click the green **Code** button at the top of this page and choose **Download ZIP**.
2. Unzip it and put the folder in `ComfyUI/custom_nodes`. The files, such as `nodes.py`, must be directly inside that folder, not in a second folder within it.

**With Git:** open a terminal in `ComfyUI/custom_nodes` and run:

```
git clone https://github.com/Asaghon/ComfyUI-Stagehand
```

### 2. Add automatic segmentation (recommended)

This lets Stagehand segment the people and create the body masks. Without it, the nodes still work, but the boxes themselves are the masks.

1. Download [`person_yolov8m-seg.pt`](https://huggingface.co/Bingsu/adetailer/blob/main/person_yolov8m-seg.pt) and put it in `ComfyUI/models/ultralytics/segm`. Create the folders if they don't exist.
2. Install the `ultralytics` package. You may already have it, for example if you use the Impact Subpack.

   For the portable version of ComfyUI on Windows, open a terminal in the folder that contains `python_embeded` and run:

   ```
   python_embeded\python.exe -m pip install ultralytics
   ```

   For other installations, activate ComfyUI's Python environment and run:

   ```
   pip install ultralytics
   ```

**Optional: SAM 3.1, for better masks when people touch or hug.** Download [`sam3.1_multiplex_fp16.safetensors`](https://huggingface.co/Comfy-Org/sam3.1/blob/main/checkpoints/sam3.1_multiplex_fp16.safetensors) (1.75 GB), put it in `ComfyUI/models/checkpoints` and set `segmenter` to `SAM 3.1`. It needs a recent ComfyUI, but not the `ultralytics` package.

### 3. Restart

Restart ComfyUI and refresh the browser page. The nodes are in the node menu under **Stagehand**.

### 4. Get a model

You need one of these models, with its text encoder and VAE:

| | MOSS-Image | Krea 2 |
| --- | --- | --- |
| Model | MOSS-Image | Krea 2 Turbo or Raw |
| Text encoder | Qwen3.5 9B | Qwen3-VL 4B |
| `type` in CLIPLoader | `moss_image` | `krea2` |

### Updating

With Git, open a terminal in the `ComfyUI-Stagehand` folder and run `git pull`. Without Git, download the ZIP again and replace the folder. Then restart ComfyUI.

## Quick start

1. Open one of the workflows below and pick your own model files in the loaders. Or add a canvas node yourself and connect `model` and `clip`.
2. Connect the canvas outputs `model`, `positive`, `negative` and `latent` to a KSampler.
3. Describe the whole picture in **scene**.
4. Drag on the canvas to draw a box, and type who or what is in it.
5. Click **Add LoRA** to give that box a LoRA. Put the LoRA's trigger word in the box's text.
6. Run.

| Workflow in `example_workflows` | What it shows |
| --- | --- |
| `moss_canvas.json` | The simplest start for MOSS-Image: no LoRAs, text typed directly in the canvas |
| `Moss Canvas Example.json` | MOSS-Image with three character LoRAs and Canvas Prompt Sets |
| `Krea2 Canvas Example.json` | Krea 2 with three character LoRAs and Canvas Prompt Sets |

The result appears behind the boxes, so you can line them up with the picture for the next run.

## Two ways to write your prompts

The boxes are always drawn on the canvas, and LoRAs are always added there. The **text** can come from two places.

| | Directly in the canvas | With Canvas Prompt Sets |
| --- | --- | --- |
| Best for | One picture at a time | Many pictures, or pasting one whole text |
| Where you type | The scene field and each box | One text box, split with `---` and `===` |
| Pictures per run | One prompt | One for every set |
| Boxes with text | Any number | The first three. Other boxes use the text on the canvas |

### 1. Directly in the canvas

- **scene** holds the setting, the light and the style.
- Click a box and type its description below the canvas.

Example:

- scene: `Photo of two friends at a cafe table on a sunny terrace.`
- box 1: `A man with short dark hair in a grey linen shirt, holding a coffee cup.`
- box 2: `A woman with long auburn hair in a yellow dress, laughing.`

`---` and `===` do nothing special here. If you type them in the scene field, they simply become part of the scene text.

### 2. With Canvas Prompt Sets

Connect the two nodes like this:

| Canvas Prompt Sets | Canvas |
| --- | --- |
| `prompt_1` | `scene` |
| `prompt_2` | `caption_1` (box 1) |
| `prompt_3` | `caption_2` (box 2) |
| `prompt_4` | `caption_3` (box 3) |

Then write everything in one text:

```
Photo of two friends at a cafe table on a sunny terrace.
---
A man with short dark hair in a grey linen shirt, holding a coffee cup.
---
A woman with long auburn hair in a yellow dress, laughing.
```

### Mixing both

- A connected `caption` replaces the text typed in that box.
- If the connected text is **empty**, the box uses the text typed on the canvas.
- `scene` has no such fallback: once it is connected, the connected text is always used.
- Captions follow the **number shown on the box**. Moving a box back or to the front changes its number.

## The multi-prompt nodes

### Canvas Prompt Sets

Two kinds of lines split the text. Each must stand on a line of its own, with at least three characters:

- `---` goes to the next prompt **in the same picture**: scene, box 1, box 2, box 3
- `===` starts the **next picture**

```
Photo of two friends at a cafe table on a sunny terrace.
---
A man in a grey linen shirt, holding a coffee cup.
---
A woman in a yellow dress, laughing.
===
Photo of two friends walking down a rainy street at night.
---
A man in a long black coat, carrying an umbrella.
---
A woman in a red raincoat, smiling at him.
```

This makes two pictures in one run. Both use the same boxes and LoRAs, so choose scenes that fit the same layout.

Good to know:

- A set can have up to four prompts: the scene and three boxes. More than four gives an error.
- To skip a box, leave its part empty but keep the `---` lines. That box then uses its text on the canvas.
- **file_path** reads the text from a `.txt` file instead of the text box. A relative path starts in ComfyUI's `input` folder.
- ComfyUI finishes each step for all sets before it goes to the next node, so the pictures are saved at the end of the run.

| Output | What it holds |
| --- | --- |
| `prompt_1` to `prompt_4` | The scene and the three box prompts |
| `index` | The number of the set, starting at 0. Connect it to Canvas Save Image |
| `total` | How many sets there are |

### Canvas Prompt List

For prompts without boxes: every prompt makes one picture. Choose whether prompts are separated by a `---` line, by each line, or by a blank line.

### Canvas Save Image (own prompt only)

ComfyUI stores the workflow in every PNG. With a normal save node, each picture would carry the whole list of prompts. This one keeps only the picture's own set, so dragging the PNG into ComfyUI brings back just the prompt that made it.

Connect the decoded picture to `images`, and `index` from the prompt node to `index`. The file name can contain dates, such as `%date:yyyy-MM-dd%`.

## Using the canvas

| Do this | To |
| --- | --- |
| Drag on an empty spot | Draw a box |
| Shift + drag | Draw a box on top of another one |
| Drag a box or its handles | Move or resize it |
| Hold Alt | Ignore the 16-pixel grid |
| Arrow keys | Nudge the box |
| Del, Ctrl+D | Delete, duplicate |
| `[` and `]` | Move one step back or to the front |
| Ctrl+Z, Ctrl+Y | Undo, redo |
| Ctrl+Enter | Run |

The menus above the canvas set the picture's shape and size. **Last image** shows or hides the latest result behind the boxes.

**Load image** puts a picture of your own behind the boxes, so you can draw them right on top of it. You can also drop a picture on the canvas. **Your image** shows or hides it. It's only there to draw on: the render doesn't use it, and the finished picture takes its place. The canvas takes over the shape of the picture and keeps its size in MP, unless the width or height is connected to another node.

### Saved layouts

The row at the bottom of the canvas keeps layouts for later. Type a name and click **Save layout**. To use one again, pick it in the list and click **Load layout**.

- A layout holds the boxes with their texts and LoRAs, who owns each overlap, the Scene LoRAs and the picture size. The scene and negative prompt are not part of it.
- Layouts are stored in the workflow. Save or export the workflow to take them to another computer.
- Saving under a name that exists replaces that layout.
- Loading replaces the boxes on the canvas. Ctrl+Z brings them back, but not the picture size.

### Kinds of boxes

- **Person**: someone in the picture. Only Person boxes get a body mask.
- **Object**: a thing, an animal or an area.
- **Text**: lettering. Type the exact words in the extra field, and describe the font and surface in the caption.

### LoRAs

- **In a box**: works on that box only. Boxes with a LoRA are striped. A box can have several LoRAs.
- **Scene LoRAs**: work on the whole picture, or only outside the boxes.
- **A normal LoRA loader before the canvas**: works on the whole picture. This is the best place for speed-up LoRAs, and it is faster than Scene LoRAs.

The picker lists the LoRAs made for the node's model.

### Overlapping boxes

Where two boxes overlap, one of them owns the shared area. The other one's LoRAs do nothing there. The overlap has the owner's color and a button, for example **2 blocks 1**. Click it to switch the owner.

Every pair has its own setting. Until you choose, the box in front owns the overlap. Usually the person standing in front should own it.

### Automatic segmentation and masks

With `follow_bodies` on, Stagehand makes its own masks while the picture is being rendered:

1. **Start with the boxes.** For the first steps, each box is the mask for its own LoRAs.
2. **Segment the people.** After `scan_step` steps, a segmentation model (YOLO or SAM 3.1) detects every person in the unfinished picture and traces their body.
3. **Match bodies to boxes.** Each body goes to the Person box it overlaps best. That is how Stagehand knows which LoRA belongs to whom.
4. **Create the masks.** Every matched person gets a mask in the shape of their body, made slightly wider for hair and loose clothes, but never over another person.
5. **Finish with the masks.** For the remaining steps, the body masks replace the boxes. Each person's LoRAs and description work inside their own mask.

All of this happens inside one render. The picture only starts over if you turn on `draft`, and you don't need extra nodes.

- `scan_step` sets when it first segments. It segments again, and updates the masks, at two and four times that step, but not later than 60% of the way through.
- The masks are only used when everybody was found. If the latest look misses someone, all Person boxes are used as masks, the same as with `follow_bodies` off, and Stagehand looks again in between, up to the same 60%.
- `scan_step` is meant for renders of up to 12 steps. With more steps, the early ones are much noisier, so Stagehand waits in proportion: 2 becomes 3 at 20 steps and 7 at 40. It never moves the first scan past a quarter of the steps, unless you set `scan_step` higher than that yourself.
- An outline that looks wrong counts as not found: it covers another person too, or the head is missing.
- With MOSS-Image, the unfinished picture is decoded with [TAEF2](https://github.com/madebyollin/taesd), a tiny decoder that comes with Stagehand. There is nothing to download.
- `draft` makes the body masks count from the very first step. Stagehand renders up to the first scan, segments the people, and then starts the picture over with those masks. Use it when a detail such as glasses lands on the wrong person, which can happen when someone's head is inside another person's box. It costs as many extra steps as the first scan waits for, and the picture will differ from the one without a draft.
- Objects and text always use their box.
- The outlines of the masks are drawn over the last image in the color of each box. No outlines means that the boxes were the masks.
- `segmenter` chooses the model that finds the people:

| | YOLO | SAM 3.1 |
| --- | --- | --- |
| People standing apart | Good | Good |
| People who touch or hug | Can mix up parts of them | Usually keeps them apart |
| Runs on | CPU, no video memory | Graphics card, 1 to 1.5 GB of video memory |
| Extra time per scan | About half a second | About 1 to 4 seconds |
| Download | 55 MB | 1.75 GB |

The times are from an RTX 4070 with 12 GB.

SAM 3.1 makes cleaner masks, but that doesn't always change the picture. In our MOSS-Image tests, the results with both models looked nearly the same. With Krea 2, the picture can still be too rough at step 2 for good masks. With 8 steps, try `scan_step` 3 or 4 if the outlines look wrong. Better masks don't stop Krea 2 from drawing an extra person.

### Boxes in the Enhanced Prompt Editor

[Enhanced Prompt Editor](https://github.com/rwstg/ComfyUI-AI-Prompt-Editor) can show this canvas in its Boxes tab and keep separate boxes for each of its prompt tabs. On Run it puts the boxes and the picture size of the current prompt tab into the Moss Canvas or Krea 2 Canvas node. The boxes that were there before come back with Undo.

## Settings

| Setting | What it does |
| --- | --- |
| `width`, `height` | Picture size, in steps of 16 |
| `scene` | Describes the whole picture |
| `negative` | Negative prompt. It does nothing at CFG 1 |
| `separation` | How strictly boxes ignore each other's descriptions. 1 keeps people apart. Lower it if they should look alike or interact more |
| `plan_steps` (Krea 2 only) | For this many steps at the start, the whole picture reads every description, so Krea 2 knows how many people there are and what they do together. `separation` and `placement` start after that. LoRAs stay in their boxes the whole time. Default 2, 0 turns it off |
| `placement` (Krea 2 only) | For this share of the steps, what a box describes can only appear inside it. Default 0.5 |
| `softness` | Blends LoRAs over this many pixels at the box edges. 0 follows the boxes exactly |
| `batch_size` | Pictures per prompt |
| `follow_bodies` | Segment the people during the render and use body masks instead of the boxes |
| `draft` | Render up to the first scan as a draft, then start over with the body masks from step 1. Off by default |
| `segmenter` | The model that segments the people: YOLO or SAM 3.1 |
| `scan_step` | The step after which it first segments the people and creates the masks. Later gives more exact masks, but leaves fewer steps to use them |
| `prompt_style` (Krea 2 only) | `words` for the normal Krea 2. `bbox tags` only for the community model Krea 2 BBOX or its LoRA |

| Output | What it holds |
| --- | --- |
| `model` | The model with every LoRA limited to its box |
| `positive`, `negative` | The encoded prompts |
| `latent` | An empty latent of the right size |
| `masks` | One rectangular mask per box, for use in other nodes. The body masks are only used inside the render |
| `prompt` | The full text the model reads, useful for checking |

## MOSS-Image and Krea 2

The canvas looks and works the same for both. What differs is how the model finds out where everything goes.

| | MOSS-Image | Krea 2 |
| --- | --- | --- |
| Reads box coordinates | Yes, it was trained to | No |
| How things are placed | Each box's coordinates are written into the prompt | Position in words, and descriptions limited to their box during the first steps |
| Knows how many people there are | Yes, every box is a separate item in the prompt | Only from your text |
| How closely it follows the boxes | Closely | Roughly |
| LoRAs kept apart | Yes | Yes |

### MOSS-Image example

![Moss Canvas with three women, one hugging another from behind, each with her own LoRA, and the finished picture](images/moss_canvas_example.webp)

Three character LoRAs in one picture, with one woman hugging another from behind. Each box has its own LoRA, and the colored shapes are the body masks that Stagehand created while the picture was being made. The middle box owns both overlaps, because she stands in front.

#### One LoRA in a crowd

Here are 3 more examples using just 1 LoRA, but in a crowd. All the same seed (and in MOSS).

![A concert crowd with the LoRA limited to the body mask of one woman](images/moss_crowd_1_segmented.webp)

**Example 1:** Using the SAM 3.1 segmenter, scanned at step 2 and 4 of 8 steps total. Clearly separated, and I see no bleeding, even to the other people in the original box. Maybe a bias towards gender because of the LoRA in the first 2 steps.

![The same crowd with the LoRA limited to the box](images/moss_crowd_2_box.webp)

**Example 2:** Using only the box to separate the LoRA. Pretty much the same composition, but everyone inside the box is clearly affected by the LoRA. Outside the box it's still an unaffected and diverse crowd.

![The same crowd with the LoRA on the whole image](images/moss_crowd_3_whole_image.webp)

**Example 3:** Only used the box to position her within the image, but the LoRA is applied to the whole image. Clearly everyone is affected. The canvas can of course be used this way when not using any character LoRAs. The composition is clearly affected by the LoRA too, and the good old extra MOSS hand is also present.

The workflow is in [`example_workflows/Moss Canvas Example.json`](example_workflows/Moss%20Canvas%20Example.json). Drag it into ComfyUI and pick your own model files and LoRAs, also in the boxes. Then change the trigger words in the prompts to match your LoRAs.

### Why Krea 2 may give worse results

**MOSS-Image reads the layout itself.** Its prompt is a list of items, each with a type, a description and a box. Before it draws anything, it knows how many people there are, where each one stands and which description belongs to whom. Stagehand only has to keep the LoRAs and descriptions apart.

**Krea 2 has nothing like that.** It was trained on plain descriptions, and coordinates mean nothing to it. Stagehand has to steer it from the outside:

1. The prompt says in words where each box is, for example "On the left: ...". Words are much less exact than coordinates.
2. For the first part of the steps, set by `placement`, the picture outside a box can't read that box's description. This pushes each person into their box.

The second part, and `separation`, have a side effect. Each area of the picture is drawn without knowing what the other boxes describe. That leads to problems MOSS-Image rarely has:

- **Extra people.** If one box says "hugging the woman in the white dress", Krea 2 may draw that woman there, and the box that describes her draws her again.
- **Weaker interaction.** Hugging, holding hands and other contact are harder, because neither person's area knows about the other's description.
- **Looser positions.** People can end up beside their box, or be larger or smaller than it.

`plan_steps` is there to reduce this. During the first steps, the whole picture reads every description, and only then are they kept apart. Some clothing details may mix in those steps.

These are limits of the model. A setting can reduce them, but not remove them. The LoRA masks work the same way in both models, so a LoRA still stays in its own area. It just can't help if Krea 2 puts the wrong number of people in the picture.

### Krea 2 example

![Krea 2 Canvas with three women, each with her own LoRA, and the finished picture](images/krea2_canvas_example.webp)

Three character LoRAs in one picture. Each box has its own LoRA, and the colored shapes are the body masks that Stagehand created while the picture was being made. The prompts come from Canvas Prompt Sets.

The workflow is in [`example_workflows/Krea2 Canvas Example.json`](example_workflows/Krea2%20Canvas%20Example.json). Drag it into ComfyUI and pick your own model files and LoRAs, also in the boxes. Then change the trigger words in the prompts to match your LoRAs.

### Getting the most out of Krea 2

- Say **how many people** there are in the scene, for example "exactly three women".
- Describe **everything people do together** in the scene, by position: "The woman on the left hugs the woman in the middle from behind."
- Let each box describe **only its own person**. Don't mention anyone else there, not even as "her" or "the woman beside her".
- If extra people still appear, raise `plan_steps` by one. If clothes or looks mix, lower it.
- Avoid mirrors and crowds in the background.
- Try several seeds. Results vary more than with MOSS-Image.

`prompt_style` has a `bbox tags` option that writes coordinates. It is only for the community model Krea 2 BBOX or its LoRA. The normal Krea 2 puts people in the wrong places with it.

## How it works

Both models handle the picture and the prompt as one row of small pieces, called tokens. A picture token covers 16 × 16 pixels.

1. **The boxes become a prompt and masks.** Both come from the same pixel edges, so they always match.
2. **LoRAs are added per token.** A LoRA is a small correction that is calculated for each token separately. Stagehand adds it only to the picture tokens in a box and the prompt tokens of that box's description. The model's own weights are not changed, and it still runs once per step, however many boxes there are.
3. **Descriptions are kept apart.** Tokens normally read all other tokens, which is how one person's clothes end up on another. `separation` stops the tokens of one box from reading another box's description. Picture tokens still see each other, so light, shadows and touch stay natural.
4. **People are segmented along the way.** With `follow_bodies`, the model's own guess of the finished picture becomes a small preview. YOLO or SAM 3.1 traces the people in it, and the resulting body masks replace the box masks.

## Troubleshooting

| Problem | Try this |
| --- | --- |
| Two faces look alike | Set `separation` to 1, move the boxes apart, and check who owns the overlap |
| People don't interact naturally | Describe what they do together in the scene. Lower `separation` to about 0.8, or let the boxes overlap more |
| An extra person appears | Say "exactly three people" in the scene. Let each box describe only its own person. This happens mostly with Krea 2, see [Getting the most out of Krea 2](#getting-the-most-out-of-krea-2) |
| Something lands outside its box (Krea 2) | Raise `placement` |
| The picture looks stiff (Krea 2) | Lower `placement` |
| The picture splits into two panels | Let the boxes overlap a little, give them different heights, or describe one shared background in the scene |
| No body masks appear | Check that the model for your `segmenter` is installed and that the box is a Person. ComfyUI's console says whether bodies were found |
| A detail in a box's text is ignored, such as a hairstyle | Put it in the scene as well, by position: "the woman on the left has a red braid". A box's LoRA also works on the box's text and pulls it towards what the LoRA was trained on. It doesn't touch the scene text. Lowering the LoRA's strength a little can help too |
| A LoRA isn't in the list | Stagehand may not recognise it as made for this model. Tick **Also show LoRAs made for other models** in the picker |
| A prompt with `---` isn't split | Only the multi-prompt nodes split text. See [Two ways to write your prompts](#two-ways-to-write-your-prompts) |

## Limits

- Krea 2 follows the boxes less closely than MOSS-Image and can add extra people. See [why Krea 2 may give worse results](#why-krea-2-may-give-worse-results).
- LoRAs only work with the model they were made for. A MOSS-Image LoRA won't work in the Krea 2 canvas.
- OFT, BOFT and GLoRA files can't be limited to a box and are refused. DoRA files work, but without their magnitude part.
- With two samplers in a row, the second one starts again from the boxes.
- Prompt enhancers can remove the boxes from the `prompt` output, so don't run it through one.
- `bbox tags` has not been tested with the Krea 2 BBOX model.

## Tests

From the folder that contains `python_embeded`:

```
python_embeded\python.exe ComfyUI\custom_nodes\ComfyUI-Stagehand\tests\test_layout.py
python_embeded\python.exe ComfyUI\custom_nodes\ComfyUI-Stagehand\tests\test_prompts.py
```

`test_regions.py` checks the LoRA regions, and `test_adapters.py` compares LoRA files with ComfyUI's own way of merging them.

## License

[MIT](LICENSE)

The `taef2` folder holds the TAEF2 decoder by Ollin Boer Bohan, also under the [MIT license](taef2/LICENSE).
