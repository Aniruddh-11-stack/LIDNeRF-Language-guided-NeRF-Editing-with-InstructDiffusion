<div align="center">

# LIDNeRF: Language-guided NeRF Editing with InstructDiffusion

**Edit 3D scenes using plain-English instructions.**

You type *"Make the tents green"* or *"Add sunglasses"*, and LIDNeRF edits the reconstructed 3D scene. Only the object you named changes. The rest of the scene stays as it was.

[Pipeline](#-how-it-works) · [3D renders](#-3d-scene-renders-videos) · [Golden bear](#-golden-bear-a-second-scene-on-my-own-gpu) · [Inputs → Outputs](#-inputs--outputs) · [Results](#-quantitative-results) · [Installation](#-installation) · [Usage](#-usage) · [Report (PDF)](Textual_NeRF_Editing.pdf)

<img src="docs/images/results_our_approach.jpg" width="90%" alt="LIDNeRF results: original NeRF vs. 'Make the tents green', 'Add sunglasses', 'Turn the hair green'"/>

</div>

---

## 📌 Overview

A **Neural Radiance Field (NeRF)** builds a 3D scene from a set of ordinary 2D photos. Once you have a NeRF, though, it is hard to *edit*. Earlier text-driven editors such as Instruct-NeRF2NeRF tend to change the **whole** scene (colour shifts, blur, artifacts) when you only wanted to change **one object**.

LIDNeRF fixes this by pairing a strong instruction-following image editor with a text-driven segmenter:

| Component | Role |
|---|---|
| **[Nerfacto](https://docs.nerf.studio/nerfology/methods/nerfacto.html)** (Nerfstudio) | Builds the base 3D scene from 50–300 photos and their camera poses |
| **[InstructDiffusion](https://github.com/cientgu/InstructDiffusion)** | Edits each rendered view from a natural-language instruction. It replaces InstructPix2Pix from IN2N |
| **[Lang-SAM](https://github.com/luca-medeiros/lang-segment-anything)** (GroundingDINO + SAM) | Turns the text prompt into a pixel mask, so only the named object is edited |
| **Iterative Dataset Update** (from [Instruct-NeRF2NeRF](https://instruct-nerf2nerf.github.io/)) | Swaps edited views back into the training set until the edit is consistent from every viewpoint |

This lets LIDNeRF make **local edits**: recolouring, adding small objects, removing objects and replacing objects.

---

## 🧠 How it works

### Proposed methodology

The inputs are a **base NeRF** (trained with Nerfacto) and a **text prompt**. The output is a **new NeRF** with the edit applied.

<p align="center"><img src="docs/images/proposed_methodology.jpg" width="85%" alt="Proposed methodology"/></p>

### Editing model: InstructDiffusion + Lang-SAM

On its own, InstructDiffusion tends to change the *entire* image. We use Lang-SAM masks to keep **only the edited object** and paste it back over the **original background**:

1. **InstructDiffusion** edits the full view from the instruction, giving the *Edited Image*.
2. **Lang-SAM** segments the target object in the *edited* image, giving the edited foreground.
3. **Lang-SAM** segments the same object in the *original* image, which is used to recover the untouched background.
4. **Final image** = original background + edited foreground.
5. The final image replaces the original view in the NeRF training set (Iterative Dataset Update), and training continues.

<table>
<tr>
<td width="50%"><img src="docs/images/editing_architecture.jpg" alt="Expanded editing model architecture"/></td>
<td width="50%"><img src="docs/images/pipeline_visual.jpg" alt="Visual representation of the editing pipeline"/></td>
</tr>
<tr>
<td align="center"><b>Expanded editing-model architecture</b></td>
<td align="center"><b>Worked example: "Make the tents green"</b></td>
</tr>
</table>

---

## 🎥 3D scene renders (videos)

These are fly-through renders of NeRF scenes we trained. Click any GIF for the full-length MP4.

### Our own captures: NeRFacto reconstructions

For these scenes we photographed our own labs on a smartphone from many angles. Camera poses were estimated with **Polycam / KIRI Engine**, and the scenes were trained with **Nerfacto**.

<table>
<tr>
<td align="center"><a href="docs/videos/nerfacto_ai_lab.mp4"><img src="docs/gifs/nerfacto_ai_lab.gif" width="100%"/></a><br/><b>MPSTME AI Lab</b><br/><sub>Input: 2D photos of the AI Lab from different angles</sub></td>
<td align="center"><a href="docs/videos/nerfacto_office.mp4"><img src="docs/gifs/nerfacto_office.gif" width="100%"/></a><br/><b>Office Site</b><br/><sub>Input: office-site capture</sub></td>
</tr>
<tr>
<td align="center"><a href="docs/videos/nerfacto_arvr_lab_1.mp4"><img src="docs/gifs/nerfacto_arvr_lab_1.gif" width="100%"/></a><br/><b>MPSTME AR/VR Lab (view 1)</b><br/><sub>Input: 2D photos of the AR/VR Lab from different angles</sub></td>
<td align="center"><a href="docs/videos/nerfacto_arvr_lab_2.mp4"><img src="docs/gifs/nerfacto_arvr_lab_2.gif" width="100%"/></a><br/><b>MPSTME AR/VR Lab (view 2)</b><br/><sub>Input: 2D photos of the AR/VR Lab from different angles</sub></td>
</tr>
</table>

### Public datasets: NeRFacto and Instruct-NeRF2NeRF baselines

These come from the [Instruct-NeRF2NeRF](https://instruct-nerf2nerf.github.io/) dataset. We reproduced them as a baseline before building our own editing model.

<table>
<tr>
<td align="center" width="50%"><a href="docs/videos/nerfacto_bear.mp4"><img src="docs/gifs/nerfacto_bear.gif" width="100%"/></a><br/><b>Bear: NeRFacto reconstruction</b></td>
<td align="center" width="50%"><a href="docs/videos/in2n_poster.mp4"><img src="docs/gifs/in2n_poster.gif" width="100%"/></a><br/><b>Poster: Instruct-NeRF2NeRF</b></td>
</tr>
<tr>
<td align="center" colspan="2"><a href="docs/videos/in2n_farm_golden_tree.mp4"><img src="docs/gifs/in2n_farm_golden_tree.gif" width="80%"/></a><br/><b>Farm:</b> Original NeRF (left) → <i>"Turn the tree golden"</i> (right)</td>
</tr>
<tr>
<td align="center" colspan="2"><a href="docs/videos/in2n_campsite_snow_desert.mp4"><img src="docs/gifs/in2n_campsite_snow_desert.gif" width="80%"/></a><br/><b>Campsite:</b> <i>"Heavy snow"</i> (left) and <i>"Sahara desert"</i> (right)</td>
</tr>
</table>

> The baseline renders above show the IN2N problem we set out to fix: a prompt about one object (*"turn the tree golden"*) recolours the **whole** scene.

---

## 🖼️ Inputs → Outputs

### Results of our approach (InstructDiffusion + Lang-SAM)

Each scene appears in its original form (input views) and after different text prompts. Only the object named in the prompt changes.

<p align="center"><img src="docs/images/results_our_approach.jpg" width="90%" alt="Original NeRF vs. edited outputs"/></p>

| Input | Prompt | What changes |
|---|---|---|
| Campsite NeRF | *"Make the tents green"* | Only the tents are recoloured; sky, grass and people are unchanged |
| Face NeRF | *"Add sunglasses"* | Adds a small object, consistent across views |
| Face NeRF | *"Turn the hair green"* | Local attribute edit restricted to the hair |

### Object removal and editing in our own office scene

<p align="center"><img src="docs/images/results_door_edits.jpg" width="75%" alt="Door scene: remove sockets, remove mirror, make door red"/></p>

| Input | Prompt | Output |
|---|---|---|
| Office corridor | *"Remove all the sockets"* | Sockets erased, wall intact |
| Office corridor | *"Remove the mirror from the door"* | Glass panel removed from the door |
| Office corridor | *"Make the door red"* | Only the door is recoloured |

<p align="center"><img src="docs/images/instructdiffusion_office_edits.jpg" width="75%" alt="TV wall: remove TV, remove socket, replace TV with photo frame"/></p>

| Input | Prompt | Output |
|---|---|---|
| TV wall | *"Remove the TV"* | TV removed |
| TV wall | *"Remove the socket"* | Socket removed |
| TV wall | *"Replace the TV with a photo frame"* | Object replaced |

### Building blocks

<table>
<tr>
<td width="50%"><img src="docs/images/instructdiffusion_tents.jpg" alt="InstructDiffusion alone: Make the tents green"/></td>
<td width="50%"><img src="docs/images/langsam_masks.jpg" alt="Lang-SAM mask extraction for 'Bear' and 'Tent'"/></td>
</tr>
<tr>
<td align="center"><b>InstructDiffusion alone</b>: <i>"Make the tents green"</i> also tints the whole image green</td>
<td align="center"><b>Lang-SAM</b>: text-prompted masks for <i>"Bear"</i> and <i>"Tent"</i></td>
</tr>
</table>

Sample intermediate outputs (edited frames, Lang-SAM masks and the final composited frames) are in [`generated_outputs/`](generated_outputs/).

---

## 📊 Quantitative results

The scores are CLIP-based, following the protocol of Instruct-NeRF2NeRF and LatentEditor:

| Method | CLIP Text-Image Direction Similarity ↑ | CLIP Direction Consistency ↑ |
|---|:---:|:---:|
| NeRF-Art | 0.2755 | 0.9672 |
| Control4D | 0.2503 | 0.9751 |
| DreamEditor | 0.2604 | 0.9802 |
| IN2N | 0.2788 | 0.9850 |
| LatentEditor | **0.2801** | **0.9881** |
| **LIDNeRF (Ours)** | 0.2785 | 0.9747 |

On text-image direction similarity, LIDNeRF scores close to IN2N and LatentEditor. Its real advantage is **locality**: thanks to the Lang-SAM masks, edits stay on the target object, as the qualitative results above show.

### Limitations
- Results depend on the quality of InstructDiffusion's 2D edits and Lang-SAM's masks. If Lang-SAM finds no object, that view is left unedited.
- Large changes to geometry or spatial layout are still hard, as with other 2D-diffusion-driven NeRF editors.
- Training and editing need a capable GPU. Images around 512 px (max side) work best.

---

## ⚡ Re-run on my own GPU (8 GB laptop)

Our earlier edited 3D scenes had visible noise and floaters. To fix it, I re-ran the whole pipeline on my own laptop, an **NVIDIA RTX 4060 Laptop GPU with 8 GB of VRAM**, and fixed the problems I found along the way.

**What caused the noise.** `RP_main.py` built each final frame by adding and subtracting `uint8` image arrays. Values past 255 wrapped around and produced rainbow pixels. Where the original object's mask was bigger than the edited one, the subtraction left black holes. Each view was damaged differently, and the NeRF rendered those differences as floaters. The final frame is now the original image, with the edited pixels copied in over the union of both Lang-SAM masks.

**Making it fit and run fast on 8 GB.** Out of the box, InstructDiffusion filled the 8 GB GPU, spilled into system RAM and stalled. Three changes in `edit_cli.py` fixed that:

| Change | Why it helps |
|---|---|
| Skip the base SD 1.5 `ckpt_path` | Those weights are only used to start training, and the InstructDiffusion checkpoint replaces all of them |
| Don't build the EMA copy of the UNet | Sampling never uses it. This frees about 3.4 GB |
| Load the model in fp16 | Halves memory again. Sampling already ran under autocast |

`RP_main.py` now also runs the two models one after the other (all edits first, then all masks), so they never share the GPU. Loading both at once could still spill into system RAM.

**GPU config**

| | |
|---|---|
| Laptop | Lenovo Legion Slim 5 (16IRH8, 82YA) |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU (Ada Lovelace, compute capability 8.9) |
| VRAM | 8 GB GDDR6 |
| GPU power | Up to 140 W max TGP; the editing run drew about 80–100 W |
| CPU | Intel Core i7-13620H (13th gen) |
| System RAM | 16 GB |
| OS | Windows 11 |
| NVIDIA driver | 610.62 |
| PyTorch / CUDA | PyTorch 2.1.2 with CUDA 11.8, Python 3.10 |
| 3D training | Nerfstudio 1.0.3 (Nerfacto) |

**Re-run details**

| | |
|---|---|
| Scene | Campsite, 174 frames at 576×384 |
| Instruction | *"Make the tents green"*, seed 42, 100 diffusion steps |
| Editing speed | About 75–85 s per frame, about 4 hours for all 174 frames |
| Resuming | A stopped batch picks up where it left off; `--overwrite` forces a re-edit |
| Mask checking | [`mask_viewer.html`](mask_viewer.html) shows each frame's original, both Lang-SAM masks and the final composite |
| Nerfacto retraining | 30,000 steps in about 2 h 15 min (0.23–0.37 s per step), about 5.4 GB VRAM with the viewer open |
| Fly-through render | 624 frames at 568×383 in about 57 min (about 5.5 s per frame), encoded to a 20.8 s MP4 at 30 fps |

**How each frame is edited.** Lang-SAM masks the tents in the original frame and in InstructDiffusion's edit, and the edited pixels are copied over the union of both masks:

<p align="center"><img src="docs/images/campsite_green_mask_steps.jpg" width="95%" alt="Original frame, Lang-SAM mask on the original tents, Lang-SAM mask on the edited tents, and the final composite for frames 1, 74 and 109"/></p>

**All 174 edited training frames.** Frames marked in red kept the original image because Lang-SAM found no tent in them:

<p align="center"><img src="docs/images/campsite_green_all_174.jpg" width="95%" alt="Grid of all 174 edited Campsite frames with green tents"/></p>

**The retrained 3D scene.** Nerfacto trained on the 174 edited frames, rendered along a path through the training cameras. Click the GIF for the full-quality MP4:

<p align="center"><a href="docs/videos/campsite_green_flythrough.mp4"><img src="docs/gifs/campsite_green_flythrough.gif" width="70%" alt="Fly-through of the retrained Campsite NeRF with green tents"/></a></p>

The background stays clean from every angle, with no rainbow pixels or black holes. A few tents keep red edges in close-up views, where Lang-SAM masked only the front tent or found nothing. That run used the full instruction as the mask prompt. `RP_main.py` now has `--mask-prompt` for a short object name such as "tent", which should help with those.

**Windows notes**
- Windows paths are limited to 260 characters. If a mask or checkpoint fails to save with "cannot be opened", use a short `--outdir`, or pass `--timestamp <short>` and `--relative-model-dir <short>` to `ns-train`.
- If training stalls with the GPU memory full and power draw low, render the viewer in smaller chunks with `--pipeline.model.eval-num-rays-per-chunk 8192`.

---

## 🐻 Golden bear: a second scene on my own GPU

The bear statue from the public [Instruct-NeRF2NeRF](https://instruct-nerf2nerf.github.io/) dataset, turned gold and retrained in 3D on the same RTX 4060 laptop. The camera follows one level circle that loops. Click the GIF for the full-quality MP4:

<p align="center"><a href="docs/videos/bear_gold_orbit.mp4"><img src="docs/gifs/bear_gold_orbit.gif" width="75%" alt="Looping circular render of the golden bear 3D scene"/></a></p>

**Lang-SAM masks for all 96 photos.** The prompt was just "bear", and Lang-SAM found it in every photo. These are the masks on InstructDiffusion's edits, before colour matching:

<p align="center"><img src="docs/images/bear_gold_langsam_all_96.jpg" width="95%" alt="Lang-SAM cut-outs of the golden bear from all 96 photos"/></p>

**How each photo is edited:**

<p align="center"><img src="docs/images/bear_gold_mask_steps.jpg" width="95%" alt="Original photo, gold tint, InstructDiffusion edit, Lang-SAM mask and final image for photos 17, 35, 60 and 73"/></p>

1. **Lang-SAM** finds the bear, and [`scripts/pretint.py`](scripts/pretint.py) tints it gold.
2. **InstructDiffusion** edits the tinted photo with *"Make the statue shiny polished gold"* at `--strength 0.6`.
3. **Lang-SAM** masks the bear again, and the edit is pasted over the original background.
4. [`scripts/harmonize.py`](scripts/harmonize.py) matches the gold to the same shade in every photo.

> **Why the tint?** Most of the gold colour comes from steps 1 and 4, not from InstructDiffusion alone. Without the tint, InstructDiffusion drew a different statue in each view (a human face from the front, faceted shapes from behind), and a NeRF can't turn those into one object.

**All 96 final training photos:**

<p align="center"><img src="docs/images/bear_gold_all_96.jpg" width="95%" alt="Grid of all 96 final golden bear training photos"/></p>

| | |
|---|---|
| Photos | 96 at 994×738 |
| Edit settings | seed 42, 100 diffusion steps, text CFG 5, image CFG 1.5, strength 0.6 |
| Editing and masking | About 13 s per edit and 4 s per mask, about 30 min in total |
| Nerfacto training | 30,000 steps in about 2 h 10 min |
| Circular render | 288 frames at 960×540, about 15–21 s per frame, encoded to a 12 s MP4 at 24 fps |

The finish is a warm satin gold rather than a mirror shine. The pale patch on the bear's side is sunlight in the original photos.

<details>
<summary><b>Commands to reproduce it</b></summary>

```bash
python scripts/pretint.py --input data/bear/images --mask-prompt bear --output data/bear_tint
python RP_main.py --input data/bear_tint --edit "Make the statue shiny polished gold" --mask-prompt bear --strength 0.6 --cfg-text 5 --cfg-image 1.5 --seed 42 --outdir out/b
python scripts/harmonize.py --run out/b --seed 42 --reference data/bear_tint --output data/bear_gold/images
cp data/bear/transforms.json data/bear_gold/
```

Then, in the Nerfstudio environment:

```bash
ns-train nerfacto --data data/bear_gold --experiment-name bear_gold --timestamp g1 --relative-model-dir m --max-num-iterations 30000 --pipeline.model.eval-num-rays-per-chunk 8192 nerfstudio-data
python scripts/orbit_path.py --data data/bear_gold --output bear_orbit.json --radius-scale 1.05 --raise-aim -0.045
ns-render camera-path --load-config outputs/bear_gold/nerfacto/g1/config.yml --camera-path-filename bear_orbit.json --output-path renders/bear --output-format images
ffmpeg -framerate 24 -i renders/bear/%05d.jpg -c:v libx264 -crf 20 -pix_fmt yuv420p bear_gold_orbit.mp4
```

</details>

---

## 🛠️ Installation

### 🍎 Option A: Mac (Apple Silicon)
The code automatically detects `MPS` (Metal Performance Shaders) acceleration.

```bash
pip3 install -r requirements.txt
```

> It runs slower than on a dedicated NVIDIA GPU, but it works fully.

### 🪟 Option B: Windows / Linux (NVIDIA GPU)

```bash
pip install -r requirements.txt
```

DeepSpeed is optional but recommended for faster training. It is not fully supported on Windows, where `main.py` falls back to the `gloo` backend.

```bash
pip install deepspeed
```

### Extra dependencies

Lang-SAM is needed for masked edits:

```bash
pip install git+https://github.com/luca-medeiros/lang-segment-anything.git
```

Nerfstudio and Instruct-NeRF2NeRF are needed for the 3D part. See [`in2n/instruct-nerf2nerf`](in2n/instruct-nerf2nerf):

```bash
pip install nerfstudio
```

```bash
pip install -e in2n/instruct-nerf2nerf
```

### Download the InstructDiffusion checkpoints

```bash
bash scripts/download_pretrained_instructdiffusion.sh
```

---

## 🚀 Usage

### 1. Build the base NeRF (Nerfacto)

Capture 50–300 photos of the scene, or a video. Then process them and train:

```bash
ns-process-data images --data {RAW_IMAGES_DIR} --output-dir {PROCESSED_DATA_DIR}
```

```bash
ns-train nerfacto --data {PROCESSED_DATA_DIR}
```

> **Tip:** Keep training images around 512 px on the long side to avoid OOM errors in the diffusion editor. Add `nerfstudio-data --downscale-factor {2,4,8}` to the end of the `ns-train` command if needed.

### 2. Edit views (InstructDiffusion + Lang-SAM)

`RP_main.py` runs the full masked-edit pipeline on one image, or on every `.jpg`/`.jpeg`/`.png` file in a folder (for example, your NeRF training frames):

```bash
python RP_main.py --input path/to/frame.jpg --edit "Make the tents green" --outdir generated_outputs
```

```bash
python RP_main.py --input path/to/frames/ --edit "Make the tents green" --outdir generated_outputs --seed 42
```

Two optional flags help when the result isn't right:

- `--mask-prompt bear` gives Lang-SAM a short object name instead of the whole instruction.
- `--strength 0.6` starts from the input photo instead of pure noise, so the object keeps its shape (default `1.0`).

Outputs are written under `--outdir`:

| Folder | Contents |
|---|---|
| `edited_<seed>/` | Raw InstructDiffusion edits, reused if a stopped run is resumed |
| `final_imgs_<seed>/` | Final composited frames: original background + edited object |
| `image_masked_<seed>/` | Edited foreground (Lang-SAM mask on the InstructDiffusion output) |
| `image_masked1_<seed>/` | Original object (Lang-SAM mask on the input) |

If Lang-SAM can't find the object in a frame, that frame is kept unedited. `--ckpt` defaults to `checkpoints/v1-5-pruned-emaonly-adaption-task-humanalign.ckpt`, which is where the download script puts it.

To run InstructDiffusion alone, without masks, use `edit_cli.py`:

```bash
python edit_cli.py --input path/to/frame.jpg --edit "Make the tents green" --outdir logs
```

### 3. Interactive Gradio editor

```bash
python edit_app.py --ckpt checkpoints/v1-5-pruned-emaonly-adaption-task-humanalign.ckpt
```

On Windows, just run `run_editor.bat`. It activates `venv`, sets `PYTHONPATH` and launches the UI.

### 4. Edit the full 3D scene

Run the Iterative Dataset Update on the trained Nerfacto model:

```bash
ns-train in2n --data {PROCESSED_DATA_DIR} --load-dir {outputs/.../nerfstudio_models} --pipeline.prompt "Make the tents green"
```

> The bundled `in2n` package still calls InstructPix2Pix (`in2n/ip2p.py`). To reproduce LIDNeRF, swap in the frames edited by step 2 (InstructDiffusion + Lang-SAM) during the dataset update.

### 5. Training (InstructDiffusion core)

```bash
torchrun --nproc_per_node=1 main.py --base configs/your_config.yaml --train True --name test_run
```

---

## 📂 Project structure

```
├── RP_main.py              # InstructDiffusion + Lang-SAM masked editing pipeline
├── scripts/pretint.py      # Tints the object before editing, so all views agree
├── scripts/harmonize.py    # Matches the edited object's colour across views
├── scripts/orbit_path.py   # Circular camera path for ns-render
├── edit_cli.py             # InstructDiffusion single-image CLI editor
├── edit_app.py             # Gradio interactive editor
├── main.py                 # Training entry point (auto-detects CUDA / MPS)
├── in2n/                   # Instruct-NeRF2NeRF (Iterative Dataset Update on Nerfstudio)
├── ldm/, stable_diffusion/ # Latent-diffusion backbone
├── configs/                # Model / training configs
├── notebooks/lang_sam.ipynb# Lang-SAM mask experiments
├── generated_outputs/      # Edited frames, masks, final composites
├── docs/                   # README media: images, GIFs, MP4 renders
└── Textual_NeRF_Editing.pdf# Full project report
```

---

## 👥 Team

**Manan Shah** · **Aniruddh Kulkarni** · **Khushal Sharma**

Under the guidance of **Dr. Vaishali Kulkarni**, Department of Artificial Intelligence, MPSTME, SVKM's NMIMS, Mumbai (2023–24).

The full write-up is in the project report: [`Textual_NeRF_Editing.pdf`](Textual_NeRF_Editing.pdf).

## 🤝 Contributing

1. Fork the repo.
2. Create a branch: `git checkout -b my-new-feature`.
3. Commit, push, and open a Pull Request.

## 📚 References

- Haque et al., *Instruct-NeRF2NeRF: Editing 3D Scenes with Instructions*, ICCV 2023. [arXiv:2303.12789](https://arxiv.org/abs/2303.12789)
- Geng et al., *InstructDiffusion: A Generalist Modeling Interface for Vision Tasks*, 2023. [arXiv:2309.03895](https://arxiv.org/abs/2309.03895)
- Khalid et al., *LatentEditor: Text Driven Local Editing of 3D Scenes*, 2023. [arXiv:2312.09313](https://arxiv.org/abs/2312.09313)
- Song et al., *Blending-NeRF: Text-Driven Localized Editing in Neural Radiance Fields*, ICCV 2023.
- Tancik et al., *Nerfstudio: A Modular Framework for Neural Radiance Field Development*, SIGGRAPH 2023.
- Medeiros, *Lang-Segment-Anything*. [GitHub](https://github.com/luca-medeiros/lang-segment-anything)
- Mildenhall et al., *NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis*, ECCV 2020.

## 📄 License

See [LICENSE](LICENSE).
