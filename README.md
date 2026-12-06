<div align="center">

# LIDNeRF: Language-guided NeRF Editing with InstructDiffusion

**Edit 3D scenes using plain-English instructions.**

You type *"Make the tents green"* or *"Add sunglasses"*, and LIDNeRF edits the reconstructed 3D scene. Only the object you named changes. The rest of the scene stays as it was.

[Pipeline](#-how-it-works) · [3D renders](#-3d-scene-renders-videos) · [Inputs → Outputs](#-inputs--outputs) · [Results](#-quantitative-results) · [Installation](#-installation) · [Usage](#-usage) · [Report (PDF)](Textual_NeRF_Editing.pdf)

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

> **Tip:** Nerfstudio and InstructDiffusion pin different library versions. The simplest setup is two Python environments: one for nerfstudio (`ns-train`, `ns-render`) and one for InstructDiffusion + Lang-SAM. `scripts/run_scene.py --edit-python <path to the second env's python>` connects them. On Windows, nerfstudio is easiest to install under WSL2.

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

### 1. Run a whole scene with one command (fits an 8 GB GPU such as an RTX 4060)

Instead of editing inside NeRF training (Instruct-NeRF2NeRF style: 10–15 GB of VRAM and 4–12 hours), `scripts/run_scene.py` edits every photo **once** and retrains:

1. Train the original scene.
2. Edit a copy of the photos with InstructDiffusion + Lang-SAM (`RP_main.py`).
3. Train on the edited photos.
4. Render both scenes as videos along the captured camera path.

The Instruct-NeRF2NeRF datasets (Bear, Campsite, Face, Farm) from the [project page](https://instruct-nerf2nerf.github.io/) work as-is. The Poster scene is a Nerfstudio dataset:

```bash
ns-download-data nerfstudio --capture-name=poster
```

Then run a scene, for example Bear:

```bash
python scripts/run_scene.py --data data/bear --name bear --edit "Turn the bear into a grizzly bear" --mask-prompt "bear"
```

| Option | What it does |
|---|---|
| `--mask-prompt` | Short object name for Lang-SAM (`"bear"`, `"tent"`). Gives much better masks than the full instruction |
| `--method` | `splatfacto` (default: sharper, fewer floaters) or `nerfacto` |
| `--downscale 2` | Train on the half-size images (`images_2`) to save time and memory |
| `--steps` | Diffusion steps per photo (default 50) |
| `--edit-python` | Python of the InstructDiffusion + Lang-SAM environment, if it's separate from your nerfstudio environment |

Every step is skipped if its output already exists, so you can stop the run and start the same command again to continue. Videos are written to `renders/<name>_original.mp4` and `renders/<name>_edited.mp4`. To add them to this README:

```bash
python scripts/make_readme_media.py renders/bear_original.mp4 renders/bear_edited.mp4 --name bear
```

This writes `docs/videos/bear.mp4` (full length, side by side) and `docs/gifs/bear.gif` (an 8-second preview that plays on GitHub), and prints the HTML to paste in.

> Rough timings on an RTX 4060 for about 200 photos: training ~20–60 min per scene, editing ~10–20 s per photo. These are estimates.

### 2. Edit photos only (InstructDiffusion + Lang-SAM)

`RP_main.py` edits one image, or every `.jpg`/`.jpeg`/`.png` file in a folder:

```bash
python RP_main.py --input path/to/frames/ --edit "Make the tents green" --mask-prompt "tent" --outdir generated_outputs
```

It runs in two phases so that the two models never share the GPU. First InstructDiffusion edits every photo, then it is unloaded and Lang-SAM builds the masks. Finished photos are skipped, so rerunning the same command resumes an interrupted run (add `--overwrite` to redo everything). It works with both the current Lang-SAM (SAM 2.1) and older versions.

Outputs are written under `--outdir`:

| Folder | Contents |
|---|---|
| `final_imgs_<seed>/` | Final photos, with the same file names and formats as the inputs: edited pixels inside the object region, original pixels everywhere else |
| `edited_<seed>/` | Raw InstructDiffusion output for each photo |
| `image_masked_<seed>/` | The object in the edited photo (Lang-SAM mask) |
| `image_masked1_<seed>/` | The object in the original photo (Lang-SAM mask) |

If Lang-SAM can't find the object in a photo, that photo is kept unedited. The seed defaults to 42 and is the same for every photo, which keeps the edit consistent across views. `--ckpt` defaults to `checkpoints/v1-5-pruned-emaonly-adaption-task-humanalign.ckpt`, which is where the download script puts it.

To run InstructDiffusion alone, without masks, use `edit_cli.py`:

```bash
python edit_cli.py --input path/to/frame.jpg --edit "Make the tents green" --outdir logs
```

### 3. Interactive Gradio editor

```bash
python edit_app.py --ckpt checkpoints/v1-5-pruned-emaonly-adaption-task-humanalign.ckpt
```

On Windows, just run `run_editor.bat`. It activates `venv`, sets `PYTHONPATH` and launches the UI.

### 4. Original Instruct-NeRF2NeRF method (needs 10–15 GB of VRAM)

This edits inside NeRF training (the Iterative Dataset Update). It does not fit an 8 GB GPU; use step 1 there instead:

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
├── scripts/run_scene.py    # One command per scene: train → edit photos → retrain → render
├── scripts/make_readme_media.py # Renders → docs/ GIF + MP4 for this README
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
