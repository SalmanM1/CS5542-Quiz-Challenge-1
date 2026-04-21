# E-Commerce Product Diffusion — Controlled Image Generation with Stable Diffusion

**Course:** CS 5542 — Quiz Challenge-1 (GenAI: Stable Diffusion)
**Scenario chosen:** Option 1 — E-Commerce Product Image Generation
---

## 1. What this project does

Given a structured product-catalog record —

```json
{
  "title": "leather crossbody handbag",
  "category": "accessories / bags",
  "color": "black",
  "material": "smooth grain leather, gold-tone hardware",
  "attributes": "adjustable strap, front flap closure, minimalist",
  "view": "front view, product centered"
}
```

— the pipeline:

1. Builds **two prompt variants** from the same metadata record:
   * a **naive** title-only baseline, and
   * a **structured** prompt using a deliberately short template + a
     **negative prompt** (the required *control mechanism*).
2. Runs **Stable Diffusion** (`diffusers`) to generate *N* images per variant
   with reproducible per-sample seeds.
3. Scores outputs with four **CLIP-based metrics**: prompt alignment,
   consistency, diversity, and an e-commerce-specific visual-quality proxy.
4. Writes a full report: per-product comparison grids, an aggregate bar
   chart, a CSV of raw metrics, and a markdown summary.

The structured template was deliberately trimmed to stay under CLIP's
77-token limit, so the alignment metric is fair across strategies.

---

## 2. Repository layout

```
ecommerce_product_diffusion/
├── data/
│   └── inputs.json          # structured product metadata (5 items)
├── outputs/                 # generated PNGs (created at runtime)
├── reports/                 # metrics.csv, report.md, comparison grids, bar chart
├── src/
│   ├── prompts.py           # data -> prompt mapping (naive vs structured + negatives)
│   ├── pipeline.py          # StableDiffusionRunner wrapper over diffusers
│   ├── evaluation.py        # CLIP-based metrics
│   └── report.py            # CSV / markdown / figure writers
├── main.py                  # end-to-end experiment runner (CLI)
├── requirements.txt
└── README.md
```

---

## 3. Setup

Tested on Windows 11 with Python 3.10+.

```powershell
cd ecommerce_product_diffusion
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

**GPU (optional but recommended):** if you have CUDA, install the matching
`torch` / `torchvision` build *before* running `pip install -r requirements.txt`
from <https://pytorch.org/get-started/locally/>. On CPU the default model
(`sd-turbo`, 4 steps) still runs, just slower.

First run downloads Stable Diffusion (~2 GB) and CLIP (~600 MB) into your
local HuggingFace cache. Subsequent runs are offline.

---

## 4. Running the experiment

From the `ecommerce_product_diffusion/` folder:

```powershell
python main.py
```

Useful flags:

| Flag             | Default                  | Meaning                                   |
|------------------|--------------------------|-------------------------------------------|
| `--model`        | `stabilityai/sd-turbo`   | Any HF Stable Diffusion checkpoint.       |
| `--num-images`   | `3`                      | Samples per (product, strategy).          |
| `--steps`        | `4`                      | Diffusion steps.                          |
| `--guidance`     | `0.0`                    | CFG. Use ~7.5 for SD-1.5.                 |
| `--height/--width` | `512 / 512`            | Image size.                               |
| `--seed`         | `2026`                   | Base seed; sample *i* uses `seed + i`.    |
| `--skip-eval`    | off                      | Skip CLIP scoring (no second download).   |

Higher-quality final run:

```powershell
python main.py --model runwayml/stable-diffusion-v1-5 --steps 25 --guidance 7.5 --num-images 3
```

After it finishes:

* `outputs/<pid>/<strategy>/*.png` — all generated images.
* `reports/grids/<pid>_comparison.png` — naive-vs-structured grid per product.
* `reports/summary_bar_chart.png` — averaged metrics, naive vs structured.
* `reports/metrics.csv` — raw per-product numbers.
* `reports/report.md` — markdown summary, ready to paste into the PPT.

---

## 5. Dataset

The product schema is modeled on the **Amazon Product Data** release
(<https://nijianmo.github.io/amazon/index.html>) combined with the
**DeepFashion** attribute vocabulary
(<http://mmlab.ie.cuhk.edu.hk/projects/DeepFashion.html>). No real images are
bundled in this repository -- those datasets are only used as a *source of
realistic product-metadata shapes* (title, category, material, attribute
tags, view). The five records in `data/inputs.json` are hand-authored using
that schema to cover diverse product categories: footwear, bags,
kitchenware, lighting, and consumer electronics.

---

## 6. Methodology

### 6.1 Pipeline (Stable Diffusion)

`src/pipeline.py` wraps `diffusers.StableDiffusionPipeline`:

* Default model: `stabilityai/sd-turbo` (fast, CPU-friendly, 1-4 steps).
* Fallback model: `runwayml/stable-diffusion-v1-5`.
* Attention slicing enabled to keep RAM/VRAM low.
* Safety checker disabled so educational product renders are not silently
  blanked; the negative prompt still forbids human figures, text, and
  watermarks which covers the common catalog-safety concerns.
* Seeds are deterministic: image *i* always uses `base_seed + i`.

### 6.2 Data-to-prompt mapping

Defined in `src/prompts.py`.

**Naive template:**

```
"a {title}"
```

**Structured template (designed to stay under 77 CLIP tokens):**

```
"a {color} {title},
 {attributes}, {material},
 product photography, white seamless background, studio softbox lighting,
 {view}, sharp focus, clean shadows, catalog shot"
```

**Negative prompt (control mechanism):** suppresses blurry output, text,
watermarks, logos, cluttered backgrounds, hands, people, mannequins, and
"multiple products" -- the most common ways a naive catalog prompt ruins
an otherwise good shot. See `DEFAULT_NEGATIVE_PROMPT` in `src/prompts.py`.

### 6.3 Control strategy

The assignment requires at least one control mechanism. This project stacks
**two**:

1. **Structured prompt template** — forces a fixed ordering of
   subject → attributes → style → view/lighting, so the model always gets
   the same kind of information in the same position.
2. **Paired negative prompt** — steers the sampler *away* from the most
   common e-commerce failure modes (text/logos/watermarks/clutter/people).

ControlNet is supported as a natural extension (the runner uses `diffusers`,
so swapping in `StableDiffusionControlNetPipeline` is a few-line change).

### 6.4 Evaluation

`src/evaluation.py` uses OpenAI CLIP (`openai/clip-vit-base-patch32`) as a
shared text/image embedding space:

| Metric              | Definition                                                                                      | Higher means                               |
|---------------------|-------------------------------------------------------------------------------------------------|--------------------------------------------|
| `prompt_alignment`  | mean cosine(image, prompt)                                                                      | subject fidelity                           |
| `consistency`       | mean pairwise cosine(image_i, image_j) inside a (product, strategy) batch                       | stable product identity across samples     |
| `diversity`         | `1 - consistency`                                                                               | more varied samples (useful for catalog)   |
| `visual_quality`    | mean cosine(image, *"professional product photo, white background, studio lighting, sharp ..."*) | cleaner, catalog-style renders             |

Aggregate numbers are computed per strategy and written to
`reports/report.md` and `reports/summary_bar_chart.png`.

**Baseline vs improved comparison:** naive prompt = baseline, structured +
negative prompt = improved. The per-product grid in `reports/grids/` gives
the qualitative side-by-side; the bar chart gives the quantitative one.

---

## 7. Expected findings (what to look for in the report)

By construction we expect:

* **Higher `consistency` for structured prompts** — the structured template
  pins the background/lighting/view, so samples of the same product look
  like photos of the same item.
* **Higher `visual_quality` for structured prompts** — the "white seamless
  background, studio softbox lighting, catalog shot" tags push outputs
  toward real e-commerce aesthetics.
* **Slightly *lower* `diversity` for structured prompts** — the classic
  **control-vs-diversity trade-off** that the assignment explicitly asks
  us to analyze.
* **Prompt alignment can go either way:** if the structured prompt is kept
  short (which it is here) CLIP sees it fully and alignment should be at
  parity or slightly higher; if it were longer than 77 tokens CLIPScore
  would artificially penalize it. (We observed this effect in the sister
  Pet Health project and deliberately designed the template shorter here.)

**Failure cases** to call out in the PPT will come from the actual grids:
common ones are duplicated products, text hallucinations, and
over-smoothed materials on small electronics.