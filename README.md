# Rhinoplasty benchmark pipeline — placeholder simulator

**What this is:** a working stand-in for Faciefy's Tier A rhinoplasty
simulator + benchmark harness, built because repo access wasn't
available yet. It lets you exercise the *whole pipeline* — dataset,
API contract, metrics, scorecard — on real data now. **It is not
Faciefy's actual model.** Say that plainly when you show this to
them; the value here is "I validated the pipeline and found real
integration issues," not "I replicated your model."

## What's honestly untested

The nose-warping logic in `simulator/rhino_simulator.py` depends on
mediapipe's `FaceMesh` (`mp.solutions.face_mesh`). The sandbox that
built this project had a stripped mediapipe install with no
`face_mesh` module at all, so **the landmark detection and warp were
never run on a real face** — only compile-checked. RMS and SSIM were
runtime-tested on synthetic images. FaceNet, local diffusion generation,
and Ollama quality scoring require their model weights and dependencies.

**Run `smoke_test.py` on one real photo before anything else:**

```bash
pip install -r requirements.txt
python smoke_test.py path/to/one/photo.jpg
```

Open `smoke_test_output.jpg` and check: nose region visibly changed,
rest of the face looks stable, no gross distortion. If it looks wrong,
the landmark index lists at the top of `rhino_simulator.py`
(`NOSE_BRIDGE`, `NOSE_TIP`, etc.) are the first thing to debug — print
`pts` and check the indices against mediapipe's official 468-point
face mesh map before assuming the TPS warp math is at fault.

The upload page defaults to the fast geometric preview so low-memory computers
can use it without loading the generation model. Select **Local AI inpainting**
in the page to use local image generation on a computer with sufficient
available memory. Install its optional dependencies after the base requirements:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install --upgrade --index-url https://download.pytorch.org/whl/cpu torch==2.6.0 torchvision==0.21.0
.\.venv\Scripts\python.exe -m pip install -r requirements-inpaint.txt
```

The first AI simulation downloads the configured Stable Diffusion inpainting
model (about 4 GB). AI inference needs several GB of free system RAM; the app
checks available RAM before loading the model and rejects the request early if
less than 4 GiB is free. A GPU is recommended; CPU inference may take several
minutes per image. On low-memory computers, use the fast geometric preview.
The app preserves all pixels outside its detected nose mask.
This generated preview is not a clinical prediction or a substitute for
consulting a qualified clinician.

The web page also allows the surgeon-set parameters to be entered directly and
can optionally generate a separate AI expected-result preview from the original
photo using those same parameters. This additional preview uses local AI
inpainting, may take several minutes, and is not clinical ground truth.

For a computer without enough RAM/GPU memory, open
[`ai_inpaint_colab.ipynb`](./ai_inpaint_colab.ipynb) in Google Colab, select a
GPU runtime if available, and follow the notebook's upload prompts. Colab free
GPU availability is not guaranteed.

## Setup

```bash
pip install -r requirements.txt
```

The identity score uses FaceNet (`facenet-pytorch`) VGGFace2 embeddings and
returns cosine similarity. The pretrained weights are downloaded on first use.
The LLM quality score uses a local Ollama vision model by default, so no API
key or paid cloud API is needed. Install Ollama, then in PowerShell start the
Ollama app/service and download the default vision model:

```powershell
ollama pull qwen2.5vl:3b
```

Ollama should be available at `http://127.0.0.1:11434`. The benchmark sends
input and simulated face images to that local model for evaluation. Configure a
different model with `OLLAMA_VISION_MODEL`, or use OpenAI instead by setting
`LLM_PROVIDER=openai` and `OPENAI_API_KEY`.

Metric results are recorded independently. If FaceNet or the optional vision
quality judge is unavailable, the simulation still counts as passed when the
simulator returned a valid output; that metric is left blank and its error is
included in the scorecard. A failed simulation is counted separately. Pass/fail
measures whether the simulator produced an output, not whether the metric scores
meet a clinical or quality threshold.

## Get face images (FairFace)

Public dataset, CC BY 4.0, from https://github.com/joojs/fairface — or
the mirror at https://huggingface.co/datasets/HuggingFaceM4/FairFace.
Download a handful (20–50 is enough to demo) into `sample_images/`.
Use clear, front-facing photos — the landmark detector needs a
reasonably visible face and nose.

## Run it

Terminal 1:
```bash
cd api
python app.py
```

Terminal 2:
```bash
cd harness
python run_benchmark.py --images_dir ../sample_images --out ../results
```

On Windows, from the project root, download the model once and run the
benchmark without an OpenAI API key:

```powershell
ollama pull qwen2.5vl:3b
$env:LLM_PROVIDER = "ollama"
.\.venv\Scripts\python.exe .\harness\run_benchmark.py --images_dir .\sample_images --out .\results
```

Outputs land in `results/`:
- `scorecard.csv` — Excel-readable per-image status and metric results, including
  failed images and any individual metric errors
- `summary.csv` — Excel-readable pass/fail totals plus averages and distribution
  statistics per metric
- `metric_averages.xlsx` — formatted Excel workbook with a summary, individual
  image results, and metric descriptions; the benchmark prints its path when done
- `failures.json` — every failure with a reason
- `summary.json` — pass/fail totals and metric counts, mean, median, standard
  deviation, min/max, and p5/p95. Metric averages use only available scores;
  failed metric calculations are reported as missing rather than treated as zero.

The scorecard includes image similarity and pixel-error KPIs (identity, SSIM,
RMS, and mean absolute error), mask-region KPIs (mask coverage, inside/outside
error, and the percentage of changed pixels outside the mask), optional vision
quality ratings, and simulator latency. Aggregate reports include latency
distribution statistics as well as the image metrics.

## Known gaps vs. the real task

- FaceNet identity, local image generation, and Ollama vision-quality
  scoring require their pretrained model weights and local dependencies.
  The local model features do not require paid API credits.
- **No demographic-slice reporting yet.** The real deliverable likely
  wants the scorecard broken out by FairFace's race/gender/age labels,
  not just an overall mean. Easy to add once you're working from
  FairFace's label CSV instead of a loose folder of images — ask if
  you want that built in.
- **Params are guesses.** `RhinoplastyParams` in `rhino_simulator.py`
  (bridge_narrow, tip_refine, etc.) are invented for this stand-in.
  The real simulator's actual parameter set is unknown to this code.

## Swapping in the real simulator later

Everything upstream of the simulator (harness, metrics, API contract)
is written against the `POST /api/simulate/run` shape in `api/app.py`.
Once you have the real repo:
1. Replace `SIMULATOR_REGISTRY` in `api/app.py` with their real
   simulator(s), or point `--api_url` in `run_benchmark.py` straight
   at their running service.
2. The metrics module uses FaceNet identity and a local Ollama quality judge.
3. Everything else — sampling, scorecard, failure logging — carries
   over unchanged.
