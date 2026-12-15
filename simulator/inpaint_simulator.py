"""
inpaint_simulator.py

AI-inpainting rhinoplasty simulator (research demo, NOT a clinical
prediction).

Pipeline per image:
  1. Detect landmarks (reuses RhinoplastySimulator's FaceLandmarker).
  2. Geometry step: run the landmark warp so the nose takes the target
     shape. (Set use_warp_guidance=False to skip and inpaint the
     original image instead.)
  3. Build the nose mask automatically (nose_mask.py), excluding mouth.
  4. Crop a square around the face, resize to 512x512, and run Stable
     Diffusion inpainting at low/medium `strength` ONLY inside the mask,
     so the model refines skin texture/lighting on the warped nose
     rather than inventing a new one.
  5. Resize back and composite with the feathered mask, so every pixel
     outside the mask is IDENTICAL to the input (the "before" image).
  6. Return the result, the mask, and metadata (seed, model, timing).

Heavy dependencies (torch, diffusers) are imported lazily, so the
rest of the project still runs without them.

Setup:
    pip install torch torchvision diffusers transformers accelerate safetensors
    (NVIDIA GPU: install the CUDA build of torch from pytorch.org first.)
First run downloads ~4 GB of model weights from Hugging Face.
CPU works but is slow (minutes per image); a GPU is strongly advised.

Override the model with env var INPAINT_MODEL_ID if the default repo
name has moved. Verify it exists on huggingface.co before first run.
"""

import os
import sys
import time
import numpy as np
import cv2

from rhino_simulator import RhinoplastySimulator, RhinoplastyParams
from nose_mask import build_nose_mask, face_crop_box

DEFAULT_MODEL_ID = os.environ.get(
    "INPAINT_MODEL_ID", "stable-diffusion-v1-5/stable-diffusion-inpainting"
)
DEFAULT_PROMPT = (
    "Photorealistic subtle rhinoplasty simulation on the same person in the "
    "reference image. Naturally refined nose bridge and tip, anatomically "
    "plausible proportions, realistic original skin texture, lighting and "
    "shadows. Preserve the person's exact identity and facial features. "
    "Only the masked nose area is edited; match its boundaries seamlessly."
)
DEFAULT_NEGATIVE = (
    "different person, changed eyes, changed mouth, changed face shape, "
    "deformed nose, distorted anatomy, extra nostrils, asymmetrical nostrils, "
    "blurry, cartoon, painting, plastic skin, scar, bruise, bandage, text, watermark"
)
WORK_SIZE = 512


def _available_memory_gib():
    if sys.platform != "win32":
        return None

    import ctypes

    class MemoryStatus(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    status = MemoryStatus()
    status.dwLength = ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return None
    return status.ullAvailPhys / (1024 ** 3)


class InpaintRhinoSimulator:
    def __init__(self, landmark_sim: RhinoplastySimulator = None,
                 model_id: str = DEFAULT_MODEL_ID):
        self._lm = landmark_sim or RhinoplastySimulator()
        self._model_id = model_id
        self._pipe = None       # loaded lazily on first use
        self._device = None

    def _load_pipeline(self):
        if self._pipe is not None:
            return
        available_memory = _available_memory_gib()
        if available_memory is not None and available_memory < 4:
            raise RuntimeError(
                "Local AI inpainting was not started because only "
                f"{available_memory:.1f} GiB of RAM is currently free. "
                "It can exhaust system memory on this PC. Close other apps and "
                "retry when at least 4 GiB is free, or choose the fast geometric "
                "preview."
            )
        try:
            import torch
        except ImportError as e:
            raise RuntimeError(
                "Local AI inpainting needs PyTorch. Install "
                "requirements-inpaint.txt from the project root."
            ) from e

        if not hasattr(torch, "accelerator"):
            raise RuntimeError(
                f"Local AI inpainting needs PyTorch 2.6.0; found {torch.__version__}. "
                "From the project root, install the pinned CPU-compatible packages "
                "using the commands in README.md, then restart the API server."
            )

        try:
            from diffusers import StableDiffusionInpaintPipeline
        except ImportError as e:
            raise RuntimeError(
                "Local AI inpainting dependencies are missing. From the project "
                "root, install them with:\n"
                "  python -m pip install -r requirements-inpaint.txt"
            ) from e

        self._torch = torch
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if self._device == "cuda" else torch.float32
        pipe = StableDiffusionInpaintPipeline.from_pretrained(
            self._model_id, torch_dtype=dtype, safety_checker=None,
            requires_safety_checker=False,
        )
        self._pipe = pipe.to(self._device)
        self._pipe.set_progress_bar_config(disable=True)

    def close(self):
        self._lm.close()

    def simulate(self, image_bgr: np.ndarray, params: RhinoplastyParams = None,
                 seed: int = 1234, strength: float = 0.5,
                 guidance_scale: float = 6.0, steps: int = 30,
                 use_warp_guidance: bool = True,
                 prompt: str = DEFAULT_PROMPT,
                 negative_prompt: str = DEFAULT_NEGATIVE):
        t0 = time.time()
        if params is None:
            params = RhinoplastyParams()

        pts = self._lm._landmarks(image_bgr)
        if pts is None:
            return None, {"status": "error", "reason": "no_face_detected"}

        # Step 2: geometry guidance.
        if use_warp_guidance:
            guided, wmeta = self._lm.simulate(image_bgr, params)
            if guided is None:
                return None, wmeta
        else:
            guided = image_bgr.copy()

        # Step 3: mask on the full-size image.
        mask_full, mdbg = build_nose_mask(pts, image_bgr.shape)

        # Step 4: crop around the face and resize for the model.
        x0, y0, x1, y1 = face_crop_box(pts, image_bgr.shape)
        crop = guided[y0:y1, x0:x1]
        mcrop = mask_full[y0:y1, x0:x1]
        ch, cw = crop.shape[:2]
        crop_in = cv2.resize(crop, (WORK_SIZE, WORK_SIZE),
                             interpolation=cv2.INTER_AREA)
        mask_in = cv2.resize(mcrop, (WORK_SIZE, WORK_SIZE),
                             interpolation=cv2.INTER_LINEAR)

        self._load_pipeline()
        from PIL import Image
        pil_img = Image.fromarray(cv2.cvtColor(crop_in, cv2.COLOR_BGR2RGB))
        # Binary mask for the model; soft mask is used for compositing.
        pil_mask = Image.fromarray(((mask_in > 0.3) * 255).astype(np.uint8))
        gen = self._torch.Generator(device="cpu").manual_seed(int(seed))

        result = self._pipe(
            prompt=prompt, negative_prompt=negative_prompt,
            image=pil_img, mask_image=pil_mask,
            height=WORK_SIZE, width=WORK_SIZE,
            strength=float(strength), guidance_scale=float(guidance_scale),
            num_inference_steps=int(steps), generator=gen,
        ).images[0]

        out_crop = cv2.cvtColor(np.array(result), cv2.COLOR_RGB2BGR)
        out_crop = cv2.resize(out_crop, (cw, ch),
                              interpolation=cv2.INTER_CUBIC)

        # Step 5: composite. Outside the mask == the original "before".
        # (Original, not warped: the warp is part of the edit and only
        # survives inside the mask region via the model output.)
        a = mcrop[..., None].astype(np.float32)
        base = image_bgr[y0:y1, x0:x1].astype(np.float32)
        blended = a * out_crop.astype(np.float32) + (1 - a) * base
        final = image_bgr.copy()
        final[y0:y1, x0:x1] = np.clip(np.rint(blended), 0, 255).astype(np.uint8)

        mask_u8 = np.rint(mask_full * 255).astype(np.uint8)
        meta = {
            "status": "ok",
            "backend": "sd_inpaint",
            "model_id": self._model_id,
            "device": self._device,
            "seed": int(seed),
            "strength": float(strength),
            "guidance_scale": float(guidance_scale),
            "steps": int(steps),
            "use_warp_guidance": bool(use_warp_guidance),
            "mask": mdbg,
            "params": params.__dict__,
            "inference_s": round(time.time() - t0, 2),
            "_mask": mask_u8,   # ndarray; the API pops this before JSON
        }
        return final, meta
