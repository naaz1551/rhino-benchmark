"""Image similarity and quality metrics for the rhinoplasty benchmark."""

import base64
import json
import os
from functools import lru_cache

import numpy as np
import cv2
import requests
from skimage.metrics import structural_similarity as ssim


class QualityJudgeError(RuntimeError):
    """An API request failed; includes the provider's error without credentials."""


def rms_score(img_a: np.ndarray, img_b: np.ndarray) -> float:
    """Root-mean-square pixel difference, 0..255 scale. Lower = closer."""
    a = img_a.astype(np.float32)
    b = img_b.astype(np.float32)
    return float(np.sqrt(np.mean((a - b) ** 2)))


def mae_score(img_a: np.ndarray, img_b: np.ndarray) -> float:
    """Mean absolute pixel difference, 0..255 scale. Lower = closer."""
    a = img_a.astype(np.float32)
    b = img_b.astype(np.float32)
    return float(np.mean(np.abs(a - b)))


def ssim_score(img_a: np.ndarray, img_b: np.ndarray) -> float:
    """Structural similarity, 0..1. Higher = more similar."""
    gray_a = cv2.cvtColor(img_a, cv2.COLOR_BGR2GRAY)
    gray_b = cv2.cvtColor(img_b, cv2.COLOR_BGR2GRAY)
    score, _ = ssim(gray_a, gray_b, full=True)
    return float(score)


@lru_cache(maxsize=1)
def _load_facenet():
    try:
        import torch
        from facenet_pytorch import InceptionResnetV1, MTCNN
    except ImportError as exc:
        raise RuntimeError(
            "FaceNet dependencies are missing; install requirements.txt "
            "(facenet-pytorch, torch, and torchvision)."
        ) from exc

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    detector = MTCNN(image_size=160, margin=0, keep_all=False, device=device)
    embedder = InceptionResnetV1(pretrained="vggface2").eval().to(device)
    return torch, detector, embedder, device


def identity_score_facenet(img_a: np.ndarray, img_b: np.ndarray) -> float:
    """Return cosine similarity of FaceNet VGGFace2 embeddings (-1..1)."""
    torch, detector, embedder, device = _load_facenet()

    def embed(img_bgr: np.ndarray, label: str):
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        face = detector(np.ascontiguousarray(rgb))
        if face is None:
            raise ValueError(f"FaceNet could not detect a face in the {label} image.")
        with torch.no_grad():
            return embedder(face.unsqueeze(0).to(device))[0]

    embedding_a = embed(img_a, "input")
    embedding_b = embed(img_b, "output")
    similarity = torch.nn.functional.cosine_similarity(
        embedding_a.unsqueeze(0), embedding_b.unsqueeze(0), dim=1
    )
    return float(similarity.item())


def llm_quality_score(img_a: np.ndarray, img_b: np.ndarray) -> dict:
    """Score realism and visible artifacts with the configured vision model."""
    return call_vision_judge(img_a, img_b)


def call_vision_judge(
    before_bgr: np.ndarray, after_bgr: np.ndarray, api_key: str | None = None
) -> dict:
    """Use Ollama locally by default; OpenAI is available via LLM_PROVIDER=openai."""
    def image_base64(image: np.ndarray) -> str:
        ok, encoded = cv2.imencode(
            ".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90]
        )
        if not ok:
            raise ValueError("Could not encode an image for the quality judge.")
        return base64.b64encode(encoded.tobytes()).decode("ascii")

    rubric = (
        "Evaluate the AFTER image as a simulated rhinoplasty result, using BEFORE "
        "only as the reference for identity and context. This is a visual quality "
        "assessment, not medical advice. Score each item from 1 (poor) to 10 "
        "(excellent): photorealism, artifact_control (absence of visible warping "
        "or blending artifacts, especially around the nose), and "
        "identity_preservation (whether the person still appears to be the same "
        "person). Provide an overall score from 1 to 10 and concise evidence-based "
        "rubric_notes. Return only a JSON object with numeric keys score, "
        "photorealism, artifact_control, identity_preservation, and string "
        "rubric_notes."
    )

    provider = os.getenv("LLM_PROVIDER", "ollama").strip().lower()
    before_image = image_base64(before_bgr)
    after_image = image_base64(after_bgr)

    if provider == "ollama":
        base_url = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
        model = os.getenv("OLLAMA_VISION_MODEL", "qwen2.5vl:3b")
        try:
            response = requests.post(
                f"{base_url}/api/chat",
                json={
                    "model": model,
                    "stream": False,
                    "format": "json",
                    "messages": [
                        {
                            "role": "user",
                            "content": (
                                f"{rubric}\n\nBEFORE (original face) is the first "
                                "image. AFTER (simulated result) is the second image."
                            ),
                            "images": [before_image, after_image],
                        }
                    ],
                },
                timeout=300,
            )
        except requests.RequestException as exc:
            raise QualityJudgeError(
                "Could not reach Ollama. Start Ollama and ensure the vision model "
                f"'{model}' is installed (`ollama pull {model}`). Details: {exc}"
            ) from exc
        if not response.ok:
            detail = response.text.strip() or "No response details provided."
            raise QualityJudgeError(
                f"Ollama API error (HTTP {response.status_code}): {detail[:1000]}"
            )
        try:
            payload = response.json()
            content = payload["message"]["content"]
            result = json.loads(content)
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError("Ollama returned an invalid quality-score response.") from exc
    elif provider == "openai":
        api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "OPENAI_API_KEY is required when LLM_PROVIDER=openai."
            )
        response = requests.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}"},
            json={
                "model": os.getenv("OPENAI_VISION_MODEL", "gpt-4o-mini"),
                "response_format": {"type": "json_object"},
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": rubric},
                            {"type": "text", "text": "BEFORE (original face):"},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{before_image}"
                                },
                            },
                            {"type": "text", "text": "AFTER (simulated result):"},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{after_image}"
                                },
                            },
                        ],
                    }
                ],
            },
            timeout=120,
        )
        if not response.ok:
            try:
                payload = response.json()
            except ValueError:
                payload = {}
            error = payload.get("error", {}) if isinstance(payload, dict) else {}
            if isinstance(error, dict):
                message = error.get("message")
                code = error.get("code") or error.get("type")
            else:
                message, code = str(error) if error else None, None
            if not message:
                message = response.text.strip()
                if not message and payload:
                    message = f"Response body: {json.dumps(payload)}"
            if not message:
                content_type = response.headers.get("Content-Type", "unknown")
                message = f"Empty error response body (content-type: {content_type})."
            detail = f"OpenAI API error (HTTP {response.status_code})"
            if code:
                detail += f" [{code}]"
            request_id = response.headers.get("x-request-id")
            if request_id:
                detail += f" (request id: {request_id})"
            raise QualityJudgeError(f"{detail}: {message[:1000]}")
        try:
            payload = response.json()
            result = json.loads(payload["choices"][0]["message"]["content"])
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise ValueError("OpenAI returned an invalid quality-score response.") from exc
    else:
        raise ValueError(
            f"Unsupported LLM_PROVIDER '{provider}'. Choose 'ollama' or 'openai'."
        )

    if not isinstance(result, dict):
        raise ValueError("Vision model quality response must be a JSON object.")

    score_fields = (
        "score",
        "photorealism",
        "artifact_control",
        "identity_preservation",
    )
    for field in score_fields:
        value = result.get(field)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not np.isfinite(value)
            or not 1 <= value <= 10
        ):
            raise ValueError(
                f"Vision model response field '{field}' must be a number from 1 to 10."
            )
    if not isinstance(result.get("rubric_notes"), str):
        raise ValueError("Vision model response must include string rubric_notes.")

    return {field: result[field] for field in (*score_fields, "rubric_notes")}


def masked_rms(before_bgr, after_bgr, mask_gray, inside: bool) -> float:
    """RMS pixel difference restricted to inside (or outside) the mask.
    Outside-mask RMS should be exactly 0 for the inpainting simulator,
    because it pastes the original back everywhere outside the mask. A
    value above 0 means edits leaked past the mask (e.g. onto the mouth)."""
    # "outside" = pixels with mask value exactly 0 (never blended). The soft
    # feathered edge (values 1..127) is deliberately blended, so it counts
    # as neither inside nor outside.
    sel = (mask_gray > 127) if inside else (mask_gray == 0)
    if sel.sum() == 0:
        return float("nan")
    d = (before_bgr.astype(np.float32) - after_bgr.astype(np.float32)) ** 2
    return float(np.sqrt(d[sel].mean()))


def masked_mae(before_bgr, after_bgr, mask_gray, inside: bool) -> float:
    """Mean absolute pixel difference inside or outside the hard mask."""
    sel = (mask_gray > 127) if inside else (mask_gray == 0)
    if sel.sum() == 0:
        return float("nan")
    d = np.abs(before_bgr.astype(np.float32) - after_bgr.astype(np.float32))
    return float(d[sel].mean())


def mask_area_percent(mask_gray: np.ndarray) -> float:
    """Percentage of image pixels in the hard edit region."""
    if mask_gray.size == 0:
        return float("nan")
    return float(100 * np.count_nonzero(mask_gray > 127) / mask_gray.size)


def changed_pixel_percent_outside_mask(
    before_bgr: np.ndarray, after_bgr: np.ndarray, mask_gray: np.ndarray
) -> float:
    """Percentage of unmasked pixels changed in any color channel."""
    outside = mask_gray == 0
    if outside.sum() == 0:
        return float("nan")
    changed = np.any(before_bgr != after_bgr, axis=2)
    return float(100 * np.count_nonzero(changed & outside) / outside.sum())


def compute_all_metrics(before_bgr: np.ndarray, after_bgr: np.ndarray,
                        mask_gray: np.ndarray = None) -> dict:
    metrics = {}
    errors = {}
    calculations = [
        ("identity_score", lambda: identity_score_facenet(before_bgr, after_bgr)),
        ("ssim", lambda: ssim_score(before_bgr, after_bgr)),
        ("rms", lambda: rms_score(before_bgr, after_bgr)),
        ("mae", lambda: mae_score(before_bgr, after_bgr)),
        ("llm_quality", lambda: llm_quality_score(before_bgr, after_bgr)),
    ]
    if mask_gray is not None:
        calculations.extend([
            ("mask_area_percent", lambda: mask_area_percent(mask_gray)),
            (
                "rms_inside_mask",
                lambda: masked_rms(before_bgr, after_bgr, mask_gray, True),
            ),
            (
                "rms_outside_mask",
                lambda: masked_rms(before_bgr, after_bgr, mask_gray, False),
            ),
            (
                "mae_inside_mask",
                lambda: masked_mae(before_bgr, after_bgr, mask_gray, True),
            ),
            (
                "mae_outside_mask",
                lambda: masked_mae(before_bgr, after_bgr, mask_gray, False),
            ),
            (
                "changed_pixel_percent_outside_mask",
                lambda: changed_pixel_percent_outside_mask(
                    before_bgr, after_bgr, mask_gray
                ),
            ),
        ])

    for name, calculate in calculations:
        try:
            metrics[name] = calculate()
        except Exception as exc:
            errors[name] = f"{type(exc).__name__}: {exc}"

    metrics["metric_errors"] = errors
    return metrics