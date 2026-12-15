"""
nose_mask.py

Builds the inpainting mask automatically from the 468 face landmarks,
so no hand-drawn mask is needed.

Steps:
  1. Convex hull of nose landmarks (bridge, tip, nostril wings, sides).
  2. Dilate outward a little (fraction of nose width) so the model can
     blend the edges.
  3. Cut the mask off just below the base of the nose, so the upper lip
     and mouth are never touched (this was the Colab problem).
  4. Feather the edge with a Gaussian blur for a soft blend.

Returns a float mask in [0, 1] (1 = region the model may change).
"""

import numpy as np
import cv2

# Landmark indices from the standard 468-point face mesh topology.
NOSE_HULL_IDX = [
    168, 6, 197, 195, 5, 4, 1, 2,      # bridge down to base
    98, 327,                            # under-tip points
    129, 358, 48, 278, 64, 294,         # nostril wings
    49, 279, 209, 429, 219, 439,        # side of nose / ala sides
]
SUBNASALE_IDX = 2        # base of the nose
UPPER_LIP_IDX = 0        # top of the upper lip
BRIDGE_TOP_IDX = 168     # between the eyes
LEFT_ALA_IDX = 129
RIGHT_ALA_IDX = 358


def build_nose_mask(pts: np.ndarray, image_shape, dilate_frac: float = 0.18,
                    feather_frac: float = 0.10, mouth_margin: float = 0.35):
    """
    pts: (468+, 2) float array of landmark pixel coordinates.
    image_shape: (h, w) or (h, w, c).
    dilate_frac: grow the hull by this fraction of nose width.
    feather_frac: blur radius as a fraction of nose width.
    mouth_margin: fraction of the (nose base -> upper lip) distance the
                  mask may extend below the nose base. 0 = stop exactly
                  at the base; keep it well below 1 to stay off the lip.

    Returns (mask_float01 HxW, debug_dict).
    """
    h, w = image_shape[:2]
    hull_pts = pts[NOSE_HULL_IDX].astype(np.int32)
    hull = cv2.convexHull(hull_pts)

    nose_width = float(np.linalg.norm(pts[LEFT_ALA_IDX] - pts[RIGHT_ALA_IDX]))
    nose_width = max(nose_width, 8.0)

    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(mask, hull, 255)

    # Dilate (elliptical kernel, size from nose width).
    k = max(3, int(nose_width * dilate_frac) * 2 + 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    mask = cv2.dilate(mask, kernel)

    # Hard cutoff below the nose base so the mouth is excluded.
    base_y = float(pts[SUBNASALE_IDX][1])
    lip_y = float(pts[UPPER_LIP_IDX][1])
    gap = max(lip_y - base_y, 1.0)
    cutoff_y = int(round(base_y + gap * mouth_margin))
    mask[cutoff_y:, :] = 0

    # Also keep the mask from climbing above the bridge top.
    top_y = int(max(0, pts[BRIDGE_TOP_IDX][1] - nose_width * 0.1))
    mask[:top_y, :] = 0

    # Feather.
    f = max(3, int(nose_width * feather_frac) * 2 + 1)
    soft = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (f, f), 0)
    # Re-apply the hard mouth cutoff after blur so feathering can't leak.
    soft[cutoff_y:, :] = 0
    # Quantize to 8-bit steps so the mask we blend with and the mask we
    # save/report are exactly the same (alpha == 0 <=> saved pixel == 0).
    soft = np.rint(np.clip(soft, 0.0, 1.0) * 255.0) / 255.0

    debug = {
        "nose_width_px": round(nose_width, 1),
        "mouth_cutoff_y": cutoff_y,
        "mask_area_frac": round(float((soft > 0.5).mean()), 4),
    }
    return np.clip(soft, 0.0, 1.0), debug


def face_crop_box(pts: np.ndarray, image_shape, pad: float = 0.35):
    """Square crop box around the face (x0, y0, x1, y1), clipped to image."""
    h, w = image_shape[:2]
    xs, ys = pts[:, 0], pts[:, 1]
    cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    side = max(xs.max() - xs.min(), ys.max() - ys.min()) * (1 + pad)
    x0 = int(max(0, cx - side / 2))
    y0 = int(max(0, cy - side / 2))
    x1 = int(min(w, cx + side / 2))
    y1 = int(min(h, cy + side / 2))
    return x0, y0, x1, y1
