"""
rhino_simulator.py

A PLACEHOLDER rhinoplasty simulator, built because the real Faciefy Tier A
simulator code was not yet accessible. This is NOT the production model.
It exists to validate the benchmark pipeline end-to-end so results and
tooling can be reused the moment real repo access is granted (see
api/app.py — swap the call in `run_simulation` for the real one).

Approach:
  1. Detect 468 facial landmarks with mediapipe FaceMesh.
  2. Pick out the nose sub-region landmarks (bridge, tip, ala/nostrils).
  3. Build a "before" and "after" set of control points, where "after"
     nudges the nose points inward/upward according to simple, named
     parameters (bridge narrowing, tip reduction, dorsal hump smoothing).
  4. Use OpenCV's thin-plate-spline (TPS) shape transformer to warp the
     whole image smoothly from the before-points to the after-points,
     so the warp blends into the surrounding face instead of leaving a
     hard edge.

Everything outside the nose region has near-identity control points, so
the rest of the face — and therefore identity — is meant to stay stable.
That's the property the FaceNet identity-score metric is checking.
"""

from dataclasses import dataclass
import numpy as np
import cv2
import mediapipe as mp

from nose_mask import build_nose_mask

_mp_face_mesh = mp.solutions.face_mesh

# mediapipe FaceMesh landmark indices relevant to the nose.
# (Indices are fixed by the mediapipe topology, not tunable.)
NOSE_BRIDGE = [6, 197, 195, 5, 4]        # top of nose down to tip area
NOSE_TIP = [1, 2, 98, 327]               # tip and just above nostrils
NOSE_ALA_LEFT = [129, 209, 49]           # left nostril wing
NOSE_ALA_RIGHT = [358, 429, 279]         # right nostril wing
FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
             397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
             172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]


@dataclass
class RhinoplastyParams:
    """Named, clinically-flavored knobs. Values are fractions (0 = no
    change). These are simulator inputs, not measurements — a real
    model would derive comparable deltas from a surgical plan."""
    bridge_narrow: float = 0.15      # narrow the nasal bridge width
    tip_refine: float = 0.15         # reduce/refine the tip projection
    dorsal_hump_reduce: float = 0.10 # smooth a bridge hump (flattens profile)
    tip_rotate_up: float = 0.05      # slight upward tip rotation


class RhinoplastySimulator:
    def __init__(self):
        self._mesh = _mp_face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
        )

    def close(self):
        self._mesh.close()

    def _landmarks(self, image_bgr: np.ndarray):
        h, w = image_bgr.shape[:2]
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        result = self._mesh.process(rgb)
        if not result.multi_face_landmarks:
            return None
        lm = result.multi_face_landmarks[0].landmark
        pts = np.array([[p.x * w, p.y * h] for p in lm], dtype=np.float32)
        return pts

    def _build_control_points(self, pts: np.ndarray, params: RhinoplastyParams):
        """Return (source_points, target_points) for the TPS warp.

        Source = anchor points sampled around the whole face (so the
        transform is well-conditioned) plus the nose landmarks.
        Target = same points, except nose points are displaced toward
        the face midline / upward, scaled by the params.
        """
        nose_idx = NOSE_BRIDGE + NOSE_TIP + NOSE_ALA_LEFT + NOSE_ALA_RIGHT
        anchor_idx = FACE_OVAL  # outer face boundary stays fixed -> anchors the warp

        src_pts = []
        dst_pts = []

        # Anchors: identity mapping (pin the face outline so the warp
        # doesn't distort cheeks/jaw/eyes).
        for i in anchor_idx:
            p = pts[i]
            src_pts.append(p)
            dst_pts.append(p)

        # Nose center line (midpoint of left/right ala) used as the
        # reference for "narrowing toward the midline".
        left_ala = pts[NOSE_ALA_LEFT].mean(axis=0)
        right_ala = pts[NOSE_ALA_RIGHT].mean(axis=0)
        midline_x = (left_ala[0] + right_ala[0]) / 2.0
        nose_top = pts[NOSE_BRIDGE[0]]
        nose_bottom = pts[NOSE_TIP[0]]
        nose_height = np.linalg.norm(nose_bottom - nose_top) + 1e-6

        for i in nose_idx:
            p = pts[i].copy()
            src_pts.append(p)

            d = p.copy()

            # Bridge narrowing: pull points horizontally toward the midline.
            d[0] = d[0] + (midline_x - d[0]) * params.bridge_narrow

            # Tip refine: for tip/ala points, pull inward + slightly up.
            if i in (NOSE_TIP + NOSE_ALA_LEFT + NOSE_ALA_RIGHT):
                d[0] = d[0] + (midline_x - d[0]) * params.tip_refine
                d[1] = d[1] - nose_height * params.tip_rotate_up

            # Dorsal hump reduction: for mid-bridge points, pull slightly
            # backward in the vertical (y) sense to flatten the profile.
            if i in NOSE_BRIDGE:
                d[1] = d[1] - nose_height * params.dorsal_hump_reduce * 0.3

            dst_pts.append(d)

        return (np.array(src_pts, dtype=np.float32),
                np.array(dst_pts, dtype=np.float32))

    def simulate(self, image_bgr: np.ndarray, params: RhinoplastyParams = None):
        """Run the nose warp. Returns (output_image_bgr, meta_dict) or
        (None, meta_dict) if no face / nose could be located."""
        if params is None:
            params = RhinoplastyParams()

        pts = self._landmarks(image_bgr)
        if pts is None:
            return None, {"status": "error", "reason": "no_face_detected"}

        src, dst = self._build_control_points(pts, params)

        tps = cv2.createThinPlateSplineShapeTransformer()
        src_shape = src.reshape(1, -1, 2)
        dst_shape = dst.reshape(1, -1, 2)
        matches = [cv2.DMatch(i, i, 0) for i in range(len(src))]
        # NOTE: TPS estimateTransformation maps target_shape -> source_shape
        # internally when warping with warpImage; we estimate dst->src so
        # that pixels are pulled from source into their new destination.
        tps.estimateTransformation(dst_shape, src_shape, matches)

        h, w = image_bgr.shape[:2]
        warped = tps.warpImage(image_bgr, borderMode=cv2.BORDER_REPLICATE)
        if warped.shape[:2] != (h, w):
            warped = cv2.resize(warped, (w, h))

        mask, mask_meta = build_nose_mask(pts, image_bgr.shape)
        return warped, {
            "status": "ok",
            "params": params.__dict__,
            "mask": mask_meta,
            "_mask": np.rint(mask * 255).astype(np.uint8),
        }
