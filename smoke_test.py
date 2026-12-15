"""
smoke_test.py — RUN THIS FIRST, before the full benchmark.

The landmark-detection code in simulator/rhino_simulator.py could not
be runtime-tested in the environment that generated this project
(its mediapipe install was a stripped build with no face_mesh module).
A normal `pip install mediapipe` should include it, but verify here
on one real photo before trusting the pipeline on a whole dataset.

Usage:
    python smoke_test.py path/to/one/face/photo.jpg
"""

import sys
import os
import cv2

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "simulator"))
from rhino_simulator import RhinoplastySimulator, RhinoplastyParams  # noqa: E402


def main():
    if len(sys.argv) != 2:
        print("Usage: python smoke_test.py path/to/photo.jpg")
        sys.exit(1)

    path = sys.argv[1]
    img = cv2.imread(path)
    if img is None:
        print(f"Could not read image at {path}")
        sys.exit(1)

    print(f"Loaded {path}, shape={img.shape}")
    print("Initializing mediapipe FaceMesh...")

    try:
        sim = RhinoplastySimulator()
    except Exception as e:
        print(f"FAILED to initialize simulator: {e}")
        print("If this mentions 'solutions' or 'face_mesh', your mediapipe "
              "install may be incomplete. Try: pip install --force-reinstall mediapipe")
        sys.exit(1)

    print("Running landmark detection + nose warp...")
    out_img, meta = sim.simulate(img, RhinoplastyParams())
    sim.close()

    if out_img is None:
        print(f"No face detected: {meta}")
        print("Try a clearer, front-facing, well-lit photo.")
        sys.exit(1)

    out_path = "smoke_test_output.jpg"
    cv2.imwrite(out_path, out_img)
    print(f"SUCCESS. Meta: {meta}")
    print(f"Wrote warped result to {out_path} — open it and check the nose "
          f"region changed while the rest of the face looks stable.")
    print("If the warp looks broken (face distorted, weird artifacts far "
          "from the nose), the landmark index lists at the top of "
          "rhino_simulator.py may need adjusting — print `pts` shape and "
          "sanity-check indices against mediapipe's face mesh map.")


if __name__ == "__main__":
    main()
