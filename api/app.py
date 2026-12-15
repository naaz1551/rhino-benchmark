import sys
import os
import base64
import time

import numpy as np
import cv2
from flask import Flask, request, jsonify, render_template_string

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "simulator"))

from rhino_simulator import RhinoplastySimulator, RhinoplastyParams


app = Flask(__name__)

_simulator = RhinoplastySimulator()

# Registry: simulator name -> factory. Factories run on first use, so the
# heavy inpainting model (torch/diffusers, ~4 GB) loads only if requested.
_instances = {}


def _make_inpaint():
    from inpaint_simulator import InpaintRhinoSimulator  # lazy import
    return InpaintRhinoSimulator(landmark_sim=_simulator)


SIMULATOR_FACTORIES = {
    "tier_a_rhino_v0": lambda: _simulator,           # landmark warp
    "tier_a_rhino_inpaint_v0": _make_inpaint,        # AI inpainting
}


def get_simulator(name):
    if name not in _instances:
        _instances[name] = SIMULATOR_FACTORIES[name]()
    return _instances[name]


# -----------------------------
# Image helper functions
# -----------------------------

def _decode_image(b64_str: str) -> np.ndarray:
    data = base64.b64decode(b64_str)
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return img


def _encode_image(img: np.ndarray, png: bool = False) -> str:
    # PNG is lossless; JPEG is smaller but adds compression noise.
    ok, buf = cv2.imencode(".png" if png else ".jpg", img)

    if not ok:
        raise ValueError("failed to encode result image")

    return base64.b64encode(buf.tobytes()).decode("ascii")


# -----------------------------
# Home page
# -----------------------------

@app.route("/", methods=["GET"])
def home():

    return render_template_string("""
<!DOCTYPE html>

<html>

<head>

    <title>Rhinoplasty Simulator</title>

    <style>

        body {
            font-family: Arial, sans-serif;
            background: #f4f6f8;
            text-align: center;
            margin: 0;
            padding: 40px;
        }

        .container {
            max-width: 1000px;
            margin: auto;
            background: white;
            padding: 30px;
            border-radius: 15px;
            box-shadow: 0 4px 15px rgba(0,0,0,0.1);
        }

        h1 {
            margin-bottom: 10px;
        }

        .subtitle {
            color: #666;
            margin-bottom: 30px;
        }

        input[type="file"] {
            margin: 20px;
        }

        button {
            padding: 12px 25px;
            font-size: 16px;
            border: none;
            border-radius: 8px;
            cursor: pointer;
            background: #2563eb;
            color: white;
        }

        button:hover {
            background: #1d4ed8;
        }

        #status {
            margin: 20px;
            font-weight: bold;
        }

        .images {
            display: flex;
            justify-content: center;
            gap: 30px;
            margin-top: 30px;
            flex-wrap: wrap;
        }

        .image-box {
            width: min(400px, 100%);
        }

        .image-box h2 {
            font-size: 20px;
        }

        img {
            max-width: 100%;
            max-height: 500px;
            border-radius: 10px;
            border: 1px solid #ddd;
        }

        .parameters {
            display: flex;
            justify-content: center;
            flex-wrap: wrap;
            gap: 12px;
            margin: 20px 0;
        }

        .parameters label {
            display: grid;
            gap: 5px;
            text-align: left;
            font-size: 14px;
        }

        .parameters input {
            width: 110px;
            padding: 8px;
        }

        .expected-option {
            display: block;
            margin: 16px;
        }

        .disclaimer {
            color: #666;
            font-size: 13px;
        }

    </style>

</head>


<body>

<div class="container">

    <h1>Rhinoplasty Simulator</h1>

    <p class="subtitle">
        Local AI rhinoplasty preview. This is a visual simulation, not a medical prediction.
    </p>


    <div>

        <input
            type="file"
            id="imageInput"
            accept="image/*"
        >

    </div>


    <div>
        <select id="simSelect" style="padding:8px; margin-bottom:15px;">
            <option value="tier_a_rhino_v0" selected>Fast geometric preview (low memory)</option>
            <option value="tier_a_rhino_inpaint_v0">Local AI inpainting (high memory; first run downloads model)</option>
        </select>
    </div>

    <p class="subtitle">
        AI mode runs locally and edits only the detected nose region. It requires
        several GB of free system RAM and a compatible Stable Diffusion model.
    </p>

    <h3>Surgeon-set parameters</h3>
    <div class="parameters">
        <label>Bridge narrowing
            <input id="bridgeNarrow" type="number" min="0" max="1" step="0.01" value="0.15">
        </label>
        <label>Tip refinement
            <input id="tipRefine" type="number" min="0" max="1" step="0.01" value="0.15">
        </label>
        <label>Dorsal hump reduction
            <input id="dorsalHumpReduce" type="number" min="0" max="1" step="0.01" value="0.10">
        </label>
        <label>Tip rotation up
            <input id="tipRotateUp" type="number" min="0" max="1" step="0.01" value="0.05">
        </label>
    </div>

    <label class="expected-option">
        <input id="generateExpected" type="checkbox">
        Also generate an AI expected-result preview (uses extra RAM and may take several minutes)
    </label>
    <p class="disclaimer">
        The AI preview uses the original photo and the same parameters. It is a generated visual reference,
        not clinical ground truth or a medical prediction.
    </p>

    <button id="runButton" onclick="runSimulation()">
        Run Simulation
    </button>


    <div id="status"></div>


    <div class="images">

        <div class="image-box">

            <h2>Before</h2>

            <img
                id="beforeImage"
                style="display:none;"
            >

        </div>


        <div class="image-box">

            <h2>Simulated result</h2>

            <img
                id="afterImage"
                style="display:none;"
            >

        </div>

        <div class="image-box" id="expectedBox" style="display:none;">

            <h2>AI expected-result preview</h2>

            <img
                id="expectedImage"
                style="display:none;"
            >

        </div>

    </div>

</div>


<script>

async function runSimulation() {

    const fileInput = document.getElementById("imageInput");

    const status = document.getElementById("status");

    const beforeImage = document.getElementById("beforeImage");

    const afterImage = document.getElementById("afterImage");

    const expectedImage = document.getElementById("expectedImage");
    const expectedBox = document.getElementById("expectedBox");
    const runButton = document.getElementById("runButton");

    if (!fileInput.files.length) {

        status.innerText = "Please select an image first.";

        return;

    }


    const file = fileInput.files[0];
    const parameterInputs = {
        bridge_narrow: document.getElementById("bridgeNarrow"),
        tip_refine: document.getElementById("tipRefine"),
        dorsal_hump_reduce: document.getElementById("dorsalHumpReduce"),
        tip_rotate_up: document.getElementById("tipRotateUp")
    };
    const params = {};
    for (const [name, input] of Object.entries(parameterInputs)) {
        if (!input.checkValidity()) {
            input.reportValidity();
            return;
        }
        params[name] = Number(input.value);
    }

    const generateExpected = document.getElementById("generateExpected").checked;

    runButton.disabled = true;
    afterImage.style.display = "none";
    expectedImage.style.display = "none";
    expectedBox.style.display = generateExpected ? "block" : "none";
    // Show selected image

    beforeImage.src = URL.createObjectURL(file);

    beforeImage.style.display = "block";


    const simulator = document.getElementById("simSelect").value;
    status.innerText = simulator === "tier_a_rhino_inpaint_v0"
        ? "Running local AI inpainting. It uses substantial RAM; first run may download the model and take several minutes..."
        : "Running geometric rhinoplasty preview...";
    if (generateExpected) {
        status.innerText += " An additional AI expected-result preview will run afterward.";
    }


    // Convert image to Base64

    const reader = new FileReader();


    reader.onload = async function() {

        const base64Image = reader.result.split(",")[1];

        let simulationCompleted = false;

        try {

            const response = await fetch(
                "/api/simulate/run",
                {
                    method: "POST",

                    headers: {
                        "Content-Type": "application/json"
                    },

                    body: JSON.stringify({

                        image_base64: base64Image,

                        simulator: simulator,
                        params: params

                    })

                }
            );


            const responseText = await response.text();
            let data;
            try {
                data = JSON.parse(responseText);
            } catch {
                throw new Error(
                    `Simulator returned HTTP ${response.status} with an invalid response. ` +
                    "Check the API server terminal."
                );
            }


            if (data.status !== "ok") {

                status.innerText =
                    `Simulation failed (HTTP ${response.status}): ` +
                    (data.reason || "Unknown error");

                return;

            }


            // Display output image

            afterImage.src =
                "data:image/png;base64," +
                data.image_base64;

            afterImage.style.display = "block";

            simulationCompleted = true;
            status.innerText = "Simulation completed successfully.";

            console.log("Simulation metadata:", data.meta);

            if (generateExpected) {
                status.innerText =
                    "Simulation complete. Generating the AI expected-result preview; this may take several minutes...";
                const expectedResponse = await fetch("/api/expected/run", {
                    method: "POST",
                    headers: {"Content-Type": "application/json"},
                    body: JSON.stringify({
                        image_base64: base64Image,
                        params: params
                    })
                });
                const expectedText = await expectedResponse.text();
                let expectedData;
                try {
                    expectedData = JSON.parse(expectedText);
                } catch {
                    throw new Error(
                        `AI expected-image service returned HTTP ${expectedResponse.status} with an invalid response.`
                    );
                }
                if (!expectedResponse.ok || expectedData.status !== "ok") {
                    throw new Error(
                        expectedData.reason || `AI expected-image service returned HTTP ${expectedResponse.status}.`
                    );
                }
                expectedImage.src = "data:image/png;base64," + expectedData.image_base64;
                expectedImage.style.display = "block";
                status.innerText =
                    "Simulation and AI expected-result preview completed. The AI image is a visual reference, not ground truth.";
            }

        }


        catch (error) {

            console.error(error);

            status.innerText = simulationCompleted
                ? `Simulation succeeded, but the AI expected preview failed: ${error.message}`
                : `Could not complete the simulator request: ${error.message}. ` +
                  "Check that the API server is still running in its PowerShell window.";

        } finally {
            runButton.disabled = false;
        }

    };

    reader.onerror = function() {
        status.innerText = "Could not read the selected image.";
        runButton.disabled = false;
    };


    reader.readAsDataURL(file);

}

</script>


</body>

</html>
""")


# -----------------------------
# Simulation API
# -----------------------------

@app.route("/api/simulate/run", methods=["POST"])
def run_simulation():

    payload = request.get_json(force=True, silent=True)

    if not payload or "image_base64" not in payload:

        return jsonify({
            "status": "error",
            "reason": "missing image_base64"
        }), 400


    sim_name = payload.get(
        "simulator",
        "tier_a_rhino_v0"
    )


    if sim_name not in SIMULATOR_FACTORIES:

        return jsonify({
            "status": "error",
            "reason": f"unknown simulator '{sim_name}'"
        }), 400


    try:

        img = _decode_image(
            payload["image_base64"]
        )

    except Exception as e:

        return jsonify({
            "status": "error",
            "reason": f"bad image: {e}"
        }), 400


    if img is None:

        return jsonify({
            "status": "error",
            "reason": "could not decode image"
        }), 400


    params_dict = payload.get("params", {})


    params = (
        RhinoplastyParams(**params_dict)
        if params_dict
        else RhinoplastyParams()
    )


    # Optional extra settings for the inpainting backend, e.g.
    # {"seed": 7, "strength": 0.45, "steps": 30, "use_warp_guidance": true}
    extra = payload.get("inpaint", {}) if "inpaint" in sim_name else {}

    t0 = time.time()

    try:
        sim = get_simulator(sim_name)
        out_img, meta = sim.simulate(img, params, **extra)
    except Exception as e:  # model missing, out of memory, bad kwargs, ...
        return jsonify({
            "status": "error",
            "simulator": sim_name,
            "reason": f"{type(e).__name__}: {e}"
        }), 500

    elapsed_ms = round((time.time() - t0) * 1000, 1)
    mask_arr = meta.pop("_mask", None)

    if out_img is None:

        return jsonify({

            "status": "error",

            "simulator": sim_name,

            "reason": meta.get(
                "reason",
                "simulation_failed"
            ),

            "elapsed_ms": elapsed_ms

        }), 422


    resp = {
        "status": "ok",
        "simulator": sim_name,
        # Lossless PNG: JPEG re-compression would add noise that gets
        # counted as "edit" by SSIM/RMS and would hide mask leaks.
        "image_base64": _encode_image(out_img, png=True),
        "meta": {
            **meta,
            "elapsed_ms": elapsed_ms
        }
    }

    if mask_arr is not None:
        resp["mask_base64"] = _encode_image(
            cv2.cvtColor(mask_arr, cv2.COLOR_GRAY2BGR), png=True
        )

    return jsonify(resp)


@app.route("/api/expected/run", methods=["POST"])
def run_expected_preview():
    payload = request.get_json(force=True, silent=True)
    if not payload or "image_base64" not in payload:
        return jsonify({"status": "error", "reason": "missing image_base64"}), 400

    try:
        img = _decode_image(payload["image_base64"])
    except Exception as exc:
        return jsonify({"status": "error", "reason": f"bad image: {exc}"}), 400
    if img is None:
        return jsonify({"status": "error", "reason": "could not decode image"}), 400

    params_dict = payload.get("params", {})
    if not isinstance(params_dict, dict):
        return jsonify({"status": "error", "reason": "params must be a JSON object"}), 400
    try:
        params = RhinoplastyParams(**params_dict) if params_dict else RhinoplastyParams()
    except (TypeError, ValueError) as exc:
        return jsonify({"status": "error", "reason": f"invalid parameters: {exc}"}), 400

    try:
        preview, meta = get_simulator("tier_a_rhino_inpaint_v0").simulate(img, params)
    except Exception as exc:
        return jsonify({
            "status": "error",
            "reason": f"{type(exc).__name__}: {exc}",
        }), 500
    if preview is None:
        return jsonify({
            "status": "error",
            "reason": meta.get("reason", "AI expected preview failed"),
        }), 422

    return jsonify({
        "status": "ok",
        "image_base64": _encode_image(preview, png=True),
        "meta": {key: value for key, value in meta.items() if key != "_mask"},
    })


# -----------------------------
# Health check
# -----------------------------

@app.route("/health", methods=["GET"])
def health():

    return jsonify({
        "status": "ok"
    })


# -----------------------------
# Start server
# -----------------------------

if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=5000,
        debug=False
    )