# Fit&Flow

An RGB-only exercise coaching research prototype using a fine-tuned Qwen3.5-4B
front VLM, an exercise/phase-conditioned denoising autoencoder, and a back LLM.

The app supports an uploaded video and a browser webcam. Its main display shows
only **Exercise** and **Coaching**, with `...` while fresh feedback is unavailable.

## Demo Video

Recorded demonstration of Fit&Flow exercise recognition and coaching.



https://github.com/user-attachments/assets/a2a544c1-9140-4172-974c-789ef045a98a



https://github.com/user-attachments/assets/2607e500-6336-407f-a57e-dc6e026225b2



## Model release

- Public model bundle: [crystalseok/fit-and-flow](https://huggingface.co/crystalseok/fit-and-flow)
- Frozen bundle commit: `c54cf533d4c61dc2d2e33fce9d48c653d168d5b3`
- Base model: `Qwen/Qwen3.5-4B`
- Deployment base revision: `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`
- The bundle supplies the exact LoRA adapter, processor, prompt/ID maps,
  conditional DAE, normal-feature scaler, and normal-validation P90 thresholds.

The base revision is a saved **deployment** record; the training-time base
revision has not been independently established. Weights are downloaded from
Hugging Face and are intentionally excluded from this Git repository.

## Requirements

- Python 3.10+ on a CUDA-compatible Linux environment is the intended GPU target.
- An NVIDIA GPU is required for the live VLM app. A100 is the user's working demo
  environment; a GPU with at least 24 GB VRAM is a starting recommendation for the
  two 4-bit Qwen instances, not a tested minimum or a latency guarantee.
- CPU-only bundle validation is available without loading Qwen base weights.
- `transformers==5.22.1` and `gradio==6.32.0` are pinned. Install a PyTorch/CUDA
  build compatible with your GPU/driver before installing the remaining requirements.
- Internet is needed for the first model downloads. `--share` also needs network
  access for the temporary HTTPS page. Do not describe that mode as air-gapped.

## Install and run

From the project directory:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_models.py
python scripts/validate_bundle.py
python app.py
```

Open the local URL printed by Gradio. For a remote GPU or Colab, use:

```bash
python app.py --share
```

The temporary HTTPS share page is password-protected. The generated login is
printed in the runtime console; alternatively set `FITFLOW_PASSWORD` in the
runtime environment. Never put a real password or Hugging Face token into Git.

`notebooks/colab_demo.ipynb` starts the same app. It asks for your public GitHub
repository URL and does not require Google Drive mounting. Open the HTTPS URL in
a separate browser tab for webcam permission. Keep that tab in the foreground.

For an existing model bundle:

```bash
python app.py --bundle-dir /path/to/model-bundle --share
```

## Input controls

**Video:** upload a file, then choose **Start uploaded video**. The browser plays
the video at its original FPS and 1× speed. The backend receives the playback
clock and decodes six real frames from the preceding second. Pause/seek/resume
invalidates old work. Browser/server synchronization has network delay; this is
not frame-exact synchronization.

**Webcam:** choose **Arm webcam**, start the camera, and allow browser permission.
The browser retains a six-frame RGB ring captured at approximately 5 Hz and
sends timestamps with it. Duplicate frames are ignored. Each inference request
uses one complete six-frame batch. Long capture gaps are rejected rather than
represented as a fresh one-second observation. Background-tab timer throttling
can reduce capture cadence.

Only one browser session owns the GPU engine at a time. Stop the current source
before switching sessions. This is a single-user research demo, not a production
multi-tenant service.

## Asynchronous pipeline and feature reuse

1. Browser capture/video decoding continues independently of VLM generation.
2. Each pending mailbox holds only the latest item. In-flight GPU calls finish;
   superseded pending windows are overwritten. Not every source window is inferred.
3. The original six-phase training prompt produces exercise and six phase IDs.
   The detector uses the predicted exercise and the final frame's phase.
4. A temporary forward hook captures **the last prompt-token hidden state in the
   same `generate()` prefill**. Exactly one capture is required. The hook is removed
   in `finally`; there is no independent VLM feature-extraction forward.
5. That captured 2560-dimensional vector is converted through FP16, standardized
   with the saved normal-training scaler, clipped to `[-10,10]`, and passed to DAE.
6. DAE uses exercise/phase one-hot conditions and a 256-dimensional hidden layer /
   32-dimensional latent. Reconstruction MSE is compared with the saved threshold.
   Deviation means strictly `score > threshold`. Unsupported conditions follow the
   saved unknown-condition routing.
7. A separate Qwen+LoRA instance generates short positive text for predicted-normal
   movement. Its adapter is disabled for the deviation coaching prompt. The coach
   receives structured predictions, not RGB; it does not localize an observed fault.

The normal message has a simple phase-based fallback when generation has an invalid
format. Lat-pulldown has short phase-specific fallback guidance when coaching JSON
is invalid. These fallbacks are selected from live predictions, not saved per-video
responses. Other exercises may have empty coaching after invalid generation.

## Feedback freshness and latency

The default input-to-feedback age budget is **20 seconds**, with short coaching
requested to fit within it. Old-source, over-budget, exercise/status-mismatched
outputs are discarded. Deviation coaching is also discarded when its target phase
has changed. Increasing the budget does not make inference faster; lowering it can
cause more omissions. `--max-result-age` changes the demo policy, not DAE calibration.

The collapsed diagnostics show completed VLM/DAE calls, overwritten input windows,
prefill-feature reuse, feedback generation time, and age/phase/route/empty rejection
counters. A busy worker with zero fresh messages is not evidence of missing input.

For a severely slow patch-embedding Conv3D, an opt-in workaround is available:

```bash
python app.py --linear-patch-embed --share
```

It calculates the same single-patch affine projection with flattened weights and
checks a small CPU numerical equivalence example. Floating-point differences are
possible. It is off by default, and is not a promise of full-model equivalence or
real-time performance. Compare actual output and latency before reporting results.

## Validation and scope

```bash
python -m unittest discover -s tests -v
```

The included checks cover mailbox overwrite/source invalidation, complete webcam
and video batches, prefill reuse/control flow, strict threshold comparison, and
Gradio component wiring. Mocks isolate GPU/model downloads in unit tests.

The model owner has run CPU processor/DAE structural checks on the public bundle.
The refactored application has not been end-to-end GPU-tested by this packaging
workflow. Tests of mocked data do not establish accuracy or hardware latency.
Historical benchmark numbers should not be attributed to this live policy without
rerunning the corresponding evaluation. Training and full benchmark evaluation
scripts are not included in this inference-code release.

## Files and data

`app.py` is the entry point. `fitflow/models.py` owns the VLM/DAE/coach, `engine.py`
owns asynchronous workers, `ui.py` owns browser input and display, and `bundle.py`
pins and validates artifacts. Session traces are saved only when the export button
is used, to `--log-dir` (a temporary directory by default). Webcam frames stay in
bounded in-memory buffers and are not written to a dataset by this app.

Raw training videos, private Drive paths, annotation cohorts, credentials, cached
hidden states, and uploaded media are not distributed in this repository. Predictions
can be affected by camera viewpoint, lighting, occlusion, and domain shift.

## License

A project source-code license has not yet been selected for this package. Add the
license chosen by the rights holder before describing the code as open source.
The base model and dependencies have their own terms; see their upstream projects.
