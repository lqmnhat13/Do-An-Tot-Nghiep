# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Offline assistive app for visually impaired users, running locally on macOS Apple Silicon (target: M1, 16 GB). A camera feeds continuous obstacle detection + metric depth estimation that drive Vietnamese audio warnings; OCR, VQA and banknote recognition run only on user request. Docs, comments, config comments and all user-facing/spoken strings are in Vietnamese — keep new ones in Vietnamese. `AGENTS.md` holds the binding project rules (summarized below); `CLI.md` documents every script's flags; `README.md` explains behavior and safety limits.

## Commands

Environment: Conda env `ai-macbook` (Python 3.10). `mlx-vlm` is installed separately (`python -m pip install mlx-vlm`), not in `requirements.txt`. scipy must stay < 1.15 on Python 3.10: the 1.15.x wheels fail to load on macOS 27 (dyld `__thread_bss`), which silently breaks EasyOCR and `mlx_vlm` imports.

```bash
# Full test suite (the verification command from AGENTS.md)
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=. \
  /opt/anaconda3/envs/ai-macbook/bin/python -m unittest discover -s tests -p "test_*.py" -v

# Single file / single test (unittest, run from repo root with PYTHONPATH=.)
# (tests/ is not a package: run from inside tests/ with PYTHONPATH=..)
cd tests && PYTHONPATH=.. python -m unittest test_fusion -v
cd tests && PYTHONPATH=.. python -m unittest test_fusion.TestFusion.test_synchronizer_stale_depth -v

# Lint as CI does (only E9,F63,F7,F82 fail the build)
flake8 . --count --select=E9,F63,F7,F82 --show-source --statistics

# Run the app (webcam 0 | video path | dummy); keys: Space=OCR, Q=VQA by voice (Q again stops listening), M=banknote denomination, C=back to warning mode, S=stop speech, Esc=quit
python app.py --source 0
python app.py --source dummy --no-gui --duration 5   # smoke test, no camera

# Pipeline smoke/eval used in CI
python scripts/evaluate_video.py --video dummy --duration 2.0 --device cpu --out evaluation/results/ci_eval_report.json

# Model preparation (needs network; do NOT set offline env vars for these)
python scripts/download_models.py
python scripts/download_models.py --mlx-vlm
python scripts/inspect_environment.py
python scripts/calibrate_depth.py --distance 1.0      # fit depth.metric_scale for the real camera

# Real-data benchmarks (datasets ~4.6 GB outside the repo; see evaluation/REAL_DATA_EVALUATION.md)
bash evaluation/benchmarks/setup_data.sh /path/to/workdir
# Review follow-ups (SSRC 444): 95% CIs from existing results, end-to-end recall + ablation on NYU labeled,
# real acoustic latency (self-test first), energy, guardrail held-out sets, second-rater kappa, user study
python evaluation/benchmarks/add_confidence_intervals.py evaluation/results/real_data/2026-11-09
PYTHONPATH=$W/pyfix python evaluation/benchmarks/eval_warning_nyu_labeled.py --mat $W/data/nyu_labeled/nyu_depth_v2_labeled.mat --splits $W/data/nyu_labeled/splits.mat
python scripts/do_tre_am_thanh.py --tu-kiem 10 && python scripts/do_tre_am_thanh.py --lan 30
python scripts/do_nang_luong.py --phut 30
python evaluation/benchmarks/eval_guardrail_cases.py --cases evaluation/benchmarks/guardrail_heldout_2026-12_C.json
python evaluation/benchmarks/cham_doc_lap.py tao-phieu|kappa ...   # docs/thu_nghiem_nguoi_dung/ for the user study
```

Reviewer responses and paper-side fixes live in `docs/phan_bien/`.

Runtime is offline by default: `src/runtime/model_loading.py` treats `SECOND_EYE_OFFLINE` as `1` unless set otherwise, so every Hugging Face `from_pretrained` call must go through `pretrained_kwargs()` (→ `local_files_only` and `cache_dir=models/weights/huggingface`; EasyOCR uses `models/weights/easyocr`, so every model lives under `models/weights/`). Only download scripts call `enable_model_downloads()`.

CI (`.github/workflows/cicd.yml`) runs on Ubuntu with CPU torch, so tests must not require MPS, MLX, Apple Vision, a camera, or the `say` command — those are mocked/skipped in tests.

## Architecture

`app.py` loads the three YAML files in `configs/` (`app_config.yaml`, `model_config.yaml`, `fusion_rules.yaml`), builds every component, and hands them to `SystemCoordinator` (`src/runtime/system_coordinator.py`), which is the heart of the runtime. `AppRunner` (`src/ui/app_runner.py`) owns the OpenCV window/key loop and draws via `HUDRenderer`.

**Threads and data flow** (all owned by `SystemCoordinator` unless noted):
- `CameraManager` thread produces immutable `FramePacket`s and fans them out to two independent `BoundedBuffer`s with **drop-oldest** semantics (one for detection, one for depth), so slow consumers never queue stale frames.
- `DepthWorker` (~8 Hz, deliberately throttled to leave GPU time for detection): Depth Anything V2 Metric-Indoor → `DepthMap` (meters × `depth.metric_scale`) → `Synchronizer.register_depth`. `src/depth/factory.py` builds the estimator and `ROIExtractor` from config; `app.py`, `scripts/evaluate_video.py` and the benchmarks all use it, so wire new depth options there.
- `DetectionWorker`: YOLOv8s (falls back to the Git-tracked `yolov8n.pt` when missing) → ByteTrack → `Synchronizer.synchronize` (pairs detection with depth, checks skew/age limits from `fusion_rules.yaml → synchronizer`, sets `DataQuality`) → `RiskFSM.update` → `_post_safety_alert` → `AlertAggregator` → `AudioCoordinator`.
- On-demand thread (one at a time, guarded by a token so cancelled/superseded tasks can't publish results): OCR (`src/ocr/`, Apple Vision with EasyOCR fallback on load *or* read failure; the quality gate only hard-rejects too-small images, flagged blurry/dark/glare images are still read with a stricter confidence and the guidance message is returned only if nothing is read) or VQA (`src/vqa/`, backend chosen by `create_vqa_backend`: `mlx_vlm` default, `legacy_caption` BLIP+MarianMT, `disabled`). VQA is lazy-loaded and falls back to detection context; `src/vqa/safety.py` refuses movement/hazard questions by intent (regex) before the model and rejects answers claiming the path is safe. Its layer 4 (`_mobility_intent`) handles no-diacritic text (phrase lists only, since folded single words collide: va=và, can=cần) and English; evaluate on `evaluation/benchmarks/guardrail_heldout_2026-12*.json` — set C is locked (never tune rules on it; write a new held-out set instead).
- Money (key M, `MONEY` mode): `src/currency/currency_service.py` reads the note through the same `OCRService` (shared Vision subprocess, cancel, EasyOCR fallback) and maps OCR text to one of the 9 circulating VND denominations by rules (diacritics folded; isolated numbers only; "VIỆT NAM"/"NGÂN HÀNG" stripped before word matching; numbers need banknote context, small ones twice). It answers only on consistent evidence, else `UNCLEAR_TEXT`/`MIXED_TEXT`; never claims genuine/counterfeit. Key M reads up to 4 frames (`recognize_frames`, stops at 2 non-unclear reads; `combine_readings`: unclear frames don't veto, disagreement → MIXED) from `CameraManager.get_latest_full_frame()`: with `camera.capture_width/height` (1280x720) the webcam captures at 720p, the pipeline gets the center crop matching `width:height` resized to 640x480 (on the MacBook webcam this equals its native 640x480 mode, correlation 0.994, so depth calibration/corridor are unchanged), and the full frame is kept for money only (1.5x linear resolution; that webcam's maximum). OCR and money share `_run_frame_task`. VQA's guardrail redirects denomination/counterfeit questions to key M (`SafetyGuardrail.MONEY_REDIRECT`). Evaluate with `evaluation/benchmarks/eval_currency.py` (label = filename prefix); the key metric is `wrong` = 0.
- `AudioCoordinator` thread: priority queue (`HIGH_RISK` < `SYSTEM_STATUS` < `ON_DEMAND` < `INFO`), dedup window, expiry, interruption; speaks via macOS `say` (voice `Linh`) and WAVs in `assets/audio/`. Alert sentences are short ("ghế phía trước": name + direction only) and pre-rendered at startup by a background thread (`TTSEngine.prerender` → gitignored `assets/audio/tts_cache/`, keyed by voice/rate/text); cached clips and WAVs play in-process through one persistent `sounddevice` output stream (~0 ms start vs ~0.75 s per `say`/`afplay` launch, ~110 ms per stream close — so never open/close a stream per clip); uncached text falls back to `say`. `SystemCoordinator._post_safety_alert(assessments, data_quality)` calls `AlertAggregator.supported_alert_keys` and `AudioCoordinator.retain_safety_alerts`: a HIGH alert (`AudioTask.alert_key` = spoken class name) is stopped/dropped once `alert_aggregator.revoke_grace_sec` (0.4 s) of continuous VALID data shows no HIGH with that name, and the global alert interval is then released; non-VALID data never revokes.
- `HealthMonitor` thread (`SystemCoordinator._check_health`, every 0.5 s after a 5 s startup grace): speaks a `SYSTEM_STATUS` message when the camera is lost (any mode) or depth/detection stop producing VALID data for `runtime.watchdog_timeout_sec` (WARNING mode only), repeats every 10 s, and announces recovery. A real camera never falls back to synthetic `dummy` frames. `Watchdog`/`Metrics` in `src/runtime/` record heartbeats and latencies.
- On-demand OCR/VQA run under a deadline (`OCR_TIMEOUT_SEC` 30 s, `VQA_TIMEOUT_SEC` 60 s); Apple Vision runs in a persistent subprocess (`src/ocr/vision_worker.py`, spawned and warmed up at app start via `OCRService.warm_up`) because it occasionally never returns on a process's first call and Python threads can't be killed: a read over `ocr.read_timeout_sec` (3 s; normal 0.1–0.6 s) uses EasyOCR for that read only, saves a `sample` stack to gitignored `logs/vision_hang/`, kills and respawns the worker (Vision is disabled after 3 consecutive failures); C/S/Esc call `OCRService.cancel()` so the OCR thread ends in ~50 ms. Tests inject fake readers via `reader_spec` (`tests/vision_worker_fakes.py`) or patch `src.ocr.ocr_service.VisionWorkerClient`. Key Q asks a spoken question (`trigger_vqa(None)`): chime, then `MicRecorder` (`src/speech/`, `sounddevice`) records until 1.2 s silence / 8 s max / 5 s with no speech, or Q again (`stop_listening`); the frame is captured when recording stops, PhoWhisper-small (`vinai/PhoWhisper-small`, lazy-loaded, `STT_TIMEOUT_SEC` 15 s) transcribes it, and the app echoes "Bạn hỏi: …" before answering. No speech → "Không nghe rõ câu hỏi…" and no VQA (PhoWhisper is never called on silence because it hallucinates); mic/model error, timeout or an all-zero recording (macOS mic permission denied) → `VOICE_UNAVAILABLE_TEXT`, then `DEFAULT_VQA_QUESTION` ("Phía trước có gì?", in `src/runtime/system_coordinator.py`) without the echo. `SilenceEndpointer` measures the noise floor (median RMS) over the first 10 blocks (0.3 s) after the chime — so the user must not speak over the chime — then uses `min(max(rms_threshold, 3 × floor), 0.06)` and needs 3 consecutive loud blocks for speech; `MicRecorder` trims audio to the last loud block + 0.3 s. Trimmed audio below `rms_threshold` or a transcript > 150 chars → treated as no speech. If audio is still busy after `VOICE_AUDIO_IDLE_TIMEOUT_SEC`, the mic is not opened (→ `VOICE_UNAVAILABLE_TEXT` + default question). The frame and its matching detections are captured together when recording stops. Q while another on-demand task is running (not listening) speaks `BUSY_TEXT`. Config: `model_config.yaml → speech` (`enabled: false` restores the fixed question; `rms_threshold` is now a minimum, not the threshold).

**Modes**: `_selected_mode` is `WARNING` | `OCR` | `VQA` | `MONEY` (`ON_DEMAND_MODES` in `src/contracts/modes.py`, shared with the HUD); `_current_mode` (shown on HUD) adds `OBSERVATION`/`DEGRADED`. Detection, depth and risk assessment keep running in every mode. `SystemCoordinator(on_demand_high_alert=...)` ("off" | "earcon" | "speech"; legacy `high_alerts_in_on_demand=True` = "speech"; the constructor default stays "off" so older mode tests cover the legacy behaviour) decides the on-demand modes; app.py reads `app_config.yaml → safety.on_demand_high_alert`, default **earcon** (SSRC 444 review + user choice A+B). `_alert_style_locked()` is "speech" in WARNING and the configured style in OCR/VQA/MONEY; the audio queue only accepts HIGH speech when the style is "speech". **earcon**: `_post_safety_alert` runs the same filtering/aggregation/cooldown but calls `AudioCoordinator.play_earcon(HIGH_EARCON_FILE)` (`assets/audio/canh_bao_bip.wav`), which `TTSEngine.play_earcon` mixes into the persistent output stream as an overlay (`_ClipOutput.play_overlay`) — it never stops the result being read, doesn't count as speaking, and doesn't stop the mic. **speech**: the HIGH task outranks ON_DEMAND and interrupts the result; a HIGH alert while `_listening` sets `_listen_interrupted_by_alert` + the stop event and the question is dropped with `LISTEN_INTERRUPTED_TEXT`. In both, depth/detection outages are announced in on-demand modes. **Auto-return**: `_check_auto_return` (health thread, every 0.5 s) switches to WARNING with `AUTO_RETURN_TEXT` once no task is active/starting, not listening, and audio has been idle for `auto_return_warning_sec` (`safety.auto_return_warning_sec`, app default 8; constructor default 0 = off). Announcements come from `self.mode_announcements` (`MODE_ANNOUNCEMENTS` / `_EARCON` / `_HIGH_ON`). With "off", choosing OCR/VQA mutes all obstacle alerts, including HIGH (`audio_coordinator.set_safety_alerts_enabled(False)`), until the user presses C. Finishing an OCR/VQA task never switches back. Alerts are gated *before* aggregation so muted modes don't consume cooldowns, and only assessments newer than `_warning_since` are alerted after re-entering WARNING. HUD labels come from `HUDRenderer.risk_label`: UNDETERMINED or non-VALID data → grey `CHUA XAC DINH`, NO_ALERT → `KHONG CANH BAO`, never `NGUY CO THAP`. Each real mode change posts a short, pre-rendered, non-interruptible announcement (`self.mode_announcements`, e.g. "Chế độ cảnh báo"); alert aggregation waits until it has played (bounded by `MODE_ANNOUNCE_MAX_SEC` 2.5 s) — otherwise the always-present HIGH obstacle cut it after ~0.2 s. A rejected Space/Q speaks `BUSY_TEXT` (task running) or `STOPPING_TEXT` (cancelled worker still alive, e.g. hung Apple Vision after C), silently only while listening or shutting down.

**Risk rules** (`src/fusion/`): only classes in `model_config.yaml → detection.alert_classes` whose bbox overlaps the trapezoidal `walking_corridor` (≥ `min_overlap_ratio`, intersection / smaller area) and whose ROI proximity score reaches `depth_threshold_high` produce audio. With `metric_depth` (default) `ROIExtractor` takes the 20th-percentile meters of the eroded bbox and maps it to the 0–1 score via breakpoints anchored to `risk_fsm.distance_threshold_*_m` (≤ 1.5 m ⇔ score ≥ 0.75), so FSM/aggregator/HUD keep the score contract; with `relative_depth` the score is a per-frame min-max rank (known to miss near objects). `src/fusion/generic_obstacle.py` adds a HIGH "vật cản" assessment (track id `-100`) for near (< 1 m) corridor regions not covered by any detection, metric depth only. A MEDIUM corridor object whose bbox height grows fast enough (time-to-collision from bbox growth < `risk_fsm.approach_ttc_sec`, scale-free) is escalated to HIGH; detections below `risk_fsm.named_min_confidence` are spoken as "vật cản". Spoken alerts never state meters. MEDIUM/LOW are computed and drawn on the HUD but never trigger sound, banners or cooldown. The FSM de-escalates immediately when the bbox leaves the corridor or proximity drops; LEFT/CENTER/RIGHT (`spatial_zones.py`) only describe position. Stale/degraded data must never be interpreted as "safe".

**Contracts** (`src/contracts/`): frozen dataclasses (`FramePacket`, `DetectionResult`/`Detection`/`BoundingBox`, `DepthMap`, `RiskAssessment` with separate `DataQuality` and `RiskLevel`, `AudioTask`, OCR/VQA request/result) shared across modules. Timestamps are `time.monotonic()`.

## Rules (from AGENTS.md)

- Detection, depth and risk evaluation must keep running in all modes; HIGH obstacle alerts are spoken in Warning mode and beep (`safety.on_demand_high_alert: earcon`, default) in OCR/VQA/MONEY, with auto-return to Warning; MEDIUM/LOW never audible; OCR/VQA strictly on-demand.
- Never use the VLM to assert that the path is safe.
- Don't change Detection, Depth or Risk contracts without updating every consumer.
- Preserve drop-oldest camera buffering. No cloud APIs or telemetry.
- Prefer Core ML / MLX / MPS; no CUDA-only dependencies in the main runtime; large models must lazy-load and have a fallback.
- For runtime changes, check for deadlocks, clean shutdown and thread safety (`_state_lock` guards coordinator state). For safety changes, add tests covering failures and stale data.
- Keep changes small and scoped; don't overwrite the user's uncommitted changes; report which tests were run and remaining limitations.
