## 2026-12-11: photo-context-v1 preset and AI detail frequency-blend eval (Scans2)

Added `presets/photo-context-v1.md` + `photo-context-v1.schema.json` for period-faithful photo enhancement planning (`side`, `era`, `medium`, `lighting`, `setting`, `issues`), keeping photograph backs (`side="back"`) skipped untouched.

- **Eval A (`photo-context-v1` on 8 scanned 1980s print fronts & backs)**:
  - `small` (`subq-savant-1.4-api`): **8/8 JSON, 8/8 side, 8/8 lighting**, avg 4.81 s, **$0.00000**.
  - `claude-haiku-5-5-api`: 8/8 JSON, 8/8 side, 7/8 lighting, avg 2.74 s, $0.00232.
  - `qwen3.5-9b-vl`: 8/8 JSON, 8/8 side, 6/8 lighting, avg 3.96 s, $0.00000.
  - Decision: default `strata-scan` enhancement planning to the `small` model group.
- **Eval B (`image-generate` detail restoration + 3-band Lab frequency-separated blend on RTX 3060 12 GB)**:
  - Raw AI outputs strip 55–74% of scanned film grain (`grain_ratio` 0.26–0.45) and introduce 3.1–6.8 Lab units of colour drift.
  - DIS-aligned frequency-separated blending (`strata_python.tone.frequency_blend_detail`, `mid_alpha=0.35`, `grain_keep=0.90`) keeps **91–94% of authentic film grain** and drops colour drift to **0.02–0.10 Lab units**.
  - `flux3-klein` beats `qwen-image-2.1-turbo` on speed (**66–68 s vs 191–242 s**), VRAM (**9.3 GB vs 10.3 GB**), and mid-frequency sharpness (`sharp_ratio` 0.994 / 1.046 vs 0.908 / 1.002), making `flux3-klein` the recommended opt-in detail-blend model.

## 2026-12-27: `photo-level` role (GeoCalib)

How level a photograph is, for strata-stills' crop picking: `workers/level.py` in its own venv (`scripts/setup_worker_venv.sh geocalib`; cvg/GeoCalib at a fixed commit, torch 2.8, about 6.7 GB on disk). Code Apache-2.0; weights CC-BY-4.0 (attribution in models.toml), 111 MB, checksum pinned. Why this model: on 91 pictures levelled by hand, taking only answers with under 1.5 degrees of uncertainty, the median error was 0.75 degrees against 1.12 for no turn (strata-stills' study, CPU). The straight-line estimators tried did not beat no turn. VRAM is an estimate (1.5 GB): not yet run on the card.

## 2026-12-25: sound effects (role `sound-effect`)

For the sounds of threedee's models (first the Quake 2 monsters). Two engines behind one worker, one venv each (`sfx-moss`, `sfx-stable-audio`), both installed from their authors' repositories at a fixed commit. On the RTX 3060:

- **MOSS-SoundEffect v2.0 as published does not fit 12 GB**: its loader leaves the DiT in float32 and puts the Qwen text encoder on the card with it. The worker loads in host memory, casts the DiT to bfloat16 (not its complex rotary frequencies: `.to(dtype)` drops their imaginary part) and keeps the encoder off the card except to read the prompt. 8.4 GB torch peak; about 60 s a sound once loaded (median of 30 takes through the service; the first about 115 s), whatever its length, since it always denoises 30 s.
- **Stable Audio 3 Small SFX**: 2.6 GB, about 0.6 s a sound once loaded (median of 30 takes through the service; the first 3.5 s). Gated: the Hugging Face account has to accept the licence.

Listening test (10 sounds, 3 takes each): by ear MOSS is slightly better overall, each engine is better on some sounds, and Stable Audio is about 100x faster once loaded, so it is the role's default. Ask for `moss-soundeffect-v2` by name where Stable Audio gets a sound wrong. No eval yet.

## 2026-12-09: camera-motion — built, not yet measured on a real tape

Jonathan (2026-12-09): the rostrum `camera` effect (strata-python 0.7.1) can replay a measured handheld clip's motion on a still, so the tape's own shake is measured here. Role `camera-motion` (runtimes/cameramotion.py, model `camera-motion-lk`, CPU, vram 0; Jonathan asked whether OpenCV needs a GPU for this: it does not): a video file (start, seconds, rate) in, a track out (`rate`, `dx`, `dy` as fractions of the frame, `zoom` as cumulative change of size, `roll` in degrees clockwise) that is exactly the shape of `MotionTrack`. Shi-Tomasi corners followed by pyramidal Lucas-Kanade, a RANSAC similarity fit per step (a person walking through the frame is an outlier only while the background supplies most of the features; RANSAC does not know what a person is), steps composed (not summed: a pan then a zoom puts the shift where the zoom carries it) into the move from the first frame, a lost step counted as no motion (`lost`). `highpass` (default 1 s) removes the slow pan or push so mostly the shake is kept (the moving average is truncated at the two ends, so a steady pan leaves a small residue there); clipped to MotionTrack's limits (`clipped` says so). Measured on synthetic clips only (a textured picture moved by known shifts, zooms and turns, written as a real video: recovered to within 0.01 of the frame, 0.02 zoom, 0.6 degree); NOT yet on the real tapes (rolling shutter, motion blur, dark frames). Next: strata-reels stores the track as a tape result and offers it as the camera's motion source.

## 2026-12-08: colour-transfer — built, not yet measured

Role `colour-transfer` (reference frames and footage frames in, a 33-point `.cube` out): Reinhard, Monge-Kantorovitch and quantile matching in Lab, luma kept by default, the move capped at 12 Lab units (25 at first; omarchy, 2026-12-08: one reference of another scene at 25 was worse than no look, 7.94 against 5.57, and the same scene gave 2.99, so a tighter cap and several reference frames, with half strength in reels). The method, the cap and whether luma should ever be matched are guesses until the eval `colour-transfer` runs: footage spoiled in known ways, a reference being its clean twin from another shot of the same tape, scored by `colour_de` to the clean frame.

## 2026-12-08: the chat endpoint speaks OpenAI more completely (found running ReviewBench's judge through it)

The judge of ReviewBench (a Node SDK that streams and reads OpenAI finish reasons) failed against `POST /v1/chat/completions` and a local proxy stood in. Now the endpoint: answers `stream: true` as server-sent events (the job still runs to the end first, so it is the format of streaming, not its latency; `stream_options.include_usage` adds the usage chunk); returns OpenAI's finish reasons (`stop`, `length`, `tool_calls`, `content_filter`) whatever the provider called them (Claude `end_turn`, Gemini `STOP`); reads `max_completion_tokens` as well as `max_tokens` and defaults an unset limit to 8192, not the cloud default of 2048, which cut judge answers off; passes `reasoning_effort` on as the job's `effort` (low, medium, high; `minimal` is low, `xhigh` high) and `temperature` for chat jobs to Gemini (Claude ignores it: the Anthropic SDK in use, 2.17, has no `temperature` on `messages.create` or `count_tokens`, found in review); and takes `priority` (body or `X-Strata-Priority`) and `timeout` (body or `X-Strata-Timeout`), so a caller that can wait asks for `normal` and the Claude batch API at half price. High stays the default: one call someone waits on is answered at once.

## 2026-12-08: Parakeet TDT 0.6B v3 added as a transcribe candidate, for its timings

Jonathan: times matter. `workers/asr.py` engine `parakeet` (transformers' ParakeetForTDT, CC-BY-4.0): word times, sentence segments with real times, long files in 120 s windows. LibriSpeech (200) WER 1.64 % against turbo's 1.78 %; race speech (138, silver reference) 28.4 % against 26.4 %; neither difference clear of zero. Faster than turbo per item (0.34 s and 0.24 s against 0.43 s and 0.42 s), about 1.4-1.7 GB. Role unchanged. Later the same day Jonathan asked for both as size options (`small` Parakeet, `medium` Cohere 2.0), and the worker learned Whisper's request, `vad_filter` included.

## 2026-12-08: Cohere Transcribe measured on omarchy — keep Whisper large-v3-turbo

On the GPU both Cohere models failed every clip (`Input type (float) and bias type (c10::BFloat16)`): the worker now casts the audio features to the model's type (the CPU smoke test ran in float32, so it did not show). Then on LibriSpeech (200) WER was turbo 1.78 %, Nano 1.87 %, 2.0 1.64 %; on race speech (138 phrases, silver reference that leans to turbo) turbo 26.4 %, Nano 28.2 %, 2.0 27.0 %. Cohere's default `verbatim` mode keeps fillers the race references leave out; with `transcript_mode=clean` (two candidates added to the spec) Nano scores 25.8 % and 2.0 25.6 %. No difference is clear of zero, so the role stays. Run from a scratch clone into a private SQLite under a GPU lease (the live service did not have the models yet), so the shared database has no record and nothing is judged.

## 2026-12-08: colour-estimate measured: white balance alone, for a flat base under a LUT

Jonathan: judging by eye is the wrong test, because the fix exists to give a flat, consistent picture for a look (a LUT) to sit on; go with what measures best on the clips. `scripts/evals/colour_neutralise.py`, rule written before scoring: a setting is eligible if clipping does not rise (mean at most 0.5 point over no fix, no shot over 3), then scored on the chroma left on white and grey things, the spread of one surface's colour across shots (both marked by hand, private) and the share of an injected cast or level shift removed. On a PAL tape (49 graded shots, 140 rendered frames), no fix / half / full (the old default) / white balance only: neutral chroma 9.15 / 6.09 / 6.35 / 4.08; same-surface spread 8.62 / 8.84 / 9.36 / 8.09; clipped 3.19 / 1.58 / 3.01 / 1.11 %; spread of the average cast across shots 7.47 / 6.75 / 5.97 / 3.67. The old default failed the rule (four shots clip over 3 points more, and surfaces matched worse than with no fix). So the levels stretch, the saturation lift and the dominant-hue halving are off by default (options `levels`, `max_lift`, `halve_dominant`; VERSION 2). What is given up: black and white points differ more between shots (sd 0.021 / 0.086 against 0.009 / 0.068 with the stretch), and a lifted black or a dull white is no longer corrected. One tape: revisit with a faded one.

## 2026-12-08: colour-neutralise-auto eval — built, not run (the judged `colour-neutralise` is PR #275)

The automatic half of the neutralise eval: `scripts/evals/colour_shots.py` spoils clean pictures and clip frames in seven known ways (warm, cool, green, magenta, faded, desaturated, a tape mix) and keeps a clean copy of each; `colour-neutralise` scores seven candidates of `colour-estimate` (identity, grey-world, shades of grey, near white-patch, half amount, 8 % and 25 % caps) by the CIEDE2000 distance left to the clean picture, the same after one fixed look, and the values newly clipped. Sources: Jonathan's research document (2026-12-08): neutralise several degraded variants of one source and apply the same look, and compare. Limits written in the spec: a synthetic corruption is not tape, and only a person can say a golden sunset is not a fault, so the judged run on real shots still decides. Needs clean pictures or clips to build the dataset (none in the cloud session); then `eval run colour-neutralise-auto`.

## 2026-12-08: Cohere Transcribe 2.0 and Nano as transcribe candidates, not yet measured

Jonathan asked which Open ASR leaderboard models run here and beat the current choice (faster-whisper large-v3-turbo, CTranslate2 in the `whisper` venv; not whisper.cpp). Cohere's Transcribe 2.0 (2B) and 2.0 Nano (450M), Apache-2.0, were released 2026-12-07 and claim 4.39 and 5.22 average English Open ASR WER against Whisper large-v3-turbo's 7.83. Added as candidates only (role unchanged): `workers/asr.py` (engine `cohere`, transformers; same answer shape as the Whisper worker, optional word times), venv recipe `asr-cohere` (transformers from main: the model class is not in a release yet), models `cohere-transcribe-2-nano` and `cohere-transcribe-2`, evals `transcribe-asr-en` (LibriSpeech) and `transcribe-asr-race` (real race speech, silver reference that leans to Whisper turbo, so judge it). Nano loaded and transcribed a 10 s LibriSpeech clip, 4x a 42 s repeat and a clip offset on CPU in a scratch venv (1.5 s for 10 s); the evals on omarchy's datasets and GPU latency are owed. Gate: `test_every_registry_model_has_a_size_group` already fails on main for `pangram-detect`.

## 2026-12-08: colour-estimate — built, not yet measured

Jonathan (2026-12-08): neutralise each shot first, on by default. Role `colour-estimate` (runtimes/colourestimate.py, model `colour-classic`): a few frames per shot in, the parameters of strata-python's `Grade` out (black and white points from the 1st and 99th lightness percentile, capped at 0.10 and 0.88; shades-of-grey white balance limited to 15 % and luma-neutral, halved when one hue dominates the vivid pixels; a saturation lift to at most 1.25). Borders, the foot of the frame and letterbox bars are left out of every measure. Tested on synthetic scenes with known casts (tests/unit/test_colour_estimate.py).

Not measured: every constant is a first guess. The judged blind evals `colour-neutralise` (graded against ungraded on real VHS shots, including grass and sky on purpose) and `colour-look` are owed, and need the VHS clips and a person. Known weakness: a scene of one vivid colour looks like a cast; the cap and the halving only limit the harm. Not built: borrowing from neighbouring shots for a very short one, chapter smoothing (weight 0 by design), a learned estimator.

## 2026-12-07: film grain eval — built, not yet judged

Question from Jonathan: where should a subtle film grain, added after enhance and resample, live, and which grain looks best? Decision: strata-models for the comparison (its evals framework: judged pairs, readings, write-up), strata-python's `render` for the shipped effect (so a reel's render sets it like crf), reels only passes the setting. Grain is not a model, so no role: `video-grain` is a CPU engine of the `video-enhance` worker working on another candidate's output.

Built: `film-grain-look` (candidates: no grain, white noise, shaped noise fine/coarse/stronger, the Boolean model fine/coarse). On a synthetic gradient the three renderers differ visibly and all three hide the gradient's banding, which a plain upscale shows; this is the only look so far, no real tape. Timing: gauss and shaped 0.03 s a 640x480 frame, boolean 0.8 s at 640x480 with a 2x grid (about 4 s at 1440x1080: 27 min an 8 s clip at 50 fps, so give it `items` if the full set is too slow).

Not measured: any judgment by a person, and anything on restored SeedVR2 output (needs the card and the clips). Not tried: Lesne et al.'s neural renderer (code licensed for academic research only; the repo is outside this session's GitHub scope), colour grain, grain matched to a reference stock.

## 2026-12-07: music recognition tried on a real recording — ShazamIO is the default

One home recording (21 minutes, VHS) with one released song of about 80 s and some live singing; the planner's 30 queries on the separated music stem and again on the full mix.

| | ShazamIO | AudD |
|---|---|---|
| Queries a run | 30 | 30 |
| Queries naming the song | 6, first at the 7th | 0 |
| Wrong names from the planner | 0 | 0 |

The song runs 1.5% fast on the recording (ShazamIO's reported skew; the recording's PAL line whistle and mains hum are exact, so the capture is not). ShazamIO tolerates that; AudD matched one of three clips once slowed by it. Neither named the live singing. Shazam rate limits: with 15 s between clips, 13 of 58 took over 60 s (longest 443 s), hence `timeout_s` 600. Back to back, a clip passed 600 s and failed the job, hence `pause_s` 15. This is one song, not an eval: a set of clips with known songs, kept out of the repo, is still needed.

## 2026-12-07: music recognition — built, not yet measured

Jonathan asked for a way to name the songs in strata-reels' music tracks, with AudD and ShazamIO as the first backends to compare. Built as `music-recognise` (see the CHANGELOG entry): the track's music is found from the signal first (loud and tonal blocks), the 12 s windows that hold the most of it are asked first, and a song named by a hit is not asked about again through its windows, so a long song costs about one query a window. Budget 30 queries a job.

What is measured: the planner on a synthetic 60 s track (noise, a 30 s chord, noise) with a local server standing in for AudD: 2 of 9 windows asked and the 24 s of the chord named. What is not measured: any real recognition. The build machine had no AudD key and no route to api.audd.io or shazam.com (both refused at the proxy), so there is no hit rate, latency, rate-limit or cost figure for either backend. The 0.25 flatness threshold is a guess, and speech is tonal too, so speech costs queries that find nothing.

Known limit: the windows before the first named one are skipped when they overlap it, so up to one window of a song's lead-in is not named.

Needed to finish the comparison: an AudD API token (`AUDD_API_TOKEN` in the environment or `~/.config/strata-models/secrets.env`, chmod 600); a set of real clips with their known songs, cut from the family tapes' music stems, kept out of the repo; then a run of both backends over them measuring hits, false names, queries per clip and seconds. Until then `music-recognise`'s model is `audd` only as a default.

# Progress

## 2026-12-04: KEEP fits where SVFR does not — the local face arm
SVFR's 12 GB verdict is closed: a 16-frame single window (the model's own minimum) OOMs exactly like the 100- and
200-frame clips (9.6 GiB held, 2.0 GiB wanted in the conditioned unet forward), so its peak is window-shaped, not
clip-shaped — neither shorter clips nor #246's tiling pattern (which fixes accumulation OOMs like BandIt's) can
bring it to this card. The local face arm instead: KEEP (NTU S-Lab, ECCV 2024) — Kalman feature propagation over
one face track, VQGAN-based, 0.63 GB of weights. Probed on the 3060 through the service's lease, with the engine's
own flags (2x, realesrgan background, face upsampling): 10.86 GB peak / 172 s on a 2 s clip AND 10.04 GB peak /
663 s on an 8 s clip (both fit with ~1.5-2 GB spare; not monotonic at these sizes; KEEP stacks every face on the
GPU in one tensor and holds outputs till the end — `max_length` bounds model calls, not those, so lengths beyond
the eval's 8 s would need external chunking, `workers/tiling.py`'s pattern; face-only is 9.1 GB, the background
upsampler costs the difference; whole-frame mode, its own detector + paste-back). Its design limits, recorded in
the spec: blind (no identity references — what it can add
over SeedVR2-3B is temporal face stability, not reference truth) and single-track (`only_keep_largest` hardcoded:
a clip with several faces gets its main face). The engine wiring: `inference_keep.py` takes a folder as -o and
writes one level deeper (the worker's output search now looks there); its writer's 15 fps default must be
overridden with the prepared clip's own rate; basicsr pins `huggingface_hub==0.25.1` (HfFolder, gone in newer
releases) and is not pip-installed at all (its setup.py imports torch at build time; running from the repo folder
finds the vendored basicsr/). The candidate runs alone (`eval run video-enhance-vhs-refs --candidate keep`), so
the recorded LTX arms stay untouched until their Colab outputs are home.

## 2026-12-03: Phase 3 specialist candidates benchmarked on the dev splits

Implemented the programme's §12.5 step ("hatch/width/topology candidate tools and a strong deterministic selection baseline; only then test whether the agent adds value") as `evals/engraving_specialists.py` + `scripts/evals/engraving_specialists.py`, porting strata-agent's proven fitters (Zhang-Suen thinning, junction splitting with collinear-arm merging, least-squares centreline cubics) and upgrading where the programme asks for more: families cluster globally across components (a floating family with no border is found; `cross_hatch_graduated` yields two families), every recovered line keeps its curvature as a cubic (not a straight `<line>`), and a junction's cut-region ink is reassigned to the bar whose axis it lies nearest, so crossings keep whole bars where the geometry allows and fitted arms where it does not, never losing ink. Every backend is isolated with graceful fallback: unclaimed ink keeps its potrace contour, and `hybrid_svg` is the measured deterministic controller (fidelity within tolerance, then fewest nodes).

The dev benchmark (58 items: 6 synthetic dev items (3 archetypes × clean+degraded), 52 engraving-dev native crops; the P2 tuned tracers beside the three specialists, `evals.engraving_metrics` at native resolution):

| config | mean F1 | gt4x F1 | gz KB | nodes | missing/excess residuals per item | s/item |
|---|---:|---:|---:|---:|---:|---:|
| potrace-tuned-fidelity | 1.000 | 0.983 | 22.5 | 1766 | 0.0/0.2 | 0.11 |
| potrace-default | 1.000 | 0.978 | 16.7 | 1626 | 0.0/0.9 | 0.06 |
| **hybrid-select** | **0.999** | 0.957 | **9.6** | 1419 | **0.0/0.0** | 2.94 |
| hatch-field | 0.997 | 0.945 | 10.0 | 1374 | 1.0/0.1 | 2.74 |
| potrace-tuned-compact | 0.995 | 0.957 | 8.4 | 1193 | 9.8/0.0 | 0.03 |
| width-strokes | 0.989 | 0.926 | 10.8 | 1278 | 12.1/1.5 | 2.78 |

What it says, honestly:

- **Selection, not specialism, is the win so far.** `hybrid-select` holds the default tracer's fidelity (0.999 against its 1.000; per group, 1.00 P/R on clean synthetic, 1.00/0.99 on degraded, 1.00 on real crops) at 43% fewer gzipped bytes and zero unexplained residuals — while `potrace-tuned-compact` only reaches 8.4 KB by deleting real ink (9.8 `missing_structure` residuals an item). The §13.1 residual classes earn their place exactly here: two candidates within 0.004 F1 are not the same reconstruction.
- **Where structure exists it collapses complexity.** On `parallel-hatch-curved` the hatch backend recovers the family in 68 nodes (gt F1 0.997) where the tracer needs 122 — and on real dense crops families are rare, so the hybrid mostly traces and the win shrinks to bytes (9.6 against 16.7 gz). `cross-hatch-graduated` resists the fitters more (the medallion rim makes one 30k-pixel junction soup), which the local junction pairing now survives but does not yet beat the trace on nodes.
- **Trade-offs to carry into P4.** Enlargement clarity (gt4x) costs: the tracer's exact outlines score 0.978-0.983 at 4x, the centreline strokes 0.926-0.957 — a stroke's anti-aliased edge against the mask's hard edge. Width-strokes alone leaves 12 `missing_structure` residuals an item (gate-rejected fits traced honestly, but the fitted-ink bookkeeping and the §13.1 tolerance need tightening together). Runtime is 2.7-2.9 s an item against 0.03-0.11: the routing question (does the agent spend that where it pays?) is now measurable, and the harness arms should call these backends over MCP (`docs/compact-vectorisation-models.md`'s architectural note) rather than reimplementing them.

Also fixed on the way: the coverage gate is failing on main itself (94.56%, with faces/api at 90% and the atlas exporter at 93% — recent merges dropped it below the 95% ratchet; nothing to do with this branch, which lifts it to 94.64% with the new module at 99% statements covered), and `call_opencode` in `evals/cloud.py` now extracts a fenced JSON answer for schema calls so it matches codex (`--output-schema`) and agy (`structured_output`) — the OpenCode commit carried on this branch.

## 2026-12-03: the Colab arms of video-enhance-vhs-refs, and SVFR measured off the local card
Question: with `video-enhance-vhs` answered (SeedVR2-3B adopted over plain lanczos), does a purpose-built archive
restorer beat SeedVR2-3B on the same 8 clips, judged blind — and can the family archive's restore pass use a model
too big for the 12 GB card? Decisions with Jonathan 2026-12-03: a sibling spec (`video-enhance-vhs-refs`) rather
than re-baselining the first experiment; family clips and face references may go to Google Colab (Jonathan's Google
AI Pro already pays for the units), Drive copies deleted afterwards; a Colab-only winner is adoptable as the
archive's restore workflow, not as a role switch on the card.
- SVFR (wangzhiyaoo/SVFR, CVPR 2025, SVD-xt based, 16-frame 512 px windows) was probed on the 3060 first: the first
  pass (16 frames, 50 steps, 3-way guidance) runs in ~30 s wall and ~9.3 GB; the identity-conditioned pass OOMs
  wanting ~2 GB more (10.27-11.19 GB peaks over three tries, the unused CLIP vision encoder moved to the CPU and
  `expandable_segments` on). Upstream's "16 GB or more" recommendation is accurate: ~12-13 GB with margin, the card
  gives 11.67. Degraded settings (8-frame windows, guidance off) would bias the comparison, so SVFR runs as the
  notebook's face-crop arm instead: its outputs (512 px face videos + the crop box it chose, patch saves the box)
  come home for the composite candidate later.
- LTX-2.5 Restore: Lightricks publishes its LTX-2.5 tiled-fusion ComfyUI workflows only in the UI format, and the
  frontend (not the server) expands subgraphs — so `scripts/evals/comfy_workflow_api.py` converts, reading widget
  orders from the node classes' own INPUT_TYPES. The Restore settings per its model card: LoRA swapped to
  `ltx-2.5-22b-ic-lora-restore-1.0`, canvas 1440x1088 (the workflow's ladder would pick 1920x1440 for 4:3), sampler
  tile 960x544 (the trained tile; the ladder would pick 1280x960), clips decimated to 25 p (the LoRA's cadence is
  ~24; the eval's finish normalises to 25 anyway). The converted prompt validates against a local CPU ComfyUI with
  only missing-weight errors — every wiring issue the validator caught was fixed (boundary widget values, dynamic
  combos like TextGenerate's sampling_mode, grouped input names like `values.a` -> `a`).
- The pack (735 MB: 8 prepared clips FFV1 + h264 twins, 27 reference crops, manifest): who is in each clip comes
  from face-tracks through the service + group-tracks' suggestions (02: Hannah, Adam, Katie, Jonathan; 03: David;
  05: Jonathan; 06/07: Hannah), and each identity's references are the C4 selector's (d17, the tape's date,
  ±1 year): every era-matched reference in this archive is itself a VHS frame, so the reference arm is identity
  material, not extra sharpness — the manifest says what each one is. Clips with no clean era photos within ±10 y
  keep the tape's own frames in the selector's quality order.
- Local artifacts left behind: `~/models/venvs/svfr` (probe venv, torch 2.8 cu128 + diffusers 0.33.1),
  `~/models/svfr/` (SVD-xt fp16 + the SVFR checkpoints from the authors' Drive, `~/models/src/svfr` at
  3a4539054281b1d3765e427c2294dd1776f0a57e), and a CPU ComfyUI + ComfyUI-LTXVideo under
  `/tmp/opencode/comfy` used to validate the prompt. The pack waits at `data/evals/colab/video-restore/` for the
  Drive upload; the notebook is `scripts/evals/colab/ltx25-restore-colab.ipynb`.


## 2026-11-28: nsfw role, chosen on real photos
Question: filecat wants a `sensitive` 0-1 score for every image, and possibly gore and violence too. The role existed (NudeNet 320n) but nothing served it. Compared on 341 photos from a personal library (250 that NudeNet had scored 0.3 or more, 91 under it; ordinary family and travel pictures plus some real nudity): NudeNet's stored score, Falconsai/nsfw_image_detection (ViT), Marqo/nsfw-image-detection-384 (ViT-tiny, timm) and zero-shot CLIP ViT-L/14 with prompts per category. No labels existed, so the groups where they disagreed were looked at as contact sheets.
- NudeNet only (34 pictures at 0.45-0.7, the others under 0.2): all ordinary (a shirtless swimmer, a baby, a cake, a mug, a face). Classifiers only (12): explicit pictures NudeNet gave 0.38-0.44, under the 0.45 cut-off strata-stills uses, plus babies in a bath and an art print. Both (34): real nudity, and a few statues. So NudeNet's score is not a fraction and its threshold both passes explicit pictures and flags innocent ones.
- Marqo found every real positive in the sample, none of the 34 false NudeNet positives went above 0.17 and the real ones were at 0.81 or more; Falconsai missed about two thirds of the real ones; CLIP found them but flagged about 60 ordinary pictures at 0.2.
- Preprocessing: the model's centre crop beat squeezing the whole picture (ordinary pictures up to 0.70, explicit down to 0.48 when squeezed); a far edge of a wide photo is outside the crop.
- Speed: 10 pictures a second end to end on one decode thread (decode dominates), the model alone about 40 a second on the 3060.
- Gore and violence: zero-shot CLIP prompts were useless (the 40 most "violent" pictures were a child with a stick, a balloon, a cake); the sample has no real gore, so recall of nothing here can be measured. Next: a vision-language reader asked per category, evaluated on a small labelled sample (spec `evals/specs/sensitive-categories.toml`, to be written when there are examples).

## 2026-11-26: possible labels and proposing people from them
Google Photos (Takeout) puts names on photos, not on faces, and bright-horizons has its own named children. The owner wants these as
possible labels that become proposed people once enough of them agree, waiting for a person to confirm; one global layer of
confirmations (a confirmation counts everywhere, its app kept as the source). New table `face_hints`, `POST/GET /api/faces/hints`,
`POST /api/faces/propose` (dry run by default) and `faces/propose.py` (docs/database.md#faces says how it decides).
Measured first, read-only, on the live data: 36,837 Takeout photos carry names (235 names); 28,124
matched an Immich picture in this store (8,931 byte-identical, 17,970 by EXIF time and file name or aspect, 1,223 by perceptual hash at
pHash+dHash <= 12 of 128 bits; a sheet of 20 accepted pairs had one burst neighbour, same people). Of those pictures 12,920 carry one
name and one face. For the 12 commonest names the seeds sit 88-92 % within 0.5 of their centroid, 73-90 % of each name's photos have a
face that near, other people's labelled photos only 0-1 %, and the faces found fall 90-100 % in one Immich person cluster. A plain mean
of seeds would average a name that is half someone else's faces into a third person, so the centroid is the centre of the seeds' densest
bunch. bright-horizons' people: only one child is really in the library (the same cluster as the Takeout name); faces scored under 0.7
by the detector gave nearly all false hits on photos from before the children were born (0.75 % of faces, 0.05 % with `min_score` 0.7).
Dry run of the plan on a copy of the live data (no writes; Takeout hints on the 25,185 matched pictures, bright-horizons as if its
pictures were indexed): with the default `min_score` 0.7, 62 of 229 Takeout names qualify and 24,914 faces would be suggested, 99.5 % of
those Immich had clustered in each name's main Immich cluster; at `min_score` 0 the commonest child's name fell to 83 % purity (baby and
blurred faces) and 61 qualified. bright-horizons: 59 of 79 people qualify on their approved faces; merge suggestions would pair the one child
in both with their Takeout name (centroids 0.155 apart), then three toddler pairs at 0.54-0.59 for a person to look at.

## 2026-11-26: any picture format in the face store
The faces runtime read pictures with OpenCV and the face store (kept copy, crops, sizes) with Pillow, so an iPhone's HEIC or a camera's raw
file could not be indexed. Both now read through strata-python's `images` (strata-python #88): HEIC/HEIF, AVIF, JPEG XL, camera raw (DNG, CR2,
CR3, NEF, ARW and the rest, developed by LibRaw) beside what they read before. Reading the size for an imported face also took the stored size
of a photo taken on its side, the wrong way round against boxes found on the upright picture; it is the upright size now.

## 2026-11-26: Faces screens
The web app has a Faces area (`/#/faces`) where a person makes the face store's decisions, built from strata-react's shared parts so any app
can show the same things on its own screens: People (everyone named, a search, each person's faces as crops), a face opened lands zoomed on it
in its photo with everyone beside it named (`BoxedPicture` + `BoxList` over the kept 1600 px copy), Unnamed groups one at a time (all faces
chosen; name them, add them to someone, or say they are not faces), Possible duplicates (merge into the one with more faces, or keep apart) and
Tags (which keep their pictures out of searches unless asked for). Every decision waits out an Undo window before it is sent, and is recorded
in the app name `strata-models`. Taking a face off a person records "not this person", so it does not come back to them in a group. strata-react
moved to 1.3.22, and the app now uses Strata's standard look (`strata.css`) instead of a palette of its own (the owner: this app is not special).

## 2026-11-25: one face store for every app
The faces of bright-horizons, strata-360, strata-stills and later strata-reels move into one store here, decided with the owner (one global
person per human, apps add their own fields; sensitive tags opt-in; merges suggested, never automatic; clustering and crops here; a 1600 px
copy of each picture kept). Built on strata-python's new `db.vectors` (pgvector column and nearest search), `images.crop` and
`clients.faces` (strata-python PR #81). Tables and the store are in [database.md](database.md#faces); apps migrate one by one, bright-horizons
first. Nothing is indexed yet: the live database gets the tables when this is deployed.

## 2026-11-24: shot-boundaries and scene-describe on a real tape
strata-reels' whole analysis ran on a real digitised family tape (PAL, 21 min, interlaced, torn restarts, a lost signal at the end). Every frame was scored and every candidate down to a scene score of 0.09 looked at by eye: 50 cuts, two of them where the signal comes and goes, one only six frames after another (under `min_shot_s`, so no setting with 0.6 s finds it).

| Setting | Tape: found of 50 | Tape: false | Spliced race files: found of 84 (files, far, near) | false |
|---|---|---|---|---|
| 0.3, as served before | 46 | 7 | 54 (26, 14, 14) | 0 |
| 0.3, lost signal found | 46 | 0 | 54 (26, 14, 14) | 0 |
| 0.25 | 47 | 0 | 66 (28, 20, 18) | 0 |
| **0.2** | 49 | 0 | 70 (28, 21, 21) | 0 |
| 0.15 | 49 | 8 | 74 (28, 22, 24) | 0 |
| 0.2, `min_shot_s` 0.2 | 50 | 0 | 70 (28, 21, 21) | 0 |

(Run in process from the branch, not yet through the evals; the spliced files are 28 cuts of each kind.)

- 0.2 serves now. The three cuts 0.3 missed scored 0.21 (a torn first frame), 0.28 and 0.25; the highest frame that is not a cut (fast motion over stripes, 0.19) is close under it, so 0.2 has no room to spare: another tape may want another number.
- The 7 false cuts at 0.3 are all in the last 7 s: rolling grey bars between black frames where the recording has ended. blackdetect calls none of it black for long. Frames that do not vary along their rows are no picture; shrunk to 16x12 grey the lost signal measured up to 1.1 (standard deviation along a row), the flattest real picture 5.8, and 2 was chosen: at 4, head-torch footage of night races (the spliced files) was taken for lost signal for a second at a time. Generated snow measured 2.8 a frame and 1.3 over the mean of five, hence the mean. A stretch that does not flash adds no cut, so pitch-dark footage is marked black and not cut out.
- Head-switching noise along the bottom lines, chroma flashes on a restart's first frames and fast pans over stripes made no false cut at 0.2.
- `scene-describe-v1` called all 40 real scenes "noisy" with "tracking lines", 37 "blurry" and 32 "poor": its own prompt said tapes often are. v2 says what each fault means, what a tape looks like anyway, and that the frames are of one scene the camera moves through. On 11 scenes: v1 listed tracking lines on all 11, v2 on none (the tape has none), and people in photographs no longer count as people.

## 2026-11-24: rival shot detectors
TransNet V2 (the PyTorch port with the authors' weights) and PySceneDetect's AdaptiveDetector and ContentDetector now run as one venv worker (`workers/shots.py`, venv `shots`) and answer in the baseline's shape, so eval `shots-spliced` can compare them and strata-reels could switch without a code change. To keep the comparison about the detector, every engine sees frames from the same ffmpeg pass (yadif first), gets the same black stretches, and has the baseline's minimum-shot rule applied afterwards (the libraries' own minimum lengths are off). TransNet V2 puts a hard cut's peak on the old shot's last frame (frames 49, 74 and 124 on the four-shot test video), so its cut is the frame after the peak. On that video all three find the cuts at 2, 3 and 5 s to the frame, on the CPU, TransNet V2 in 1.9 s for 7 s of video (cold) against the adaptive detector's 0.4 s. 
Scored on omarchy the same day (worker and runtime called directly, not through the eval runner; the machine was busy, so times are high). Tape: 50 cuts of one real 21-minute PAL VHS tape marked by eye; spliced: the 84 cuts of `shots-spliced` (28 per kind); both matched within 0.5 s.

| Detector | Tape found / false | s on the tape | Spliced found (files, far, near) / false |
|---|---|---|---|
| ffmpeg 0.3 | 46 / 7 | 137 | 54 (26, 14, 14) / 0 |
| ffmpeg 0.2, lost signal found (#124) | 49 / 0 | 113 | 70 (28, 21, 21) / 0 |
| ffmpeg 0.15, lost signal found | 49 / 8 | 116 | 74 (28, 22, 24) / 0 |
| TransNet V2 0.5 | 47 / 2 | 477 CPU, 134 GPU | 78 (28, 26, 24) / 1 |
| TransNet V2 0.3 | 49 / 7 | 480 CPU | 82 (28, 27, 27) / 2 |
| adaptive 3 | 43 / 1 | 119 | 64 (27, 20, 17) / 0 |
| adaptive 2 | 49 / 11 | 115 | 82 (28, 26, 28) / 2 |
| content 27 | 49 / 134 | 115 | 83 (28, 27, 28) / 84 |

The learned and adaptive detectors find far more of the spliced near and far cuts (TransNet V2 0.3 and adaptive 2: 82 of 84 against the tuned baseline's 70), but on the tape the tuned baseline is the only one with no false cut; TransNet V2's are fast pans, something passing the lens and the colour locking as the tape starts, and at 0.5 it missed two restarts in almost the same framing. The baseline's threshold was tuned on this tape, so its tape row flatters it, and the rivals have no search for lost signal yet (with #124's they would lose their false cuts in the tape's last 7 s). So the role stays on the retuned ffmpeg for tapes; one tape is too few to choose on, and eval `shots-vhs` (#124) is where these candidates go next. Two fixes from the run: the PySceneDetect engines' size probe failed on the spliced MP4s (ffprobe's csv listed the stream twice; the probe is JSON now, taking the first stream), and TransNet V2's `vram_gb` was 0.5 where torch reserved 1.47 GB on the tape (now 1.6).

## 2026-11-23: shot-boundaries role, for strata-reels
strata-reels (the video editor that will replace strata-360; family VHS tapes first) splits a tape into shots before anything else, and Jonathan's rule is that all its model work lives here. The role starts with the plain baseline: ffmpeg's `select` scene score, every frame against the one before, after yadif (one frame per frame, so an interlaced tape's two fields do not read as motion) at 160 px across, cut at 0.3, of cuts under 0.6 s apart the strongest; blackdetect's stretches come back beside the cuts. On a generated 7 s video (test pattern, black, fractal, bars) it finds the three cuts to the frame, in 0.16 s. Its eval does not need cuts marked by hand: Jonathan's idea was to splice uncut camera files (the race footage) so every cut is known, and to take cuts from within one file so both sides look alike (`scripts/evals/spliced_shots.py`, eval `shots-spliced`). On two generated camera files the baseline finds every `files` cut to the frame. Learned detectors (TransNetV2, PySceneDetect's adaptive detector) come next as venv workers, so their libraries never join this service's (Jonathan: no domain-specific libraries in strata-models).

## 2026-11-09: first version
- faces: buffalo_l on the RTX 3060 loads in 0.7 s, 0.6 GB, 0.05 s per photo once warm (first call 0.4-1 s while CUDA kernels compile).
- transcribe: Whisper large-v3 float16 3.7 GB, 1.2 s warm for the 11 s JFK sample; small 0.6 GB, 0.3 s.
- onnxruntime-gpu 1.24+ is built for CUDA 13 (`libcublasLt.so.13`) while CTranslate2 needs CUDA 12: pinned onnxruntime-gpu 1.23.2 so one set of CUDA 12 wheels serves both. Its CUDA provider also needs cudart, curand and cufft; without them it falls back to the CPU silently (VRAM 0 MB is the tell).
- faster-whisper 1.2.1's decoder calls `av.open(metadata_errors=...)`, gone in PyAV 15+: audio is decoded with ffmpeg instead and passed as an array.
- The in-memory SQLite store shares one connection across threads: store calls are serialised by a lock (also harmless on Postgres).
- PgQueuer (the stack research's pick) was not used: one process owns the GPU, so the queue only needs a table the worker reads, and omarchy-db's models/migrations/test fixtures (SQLite and Postgres) cover it. Revisit if jobs ever need to run on a second machine.

## 2026-11-09: face-kind role
`face-kind` says whether a detected face is a real person or a statue, picture, toy or animal (runtime `face-kind`, `runtimes/facekind.py`): the face cut out with a 0.3 margin, embedded by CLIP ViT-B/32, then a logistic head trained by `scripts/face_kind_train.py` from the apps' labelled crops (the head lives in `~/models/face-kind/head-v1.npz`, not in git; without it the runtime falls back to zero-shot prompts). First head: 447 faces from strata-stills' catalogue labelled by hand (333 real, 44 statues, 24 pictures, 20 toys, 13 animals, 13 other), 5-fold real-or-not AUC 0.994, at 0.5 it keeps 98.2 % of real faces and drops 89.5 % of the rest; zero-shot 0.92; the detector's own score 0.69. bright-horizons' "not a face" labels (16 so far) can be added with a second `--crops/--labels` pair.

## 2026-11-09: faces `pad` view
A view can now pad the picture (`{pad: 2}`: centred on a mid-grey canvas twice its size, after any crop, before any turn). buffalo_l at det_size 640 misses faces that fill the frame: on strata-stills' pictures 1 in 5 faces over 20 % of the frame went unfound. On 37 pictures where a vision model saw a medium or large face and the detector did not, a pad 2 look found one in 59 % (a plain second look 16 %), with nothing lost on 60 that were already found. Geometry tests: `tests/unit/test_faces_views.py`.

## 2026-11-09: text to speech (role `speak`)
- strata-360 spoke its voice-over with Kokoro-82M v1.0 (kokoro-onnx, CPU), voice bm_lewis at speed 1.0 (Legends' saved choice); it also had an
  ElevenLabs path, switched off. Those are the baseline of eval `speak-narration`.
- Chatterbox (`chatterbox-tts` 0.1.7) pins torch 2.6 and Qwen3-TTS (`qwen-tts` 0.1.1) brings torch 2.15 (CUDA 13.2): neither can share the
  service's venv (torch 2.11, onnxruntime-gpu pinned for CUDA 12). New runtime `venv-worker`: a long-lived worker process per model in its own
  venv (`scripts/setup_worker_venv.sh`), JSON lines over stdin/stdout. The worker's GPU memory counts as the service's own (gpu.query treats
  child processes as ours).
- Chatterbox Turbo refuses a reference recording under 5 s. Qwen3-TTS clones closer with the reference's words (`voice_text`).
- The runner's voice for cloning is cut from Legends' race audio (wearer segments, `audio_clean.flac`): about 21 s, wind and breathing
  included. A clean 20-30 s recording read indoors would be a better reference.

## 2026-11-09: one CUDA per venv: Whisper in a worker venv, the service on CUDA 13
onnxruntime 1.24+ is built for CUDA 13 and CTranslate2 (4.8.5, the newest) for CUDA 12; both need cuDNN 9, whose CUDA 12 and CUDA 13 builds share the file name libcudnn.so.9, so one process cannot have both. Whisper now runs as a venv-worker (`workers/whisper.py`, venv `whisper` from `scripts/setup_worker_venv.sh whisper`, its own CUDA 12 wheels first on its library path), and the service's venv moved to onnxruntime-gpu 1.31 on torch's CUDA 13 wheels (plus nvidia-curand, which torch lacks and onnxruntime's CUDA provider needs). Measured on the RTX 3060 under a lease: faces 0.72 GB, 0.04 s a photo warm (as before); Whisper turbo in its worker 2.0 GB, 0.41 s for the 11 s sample warm. A clip is now decoded alone (ffmpeg -ss/-to), not the whole file. The worker loop is shared (`workers/protocol.py`), used by the TTS and Whisper workers.

## 2026-11-12: strata-react 1.0
- Web app moved from strata-react 0.1.16 to 1.0.20 (its UPGRADING.md). `DataTable` is now a React Aria `grid`, so tests query `grid`, not `table`.
- Judge tab: two pictures are a blind `Compare` (side by side, swipe, fade, blink, difference; one zoom and pan; full screen) named X and Y only. Answers are buttons and keys `[` (X), `]` (Y), `t` (about the same), shown in a `KeysLegend`: not `x`/`y` or digits, which `Compare` binds for its views. Clicking a picture no longer answers (a click there pans and zooms). Spoken outputs play in `MediaPlayer` (speech rates, no page keys, so two players do not fight over Space). A failed answer is an inline `Alert`.
- Outputs tab: candidates with a picture are one `CompareGrid` (same zoom for all, full screen, a pipeline's steps under its tile); failures and text stay cards. `j`/`k` step through items.
- Elsewhere: errors are `Alert`s, the reference picture is a `FileButton` (keyboard reachable), and `index.html` inlines `colorSchemeScript()` so dark mode does not flash light.

## 2026-11-12: even pace for narration (speak)
- Jonathan heard the speak-narration clips vary a lot in pace, with some long pauses. Measured on the 360 clips: the same text with the same
  params gives the same clip (seed 0), so the variation is line to line. Kokoro (a duration predictor) keeps each line within about +-10 % of
  its median rate. Chatterbox and Qwen3-TTS sample their timing token by token and spread about twice as much (CV 0.15 to 0.24), with
  short lines at half or double speed. Chatterbox leaves pauses of up to 3.9 s and about 0.5 s of silence at the ends.
- workers/pacing.py measures rate in syllables of the words as said (numbers and capital abbreviations read out), shown as words a minute
  at 1.4 syllables a word, so short and long words even out. Every clip now has pauses over max_pause (0.45 s) cut and 0.05 s kept at each
  end. `wpm` or `fit_s` sets a target: Kokoro re-speaks at the speed that lands on it, and sampled models make `tries` takes and keep the
  nearest. A pitch-keeping stretch (0.75 to 1.35x) then closes the rest, and `fit` says when it could not.
- Eval speak-pace (primary pace_spread, baseline unpaced kokoro-lewis) asks whether 160 wpm evens the lines without hurting them.

## 2026-11-12: noise reduction from strata-360 (role `denoise-audio`)
- What strata-360 does today (`audio/dsp.py clean_for_playback`, stage `audio_clean`): high-pass 80 Hz, DeepFilterNet3 with
  `atten_lim_db=18` (it takes out at most 18 dB, so the crowd and the place stay and artefacts stay small), EQ -2 dB at 250 Hz and +2 dB at
  3 kHz, ffmpeg speechnorm, then -14 LUFS with alimiter. Recognition uses the raw audio: enhancement raised Whisper's word error rate there
  (0.16 to 0.19-0.22 with small), so this role is for listening, not for transcribing. On Windows DeepFilterNet needed a Rust build and
  MossFormer2_SE_48K stood in with the same cap.
- strata-360's own comparison on the Windows GPU (76 English segments, DNSMOS overall): original 2.10, its capped DeepFilterNet 2.47,
  MossFormer2 2.94, MossFormerGAN 3.04, FRCRN 3.02; but the others are uncapped and remove the place's sound, which DNSMOS rewards (bak).
  That is why `denoise-audio` is decided by people with the original heard first, and DNSMOS's speech score (sig) is only a guard.
- Other options looked at (2026-11): DPDFNet (streaming DeepFilterNet with a dual-path RNN, Dec 2025), GTCRN (tiny), MP-SENet, MaTSE,
  DriftSE: no head-to-head on real recordings found; worth adding as candidates when one is packaged. Generative restorers (Resemble
  Enhance's enhance mode) can change a voice: in the eval, but judged with that in mind.
- Model judges that listen: llama.cpp hears through the mmproj of Qwen3-Omni-30B-A3B (ggml-org GGUF, 18.6 GB Q4_K_M, experts partly on the
  CPU with `--fit`) and Gemma 4 E4B; Gemini through agy. All of them hear 16 kHz, so tape hiss above 8 kHz is for people.
- Measured on omarchy (10 s of Legends speech with white noise at 0 dB, under a lease): taken out / first run / VRAM: DeepFilterNet3 8.8 dB,
  4.7 s, 0.15 GB; MossFormerGAN 9.3 dB, 3.5 s, 0.13 GB; FRCRN 8.6 dB, 4.8 s, 0.17 GB; MossFormer2 7.0 dB, 1.8 s, 0.33 GB (26 s first load);
  Resemble Enhance (denoise) 5.0 dB, 2.3 s, 1.5 GB; noisereduce 8.6 dB, 0.7 s, CPU; afftdn 0.1 dB (barely anything, at any setting tried).
  Resemble Enhance fetches its weights with git-lfs (not installed): the worker downloads them with huggingface_hub into
  <models>/audio/resemble-enhance; ClearVoice wrote its checkpoints into the working folder: now <models>/audio/clearvoice.
- Audio judges on llama.cpp b12224 (audio input logged as experimental) fail a clear-cut pair (clean against the same with noise at -5 dB):
  Gemma 4 E4B answers X in both orders (1.5 s a verdict, 4.8 GB); Qwen3-Omni-30B-A3B says X and Y are both the input (12 s). Asked to rate
  one recording's noise 1-5, neither tells clean from noisy. The denoise-audio spec keeps Gemini (agy) as its only model judge; DNSMOS,
  SQUIM and people carry the rest. Retry the local ones on a newer llama.cpp.
- huggingface_hub is now a declared dependency: the llama-server and sd-cpp runtimes fetch weights with it, and the live venv only had it
  because it was installed by hand (a plain `uv sync` would have removed it).

## 2026-11-12: video enhancement for digitised VHS
- The tape (H.264 10 Mb/s in MP4) is PAL 720x576 at 25 fps, SAR 787:720 (4:3 from the 702-pixel active line), coded
  interlaced; ffmpeg idet on 3 x 1000 frames: 100 % TFF. The file's own field order says nothing, so the worker forces it. Active picture: about
  4 px of black on the left, 10 on the right and 8 head-switching lines at the bottom: crop 692x568 at (14, 0), which is 4:3 at 1440 x 1080.
- The classical baseline (bwdif, hqdn3d, lanczos) runs at ~20 s per 8 s clip on the CPU. The worker's CPU-only engines were run end to end on
  a scratch instance (SQLite, scratch data and models folders): deinterlace-vhs 16 outputs, video-enhance-vhs's two ffmpeg candidates.
- FlashVSR (v1/v1.1) needs Block-Sparse-Attention built from source; FlashVSR+ (Oct 2026, same lab, Apache-2.0) has a Triton kernel and a
  PyTorch SDPA fallback, and output sides must be multiples of 128 (1536 x 1152 for 4:3). SeedVR2 runs through numz's standalone CLI
  (v2.5.24): 3B FP8 with block swap for the 12 GB card; FP8 is upcast on Ampere (the RTX 3060 has no FP8 units).
- VapourSynth R80 is installed on omarchy with only its core plugins: QTGMC needs havsfunc (or vsjetpack), mvtools, nnedi3/znedi3, fmtconv,
  misc, rgvs/zsmooth and a source filter; not attempted.
- Guards are ratios to the baseline: against plain lanczos (no GPU) peak VRAM cannot be a guard, so the spec guards run time (100x) and failures.
- VHS cleanup (2026-11-12, later): the chroma offset could not be measured. A correlation of chroma gradients against luma gradients
  (luma blurred to chroma's bandwidth, sub-pixel peak) on 7 clips found peaks of 0.02-0.15 that disagree from clip to clip: the colour is too
  soft for its edges to locate. vhs-chroma-shift therefore tries both directions. ffmpeg's nlmeans has no plane choice (it denoises colour
  too); atadenoise's `p` selects planes.


## 2026-12-03: OpenCode as another provider (`opencode-cli`)
- OpenCode's own CLI is now a live runtime beside agy and codex (`runtimes/subscription.py`): `opencode run --archived --format json --agent plan -m <provider/model>` in a temporary folder, the prompt on stdin and pictures attached with `--file`. Its JSON event stream gives the answer (the last message's text parts) and the token usage; `--agent plan` denies edits, and the prompt says not to run commands or edit files (text-only calls too).
- Free models are served only inside OpenCode (another client with an API key gets 403), and the CLI's stored sign-in works without an API key, so the free models are the first ones registered: `deepseek-v4.1-flash-free-opencode` (text) and `nemotron-3.5-super-vl-free-opencode` (text and pictures, NVIDIA's trial endpoint: no personal material). A Go model uses the same runtime with its `opencode-go/<model>` slug.
- Go's rolling (5 h), weekly and monthly windows are readable through the CLI's own server: `opencode api GET /api/experimental/usage/limits` (no model call, no API key; `opencode stats` is local token history, not the plan) gives each window's used percent and reset. `usage_opencode` parses that; the free models are outside Go and cost nothing, so the backend keeps `min_left = 0` and a Go model sets its own reserve (e.g. `min_left = 0.10`). A quota answer from the CLI still fails the call.
- `catalogue.toml` has the `opencode` backend at order 2 (with codex: after the free-but-limited agy/NIM/Gemini free tier, before the paid keys), and offers for the two free models plus `glm-5.3-opencode-go` (Go's flagship, text only: the model itself declines image input, probed 2026-12-03), which sets `min_left = 0.10` so the queue keeps a tenth of every Go window. `evals.cloud.call_opencode` also lets `record_cloud.py --cli opencode` record their outputs for evals.
