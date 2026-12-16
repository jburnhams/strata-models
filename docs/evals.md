# Evals: how a model decision is made here

Every choice of model, setting or prompt for a role is made by an experiment, run the same way and written up the same way, so decisions
can be compared and revisited when a new model appears.

## The parts
1. **A question and a decision rule, written first** (`evals/specs/<name>.toml`, or the data folder's `evals/specs/` when the dataset is
   private): the role, the dataset, the candidates (model + params + load options), the metrics, the **primary** metric, the **baseline** (what
   runs today), the **minimum effect** worth a change, and **guards** (e.g. at most 2x the run time). Writing the rule before seeing the results
   is what keeps the result honest.
2. **A versioned dataset** (`<data>/evals/datasets/<name>.jsonl`): items with an input, a reference where there is one, and tags. Its
   version is the hash of the file and is printed in every report. Datasets stay out of git (they name private files); builders that make
   them reproducibly live in `scripts/evals/` (public data) or the owning app's repo (private data, e.g. bright-horizons'
   `scripts/eval_faces_dataset.py`).
3. **Runs through the GPU queue** (`./strata-models eval run NAME`, or Run on the experiment's page): batch jobs like any app's, so an eval
   never fights other work for the card. Outputs are cached by everything that decides them; adding a candidate runs only that candidate.
   A spec with four or more candidates and a measured primary metric is **raced**: items come in random order in doubling rungs (8, 16, 32, ... all), and after each
   rung a candidate whose 95 % interval lies wholly behind the leader's is dropped (never the baseline), so losers cost a few items. `--exhaustive` runs everything;
   a judged primary or `--candidate` never races.
   A candidate on a model with a batch API (Claude) has all its items queued in one call, so they go as one Message Batch at half price
   (usually minutes); other models are queued 32 at a time. A model judge on a batch API asks 64 verdicts at once for the same reason, and
   a runtime that asks Claude in turn (image-kind's reader, vectorise's drawer) sends it as a job. Jonathan, 2026-11-28: every Claude call
   is batched but a single high-priority one ([`batches.py`](../src/stratamodels/batches.py)).
4. **Metrics** (`src/stratamodels/evals/metrics.py`): each knows which way is better. Text: WER, CER (normalised the same way every time).
   Faces: found, missed, verification AUC and TAR at 1 % FAR. Generic: exact match, JSON parse rate, failure rate, run time, peak VRAM.
5. **Statistics** (`stats.py`), the same everywhere: Wilson intervals for shares, item bootstrap for means and corpus rates, **paired**
   comparisons with the baseline (bootstrap interval, permutation p, exact McNemar for right/wrong), Holm's correction across candidates,
   Bradley-Terry with bootstrap intervals for blind human judgments, Cohen's kappa for a model judge's agreement with people, and an estimate of the items needed when a result is unclear.
6. **A decision per candidate**: *adopt* (the whole interval is on the better side, the gain reaches the minimum effect, every guard holds),
   *reject* (worse, too small, or a guard broken), or *unclear* (the interval includes no change; the report says roughly how many items
   would settle it).
7. **Blind judging** (the Judge tab) where no reference exists (pictures, captions, transcripts of real speech): two outputs for the same item,
   candidates hidden until answered. **Most different first**: `evals/similarity.py` scores how alike two outputs are (text: word and phonetic
   edit similarity; images: perceptual hash, structure, colour; anything else: JSON), pairs that say the same thing are never shown, and the
   unjudged pair that differs most comes next, so a judge's time goes where the candidates really disagree. A spec can name the kind
   (`similarity = "text" | "image" | "json"`).
8. **The write-up** (`./strata-models eval report NAME --out FILE`, or the Write-up tab), always in this order: Answer, Setup, Results,
   Compared with the baseline, Human judgments, Cost, Failures and worst items, What the numbers do not show (a person writes it), Decision and
   follow-ups (a person writes it), Method, Reproduce. Final reports go in the docs repo under `tech/code/strata-models/evals/`
   (private: they may name private items); the decision goes into `models.toml` with the report linked.

## Samples: candidates whose calls are dear
A candidate can run on a sample: `items = N` (the dataset's first N items; datasets are shuffled with a fixed seed when built),
`items = "<dataset>"` (the items of another dataset, e.g. the judged 20) or `items = ["id", ...]` (the items named: a slow model on the
hard cases only, e.g. SwinIR, over 2 h a clip, on the VHS face close-up). Items outside the sample are never run, so they are not failures.
Each candidate is compared with the baseline **on the items both have** (paired), so a sample gets the wider interval its size earns, and an
"unclear" verdict says how many items would settle it, while the full candidates keep their whole comparison. The guards hold a candidate
to the baseline's value on the same items. This is how cloud models on a plan's allowance stand in an eval: calls in proportion to what the
plan allows (cheap models on every item, dear ones on a few), recorded by `scripts/evals/record_cloud.py` and replayed by the `recorded`
runtime.

## Judged experiments and a second reader
- **`primary = "judged"`** decides by blind human judgment where nothing can be scored automatically (a voice, a picture): the Judge tab then
  offers only pairs with the baseline, and a candidate is adopted when it wins enough of them (ties count half): the Wilson interval of its
  win share must be clear of 50 % and the share at least 50 % + `min_effect`. Until then the decision says roughly how many judged pairs would
  settle it. Judgments count only while both outputs are current (a changed model, params or dataset makes new outputs).
  `[decision] pairs = "all"` offers every pair instead, for candidates that all beat one baseline and need ranking against each other
  (whole pipelines, `video-pipeline-vhs`): the decision against the baseline still uses the pairs with it, and the write-up's
  Bradley-Terry strengths rank the lot.
  `[decision] pairs = [["a", "b"], ...]` offers the named pairs and no others, for a preregistered experiment that asks about its
  contrasts only (`writing-pilot-*`: five contrasts among six candidates, not all fifteen pairs); model judges in `pairs = "all"` keep to
  them too. A candidate in no pair with the baseline gets no decision against it; the Bradley-Terry strengths still rank every candidate.
- **Culling**: a candidate with `judge = false` is in no new pair (people's or a model judge's) once the judgments so far put it clearly
  behind (its Bradley-Terry interval below the leaders', or it loses nearly every pair it is in). Its outputs, metrics and the judgments
  already made still count; only the Judge tab stops spending time on it.
- **`[score]`** names a second model that reads every output with a file (`role`, optional `model`, `params`): after a run, each output gets
  a `scored` reading (kept in the output, redone when the `[score]` table changes). `tts_wer` uses it: Whisper transcribes the speech back and
  the words are scored against the text that was to be spoken, an intelligibility guard for text to speech. `with = {param = "item.field"}`
  gives the scoring job fields of the output's own item: the denoise mixes send `reference = "reference.audio"`, the clean speech, so the
  `audio-quality` role can measure SI-SDR, PESQ and STOI against it (`denoise-audio-mix`). Without a reference the same role gives DNSMOS
  P.835 and SQUIM, learned estimates of what listeners would say (`dnsmos_*`, `squim_*` metrics).

## Model judges: a model's verdict beside a person's
People's blind judgments are slow to gather, so a spec can name **model judges** (`[[judges]]`, see `src/stratamodels/evals/judges.py`) that
judge the same pairs. Their verdicts are kept beside people's and **never counted as theirs**: a `judged` decision and the Judge tab's order
use people only. What the judges are for, for now, is measuring them: the analysis (and the write-up's **Model judges** section) gives each
judge's agreement with people on the pairs both judged (tie included), the same-winner share where both picked one, Cohen's kappa (agreement
beyond chance) and how often it gave the same answer with X and Y swapped. A judge that agrees well across experiments is the one to trust with
more later (pairs nobody has time for, or a first pass before people).
- **Ranking agreement**: many pairs are close calls where any answer is fair, so each judge also gets how alike it *orders* the candidates:
  Bradley-Terry strengths from the person's answers and from the judge's on the same pairs, compared by Spearman's rho (with a bootstrap
  interval over pairs), Kendall's tau-b and the places a candidate moves. A judge can differ on many close calls and still rank alike.
- **Looking at the differences**: on the Results tab, Model judges, *Show* lists every pair a judge answered differently from the person, with
  both outputs, each side's pick and the judge's reason. **Borderline: either is fine** marks the person's judgment (kept in its `detail`;
  POST `/api/evals/{name}/judgments/{id}/borderline`): that pair leaves the judge's agreement figures and counts as a tie in the ranking
  comparison. The person's own choice still counts in the experiment's results.
- **Kinds**, by what a judge must read: `text` (transcripts, captions, JSON) and `vision` (photo descriptions, generated pictures: it sees the
  item's pictures and the candidates'). Each kind is a registry role (`judge-text`, `judge-vision`) with its chosen model, picked like any model:
  by an eval, here on agreement with people. A judge may name another model serving the role to trial it. `audio` (`judge-audio`: cleaned
  sound, speech) hears the item's own recording, then X's and Y's, each as 16 kHz mono WAV (made once into `<data>/judges/audio/`): a local
  model whose projector hears (Qwen3-Omni-30B-A3B, Gemma 4 E4B, through llama-server's `input_audio`) or Gemini via the API (`gemini-3.8-flash-api`, inline audio; codex has no audio). 16 kHz is what these models hear anyway, so hiss above 8 kHz is for people to judge.
- **Cloud judges** (`cli = "codex"`, `model` the CLI's slug) call the vendor's own CLI on the plan, never its sign-in token
  elsewhere. Give a dear one a `limit`, like a sampled candidate. A judge that is also a candidate tends to prefer its own answers.
- `leave_out = ["name", ...]`: candidates a judge never judges. For a judge shown the reference when one candidate *is* the reference
  (the person's real reply in `writing-pilot-like`'s `closest` judge), which it would always pick.
- Which pairs: `pairs = "judged"` (default; the ones agreement is measured on), `"all"`, or `"baseline"` (each candidate against the
  baseline only: a scored eval with many candidates); `auto = true` judges each pair right after a person
  does. Run with `./strata-models eval judge NAME`, or POST `/api/evals/{name}/judges/{judge}/run`. A changed prompt, criteria, params or model
  makes a new judge, whose verdicts start again.
- **Against a metric**: in an eval decided by a scored metric, each judge is also scored against it (on each pair it judged, the output that
  scored better on that item is the right answer; a tie when equal), in the write-up's Model judges section. With `reference = false` the
  judge does not see the item's reference, so this measures it for items that have none.

## Written voice: drafts in a person's voice (`writing-pilot-send`, `writing-pilot-like`)
strata-voice's written-voice pilot (its `docs/written-voice.md`, step 2) asks which way of choosing examples makes Claude write replies
that sound like the person. strata-voice draws the tasks (40 real replies of the person's, from a held-out split: ten each of work mail, personal mail, direct chat
and, since 2026-12-02, long replies of 100 words or more, tagged `medium = "long"` with the medium they were written in as `form`) and writes each arm's
drafts; `strata-voice writing pilot export` writes them here as the dataset `writing-pilot` (item input: `task`, `context` the
conversation before the reply, `examples` the person's own messages in the medium; reference: `reply`, the reply sent) and the recorded
outputs of model `writing-pilot-v1` (`by = ["task", "arm"]`), so the drafts are judged without being written again. Both files are the
person's writing and stay in the data folder.
- Two experiments over the same outputs, one question each, because a judgment has one winner: would the person rather send it, and does
  it sound like them. The Judge tab shows the item's `context` above the pair; the reference is under `reply`, not `text`, so the Judge
  tab never shows it.
- Named pairs: the five preregistered contrasts (A3-A1, A3-A2, A4-A3, A1-A0, A3-R), 150 pairs per experiment, and since 2026-11-30
  the learnt arm A5 (strata-voice `writing pilot learn`) against A3 and against R, 60 more. Export A5 before this spec runs it: the
  recorded model has no A5 output until then. On 2026-12-01 A5 was redrafted in place with the person's measured layout (blank lines
  were a tell): its candidate gained the param `drafted`, which the recorded runtime ignores but the result key includes, so the new
  drafts are new results and verdicts on the old ones stop counting. A later redraft changes `drafted` again.
  The long replies (2026-12-02) add 10 items, so 70 pairs more per experiment; their arms learn from long pieces only, and nothing in
  the specs changes but the dataset's size. Read their results by the `medium` tag.
- Judges: `local` (the judge-text role's model, every pair, free) on both; on `like`, Gemini Flash through agy on each pair the person
  judges (another family than the Claude drafts), and `closest` (Jonathan, 2026-11-30): shown the real reply as the reference and asked
  which draft is closer in style, with R left out. All but `closest` have the reference hidden, which would give R away. The `like` judges' criteria name spacing (line breaks, blank lines, paragraph length) since 2026-12-01, so they judge every pair again.

## Pipelines: a step before the candidate
A candidate can run **stages** before its own job (`[[candidates.stages]]`: role, optional model, params, `input` template over the item's
fields, the `send` param that carries it, the `into` param its answer replaces, and `also`, item fields passed as they are beside it, such as
the `image` a vision model is shown with a text; a stage hands on its answer's text, or with `answer = "json"` its whole answer as JSON, for a
role whose answer is data, such as font-match's fitted words). The first use: a text model turns a short image prompt into a
detailed caption (`role = "text"`, `system_preset = "image-prompt-*"`, see `runtimes/presets/`), then the image model draws it.
- Each stage's output is cached under its own key, so candidates that share a first step run it once; stages run level by level, grouped by
  model, so a text model loads once and not once per item between pictures.
- The end result keeps every step under `pipeline` (sent, answered, model, run time). Its `latency_s` is all of the steps' run time together.
- **Blind judging shows only the end result**: the steps would tell the candidates apart. After a judgment the Judge tab unblinds the last
  pair with its steps; the **Outputs** tab (`GET /api/evals/{name}/outputs`) shows every candidate's output for every item with each step's
  input and output, and the write-up has a **Pipelines** section (words in and out, step time, examples).
- A failed stage fails the output (the error names the stage) without running the candidate's job.
- `forget` keeps shared stage outputs unless asked (`stages=True`).

## Video: judging upscalers and deinterlacers on crops
`video-enhance` outputs are MP4s at the asked size with `crops` (each of the item's `regions`, the same box of every candidate, enlarged
nearest-neighbour) and `stills` (PNG frames at fixed times, for `similarity = "video"`). The dataset builder (`scripts/evals/video_clips.py`)
also writes the source enlarged the same way, as the item's reference, so the Judge tab shows X, Y and the Source on one clock, and the region
chips switch all three to the face, the text or the stripes, where an upscaler's gains and inventions show; the whole frame is one chip away.
Every engine gets the same deinterlaced, cropped, square-pixel clip and the same finish, so a pair differs only in the enhancement.
Cleanup evals (`vhs-chroma-shift`, `vhs-chroma-cleanup`, `vhs-grain`) hold the upscale fixed (lanczos) and vary only the worker's `cleanup`
stage, one problem per eval; a winner is then given as `cleanup` to every upscaler's candidate. `vhs-smear` does the same for the
tape's horizontal trail after high-contrast edges (`cleanup.vs.desmear`, kernel from `scripts/evals/smear_kernel.py`).

`film-grain-look` asks about the last step of a reel, grain on top of the finished enhancement (Jonathan, 2026-12-07: subtle, so a low-definition tape reads as classier film). Grain is not a model, so it is a CPU engine of the same worker (`video-grain`, `workers/film_grain.py`) that works on one other candidate's finished output (`from`): the spec's `source` candidate is the enhancement (never judged), the `clean` baseline is the same engine at strength 0, and each grain candidate is made from `source` like it, so every judged output has had the same decode and re-encode and the pairs differ only in the grain. Three renderers from naive to physical: `gauss` (white noise), `shaped` (noise blurred to a grain size, weighted by the Boolean model's variance in linear light) and `boolean` (Newson et al. 2017, the model neural renderers imitate; about 4 s a 1080p frame on the CPU). `strength` is the std in 0..255 on mid grey for all three, so a pair differs in the look and not the amount. A winner moves into `strata_python.render` as an option, so strata-reels asks for it by setting; the eval stays here. The `boolean` renderer also runs in torch on the card (`video-grain-gpu`, `workers/film_grain_torch.py`, about 0.3 s a 768x576 frame at full resolution), which is what lets two candidates draw it without the coarser grid.

`video-enhance-vhs` answered its question (SeedVR2-3B adopted over plain lanczos), so `video-enhance-vhs-refs` asks the next
one against that answer: does a restorer too big for the 12 GB card beat SeedVR2-3B, judged blind on the same clips? Its
candidates run on Google Colab (LTX-2.5-22b IC-LoRA Restore and its identity-reference-image arm; SVFR face crops) and stand
in the eval as `recorded` outputs: `scripts/evals/colab_restore_pack.py` builds the upload pack (the clips prepared exactly as
the worker prepares them, the face clips' people's C4 references, a manifest), `scripts/evals/colab/ltx25-restore-colab.ipynb`
runs them per clip with checkpointing, and `scripts/evals/colab_ingest.py` gives each output the eval's own finish, crops,
stills and quality readings, with Colab's real seconds and peak VRAM (`scripts/evals/comfy_workflow_api.py` is the converter
that makes Lightricks' UI-format ComfyUI workflows runnable headless). A recorded candidate whose JSONL is missing fails — and
the failure caches — so the eval runs only once the outputs are home. A Colab winner cannot serve on the card: adopting it
means the archive's restore pass runs through the notebook, not a role switch (decided 2026-12-03).

## Shots: where a video cuts (`shots-spliced`)
`shot-boundaries` answers the cuts of a video as times; `shots-spliced` scores them against cuts that are known because the builder made them
(`scripts/evals/spliced_shots.py`): stretches of uncut camera files (the race footage: each file one continuous shot) are spliced end to end
at exact frame counts, so cut k is at the frames before it over the frame rate, with nobody marking anything by hand. Each item uses one
kind of cut, in `tags.kind`: `files` (another file: the easy cut), `far` (the same file at least a minute away) and `near` (the same file, 2
to 12 s away, forward or back: both sides show nearly the same picture, the cut a detector most often misses). A reference cut is found
when an answered cut lies within 0.5 s of it (the item's `tolerance_s` overrides), one to one, nearest pairs first: `cut_miss` (reference
cuts not found), `cut_false` (answered cuts matching none) and `cut_f1` per item, the primary. A missed cut is the costlier error for the
editor (two shots it cannot split), so read `cut_miss` beside F1. The spliced video is progressive, so deinterlacing is not compared here.
The first candidates tune the ffmpeg baseline (threshold, width); the rivals (2026-11-24) are TransNet V2 on the GPU and the CPU and
PySceneDetect's adaptive and content detectors, one venv worker (`workers/shots.py`, venv `shots`) that sees the same deinterlaced frames,
finds the same black stretches and applies the same minimum shot length as the baseline, so only the detector differs.

**On a real tape (`shots-vhs`).** Spliced race files have exact cuts but none of a tape's faults, so `scripts/evals/marked_shots.py` makes
a second dataset from one real tape whose cuts a person marked (a text file of frame numbers, kept with the tape in the data directory: it is
private). Each item is a window of the tape (`clip`), about 80 s, `tags.kind` `signal` where the picture comes or goes. Baseline: what
served before 2026-11-24, threshold 0.3 with no search for stretches with no picture.

**Subjective cuts** (later, role `cut-points`): where to cut inside one shot, which has no single right answer. Two ways to measure it: a
score from what the cut lands on (does it break a spoken phrase: word times from transcription; does it interrupt a movement: motion just
before and after the cut), and blind A/B judging in the Judge tab, two candidates' cuts of the same shot played side by side
(`primary = "judged"`), with the score checked against people's choices like a model judge.

## Diarization: who spoke when on a tape (`diarize-vhs-mix`, `diarize-vhs`)
`diarize` answers each voice's turns (`turns: [{start, end, speaker}]`, voices anonymous); both evals score them with the **diarization error
rate** (`der`, the primary): missed speech, false alarm and confusion over the reference speech on a 10 ms grid, after the one-to-one mapping
of answered to marked voices that agrees most (Hungarian), overlap scored and no collar, as DiariZen, pyannote and Nemotron report theirs
(an item's `collar_s` adds one). Its parts are `der_miss`, `der_false` and `der_confusion`, and `speaker_count_err` says how many voices an
answer is out by. Nobody tells the candidates how many voices there are, since an archive does not know.
- **`diarize-vhs-mix`** (`scripts/evals/diarize_mix.py`): conversations of 2-5 LibriSpeech readers with known turns (gaps, one turn in six
  overlapping the last, each voice at its own level), each heard clean and through a simulated VHS soundtrack (120 Hz-6 kHz, wow and flutter,
  soft clip, hum, tape hiss from `--noise-files` or pink noise). Read `tags.channel` apart: the gap is what the tape costs a model. Read
  speech has no children, laughter or crosstalk, so this one ranks the models but does not decide.
- **`diarize-vhs`** (`scripts/evals/marked_speakers.py`): windows (about 2 min, edges moved into silence) of one real tape whose turns a
  person marked by ear in Audacity (a label track: `start<TAB>end<TAB>who`; `?` marks what nobody could make out, not scored). `draft`
  turns any candidate's answer into a label track to correct, which is quicker but leans the reference to that candidate: the builder's
  `--drafted-by` puts its name in the dataset's description. Private: the tape and the labels stay in the data directory.
- The candidates (2026-11-30, from voice-research `spoken-speaker-recognition.md`): pyannote community-1 (baseline), DiariZen-Large-s80-v2,
  Nemotron 3 Diarization at its offline settings. Each engine is given the same 16 kHz mono WAV of the clip.
- **First run (2026-11-30, `diarize-vhs-mix` 9f08de77ba18: 30 conversations, hiss cut from real tapes, every item answered)**:

  | candidate | DER | clean | vhs | confusion | s an item | minus pyannote, points [95 %] |
  |---|---|---|---|---|---|---|
  | pyannote community-1 | 10.9 % | 11.4 | 10.4 | 4.5 % | 3.9 | |
  | DiariZen-Large v2 (batch 8) | 11.7 % | 11.7 | 11.8 | 2.6 % | 6.8 | +0.9 [-0.6, +2.3] |
  | Nemotron 3 (offline) | 6.3 % | 5.5 | 7.0 | 0.0 % | 0.7 | -4.6 [-5.9, -3.4] |

  Nemotron 3's gain is almost all confusion (it gives the speech it hears to the right voice) and holds on the simulated tape; the eval's
  verdict is adopt, at about 1 GB of GPU. DiariZen is not told apart from pyannote. Read speech still: the role keeps pyannote until
  `diarize-vhs` (a marked stretch of a real tape) agrees. DiariZen's own batch of 32 ran out of memory past about 93 s, hence `batch_size` 8.

## Audio stem separation: speech, music and SFX (`separate-audio-mix`)
`separate-audio` splits a soundtrack into 24-bit 48 kHz mono FLACs for `speech`, `music`, `sfx`, and `residual` (`speech + music + sfx + residual == mix` at ~119.4 dB reconstruction SNR).
- **`separate-audio-mix`** (`scripts/evals/separate_audio_mix.py`): 18 synthetic 12 s scenes from LibriSpeech `test-clean` (speech), MUSDB18 test accompaniment (`drums + bass + other`, zero vocals), and ESC-50 (environmental SFX), across `all3` (12 scenes), `speech_sfx` (3), and `speech_music` (3), each heard `clean` and through a simulated `vhs` channel (36 items total).
- **First run (2026-12-02, `separate-audio-mix` e1175987db9b, 36 items, 0 failed across all 5 candidates, RTX 3060 12 GB)**:

  Clean channel (18 items — `vhs` adds time-varying wow/flutter that shifts samples out of phase with un-warped clean references, pulling SI-SDR negative for every model):

  | candidate | mean SI-SDR | speech | music | sfx | speech leak in sfx | speech leak in music | RTF | peak VRAM |
  |---|---|---|---|---|---|---|---|---|
  | `bandit-v2-eng` | **11.82 dB** | **16.32** | 9.65 | **7.32** | **-43.58 dB** | **-37.70 dB** | 0.50× | 5.8 GB |
  | `bandit-v2-multi` | **11.67 dB** | **16.09** | **9.72** | **7.18** | **-42.16 dB** | **-37.27 dB** | **0.48×** | 5.8 GB |
  | `tiger-dnr` (baseline) | 10.24 dB | 14.11 | 7.24 | 6.84 | -39.06 dB | -37.08 dB | 0.76× | 1.0 GB |
  | `demucs-dfn3` | 5.73 dB | 13.14 | 5.03 | -3.53 | -22.06 dB | -34.24 dB | 0.19× | ~2.5 GB |
  | `mossformer2-sep` | -6.20 dB | 13.19 | -40.00 | 1.37 | -20.69 dB | -60.00 dB | 0.04× | ~1.5 GB |

  Across all 36 items (clean + VHS), `bandit-v2-eng` (+0.71 dB, Holm p=0.047) and `bandit-v2-multi` (+0.55 dB) beat `tiger-dnr` significantly on speech (+1.12 / +1.01 dB, p<0.001), music (+1.75 / +1.58 dB, p<0.001), speech leakage into SFX (-3.34 / -2.51 dB, p<0.001), and speed (~1.6× faster). Both non-CASS baselines (`demucs-dfn3` and `mossformer2-sep`) leak +17–19 dB more speech into SFX, quantitatively confirming `strata-360`'s finding that denoiser-subtraction cannot replace a 3-stem CASS model. Default role set to `bandit-v2-multi` (multilingual, within 0.15 dB of `bandit-v2-eng`); `tiger-dnr` remains for 1 GB VRAM budgets.
  Note: `facebook/sam-audio-small` was skipped (manual HF gating + ~12 GB bf16 VRAM footprint).

## Overlapping speech separation (`separate-speech-mix`)
`separate-speech` splits a 2-speaker overlap window into two 24-bit 16 kHz mono FLACs (`sources: [src0, src1]`), replacing `diarize.py`'s time-masking on overlap segments.
- **`separate-speech-mix`** (`scripts/evals/separate_speech_mix.py`): 20 LibriSpeech `test-clean` speaker pairs mixed at -3, 0, +3 dB SNR (5 s each), heard both `clean` and `noisy` (+10 dB ESC-50 residual ambience simulating Stage-1 output) — 40 items total. Scored with permutation-invariant `pit_si_sdr`, `pit_si_sdri`, `min_si_sdr`, and `crosstalk_db`.
- **First run (2026-12-02, `separate-speech-mix` 8fd73409aadd, 40 items, 0 failed across all 5 candidates, RTX 3060 12 GB)**:

  | candidate | PIT SI-SDR (all) | clean | noisy | min-speaker (all) | crosstalk (↓) | RTF (↓) | peak VRAM |
  |---|---|---|---|---|---|---|---|
  | `tiger-speech` | **11.57 dB** | **14.28** | 8.86 | **10.09 dB** | -28.07 dB | 0.10× | **0.28 GB** |
  | `sepformer-wsj02mix` (8 kHz) | 10.98 dB | 13.52 | 8.45 | 8.99 dB | -30.25 dB | **0.05×** | 0.30 GB |
  | `mossformer2-ss-16k` | 10.67 dB | 11.16 | **10.19** | 8.36 dB | **-43.52 dB** | 0.19× | 0.48 GB |
  | `sepformer-whamr16k` | 8.53 dB | 8.98 | 8.09 | 7.17 dB | -26.80 dB | 0.07× | 0.47 GB |
  | `speech-passthrough` (baseline) | -0.38 dB | 0.05 | -0.80 | -2.23 dB | +0.02 dB | 0.015× | 0.0 GB |

  `tiger-speech` wins overall (+11.95 dB over time-masking, 14.28 dB clean, 10.09 dB min-speaker, full 16 kHz, 0.28 GB VRAM, 0.10× RTF). `mossformer2-ss-16k` is the noise-robust & ultra-low-crosstalk standout: it barely degrades under +10 dB background noise (11.16 → 10.19 dB, beating `tiger-speech` by +1.33 dB on `noisy`) and suppresses crosstalk to **-43.5 dB**. Default role set to `tiger-speech`; `mossformer2-ss-16k` is recommended when residual background noise is high.
- **Pipeline order check (diarizing raw mix vs Stage-1 `speech` stem, 10 × 25 s multi-speaker scenes with -3 dB music + -4 dB SFX)**:
  - `nemotron-3-diarization` on **raw mix**: **13.75% DER** (0.11% confusion, 0.00 speaker count error) vs on `bandit-v2-multi` speech stem: **23.91% DER** (8.44% confusion).
  - `pyannote-community-1` on **raw mix**: 40.42% DER vs on `bandit-v2-multi` speech stem: 35.77% DER.
  - **Takeaway (mirrors `strata-360`'s Whisper finding)**: run **Nemotron 3 diarization on the raw soundtrack** for timestamps, run **`separate-audio` (`bandit-v2-multi`) in parallel** for stems, then mask/separate per-speaker tracks from the `speech` stem (using `separate-speech` on overlap spans).

## Speaker identification embeddings (`speaker-embedding`)
40 LibriSpeech `test-clean` speakers enrolled with 1 clean utterance (simulating a `strata-voice` studio profile) and queried across 5 conditions (`clean`, `vhs`, `short1.5s`, `raw_mix` with -3 dB music + -4 dB SFX, and `bandit_speech` = Stage-1 `bandit-v2-multi` speech stem), RTX 3060 (2026-12-02):

| model (dim) | clean EER / Top-1 | vhs EER / Top-1 | short1.5s EER / Top-1 | raw_mix EER / Top-1 | bandit_speech EER / Top-1 | peak VRAM |
|---|---|---|---|---|---|---|
| **`titanet-large` (192-d)** | 0.64% / 100% | 1.89% / 97.5% | **1.25%** / **98.8%** | **0.77%** / **95.0%** | **0.38%** / **100.0%** | 4.09 GB |
| `wespeaker-resnet34-lm` (256-d) | **0.45%** / 100% | **1.25%** / **98.8%** | 2.50% / 97.5% | 5.00% / 90.0% | 5.00% / 90.0% | **0.18 GB** |
| `ecapa-voxceleb` (192-d, prev default) | 1.25% / 100% | 2.50% / 97.5% | 1.25% / 98.8% | 5.00% / 95.0% | 5.00% / 90.0% | 5.94 GB |

`titanet-large` delivers the widest same-vs-different cosine margin across every condition (`+0.505` to `+0.710`), cuts EER **13×** on Stage-1 separated speech (`0.38%` vs `5.00%`, **100% Top-1**), and actually *improves* when fed BandIt v2's `speech` stem (`0.77% → 0.38%` EER). Promoted to default for `[roles.speaker-embedding]` (drop-in 192-d replacement for `ecapa-voxceleb`, reusing `diarize-nemo` venv). `wespeaker-resnet34-lm` stays available for ultra-low VRAM (0.18 GB) or VHS-only workloads.

## OCR: which cleanup and which reader on hard book pages
`ocr-pages` (`evals/specs/ocr-pages.toml`, built by `scripts/evals/ocr_pages.py` from strata-scan or a folder of PNGs) is ten hard pages of
two public-domain books (title pages, display-type adverts, small capitals, italics, footnotes, a grey 1828 scan) with their text typed by
hand from the page (`scripts/evals/ocr_pages/<item>.txt`). The item's only input is `image` (the dpi is in the PNG), so Tesseract and a
vision-language model read the same thing; `cer` decides, `wer` is context, and `tags.hard` breaks the report down by what makes a page hard.
- **Before OCR**: Tesseract candidates differ only in `clean` (steps of `runtimes/pageclean.py`: flatten, contrast, sharpen, denoise, otsu,
  adaptive, upscale) and `psm`.
- **Instead of OCR**: a vision-language model (`ocr-read-v1`) transcribes the page; it gives text but no boxes, so it is a candidate only.
- **After OCR**: a pipeline whose first stage is Tesseract (`into = "prompt"`) and whose candidate is a vision-language model with
  `ocr-correct-v1`, which corrects the OCR text against the page.
- **Judging OCR without a reference**: three vision judges (qwen, gemma, Gemini through agy) see the page and two transcriptions with the
  reference hidden (`reference = false`), each candidate against the baseline (`pairs = "baseline"`). The analysis scores each judge
  against `cer` (the right answer on a pair is the transcription with fewer errors), so the judge that agrees best can rank settings on the
  pages nobody has typed.
Ten items are few: expect "no clear difference" on small effects, and read the per-tag rows before changing strata-scan's defaults.

## Page rebuild: how close a rebuilt PDF gets to the cleaned page
The `page-build` role (`runtimes/pagebuild.py`, CPU) draws a page description (strata-python's `strata_python.pages`, the renderer
strata-scan prints with) as a PDF with real text, plus its raster at the scan's dpi; it only draws, so every candidate of a page-rebuild
eval differs in what fills the description (Tesseract's boxes, a layout model, a vision model's JSON, `font-match`'s fitted faces). The
baseline is the plain overlay: `ocr` given instead of `page`, one block per Tesseract block, each line one roman span in Times.
The reference is the cleaned page as a description (`reference.page`, boxes in scan pixels). Layout is scored by `block_f1` and
`figure_f1` (parts matched at IoU 0.5, greedy, each once; a block split into two or more pieces, or blocks merged into one, match nothing whatever the IoU), `role_acc` (right role among the
blocks found) and `order_tau` (Kendall's tau of the reading order of the blocks found); text by `cer_exact` on the text read back from the
PDF. Separate evals per stage (layout, text, style, figures, whole page): see the tracking issue jburnhams/strata-models#67.

`page-layout` (`evals/specs/page-layout.toml`, built by `scripts/evals/page_layout.py`) is the first of these evals: ten whole pages of the
two books (Ward 1874's title page, dialogue and two pages of advertisements; Collier 1828's chapter openings, prose, footnotes and a sonnet)
with their layout labelled by eye in `scripts/evals/page_layout/pages.toml` (86 blocks, 12 ornaments and rules; the conventions are at the top
of that file and in preset `page-layout-v1`, so a reader is told the same rules it is scored by). Each item's input is the scan (`image`)
and Tesseract's reading of it (`ocr`, psm 3, as strata-scan reads pages). The baseline draws the `ocr`; each vision-model candidate is a
pipeline whose stage answers preset `page-layout-v1` (schema-checked JSON: blocks in reading order with boxes in thousandths, roles and
lines; figures) `into = "layout"`, which page-build draws in the picture's pixels. `page_ink_f1` compares page-build's raster with the scan
inside the reference text blocks (borders, stamps and show-through count for nobody).

The `*-fix` candidates do for layout what `tesseract-*-fix` does for OCR text: a page-build stage numbers Tesseract's lines (`list_lines`: number,
Tesseract's block, box in thousandths, text; a line is split where its words stand more than 1.5 line heights apart, so a running head and its
folio part) `into = "context"`, a vision model sees them beside the page (`also = ["image"]`, preset `page-layout-fix-v1`, which pastes a
text `context` in as it is) and answers which lines make each block, with roles and figures, `into = "groups"`, and page-build draws
Tesseract's own lines in those blocks. Grouping the lines by the labels themselves scores block_f1 97.6 % (the ceiling of the approach: the
rest is lines Tesseract never read), against 84 % before the split. psm 3 stays: the settings best for OCR text find fewer blocks (block_f1
psm 4 67 %, flatten 64 %, flatten + psm 4 63 %, against 77 %).

The default (2026-11-23): the `page-build` role runs model `pagebuild-opus-layout`, whose option `group = "claude-opus-5-5-api"` makes a job
that sends a plain `ocr` answer and the picture do the opus-fix-v2 steps itself (list the lines, ask Opus with page-layout-fix-v2, draw in its
blocks): block_f1 96.5 % on the 20 pages against Tesseract's 64 %, about 3 cents a page. A failed call draws Tesseract's blocks and says why in
the answer's `grouper`. The eval candidates name model `pagebuild` (draws only), so their baselines and stages are unchanged.

`page-rebuild` (`evals/specs/page-rebuild.toml`, the page-layout dataset) puts the stage winners together and asks what each is worth to the
whole page, as a ladder: `tesseract`; `layout` (Sonnet regroups Tesseract's lines, page-layout-fix-v2); `layout-text` (+ Haiku corrects
each numbered line against the page, preset page-text-fix-v1, answering only the lines it changes, `{lines: [{n, text}]}`, given to
page-build as `texts`); `layout-text-type` (+ a font-match stage over the page's Tesseract words with Sonnet's shortlist, `answer = "json"`
into `font_fit`: each word set in the fitted face and style where it was measured, a corrected line with other words keeping the fit's face
and size, spaced to its box); `full` (+ `snap`: sizes within 10 % of their block's median take it, each word's width kept; `styles`: words
fitted bold or small capitals, which a word-by-word fit to worn print calls now and then, set in roman; `crop`: figures cut from the scan,
paper whitened; `rules`: the scan's long thin straight lines near the print, the border and the rules page-layout-fix-v2 leaves out, cut
from the scan as figures); and `full-opus` on Opus's layout. The primary metric `page_ink_all` reads ink over the whole printed area (the
labelled blocks and figures, grown by 6 % of the page, so the border counts and the book's edge beside the leaf does not); `page_ink_f1`
the text blocks alone. Text metrics (`cer_exact`, `wer_bag`, on the text read back from the PDF) need a reading of each page:
`scripts/evals/ocr_reference.py --pages <data>/evals/page-layout` has Opus read the pictures (about $0.03 a page, kept beside them in
`text/`), and page_layout.py adds them as `reference.text`. Tried here on three pages with layout from the labels, fonts from a three-face
shortlist (2026-11-23): page_ink_all 42 % to 72 % (Collier verse), 43 % to 85 % (Ward dialogue, its border drawn) and 30 % to 59 %
(Ward advertisement in display faces, which no single face fits).

## Files in candidate params
A candidate's params may name a file under the service's data folder as `"{data}/..."` (the runner's voice for the cloning TTS
candidates, for one), so a spec in this public repository names no machine's paths. `{data}` is filled in when each job is made, so the
result key, and with it every cached output, is the same as with the full path.

## Made from other candidates
A candidate may name `from = ["a", "b"]`: its job gets those candidates' output paths for the same item as `sources`, so a refinement of
an upscale (back-projection, a blend) is judged like any candidate without running the upscalers again. It runs after them in the same run,
waits (is not run, is not a failure) while any source is missing or failed, and its key includes theirs, so a new source output makes it
anew. One level only: a source may not itself be made from others.

## Fonts: which face a scanned block was printed in (`font-match`)
The role (`runtimes/fontfit.py`, CPU) sets a block's words, from Tesseract's boxes, in a candidate face and searches size, width (hscale),
tracking and weight to make the rendering's ink agree with the scan's (`evals/ink.py`: F1 with a pixel or two of tolerance); each word then
keeps the style that fits it, and the face that agrees best wins. Faces are open period fonts fetched from Fontsource (every Google Fonts family and more; a few, such as Century
Schoolbook and Latin Modern, from CTAN), listed in `runtimes/fonts.toml` (74 in 10 classes after Vox-ATypI with the 19th-century display kinds apart: modern, fat face, Clarendon, slab, grotesque, decorated...).
- **Dataset** (`scripts/evals/font_match.py`, from archive.org, no strata-scan needed): 38 real blocks of Ward 1874 and Collier 1828
  (`font_match/regions.toml`, class and style labelled by eye) and 30 synthetic blocks, the books' text set in a known catalogue face and
  printed badly (ink spread or starved, paper tone, noise, blur, tilt). Period type mostly exists in no font file, so real blocks are scored
  by ink and by class (`font_close`: 1 the same class, 0.5 a neighbour), and the synthetic ones by exact face (`font_top1`, `font_top3`) and size.
- **Candidates**: `naive` (Tesseract's boxes in Tinos, each word stretched to its box: what a rebuild does without the role), `exhaustive`
  (every face: a quick screen, then the full fit of the best 6), a vision model's shortlist then the fit (`qwen-fit`, `gemma-fit`,
  `flash-fit`, `haiku-fit`, `sonnet-fit`, `opus-fit`; preset `font-propose-v1` lists the catalogue), and the shortlist alone (`*-only`, `mode = "measure"`:
  its first face sized from the measured x-height), which shows what the fit adds.
- `ink_f1` decides against the baseline, but the fit maximises it, so compare the fitted candidates with each other on it and read
  `font_top3` and `font_close` beside it: a shortlist that keeps both against `exhaustive` in less time is the one to adopt.
- Model judges see the block and two renderings and pick the one whose type looks more like the print; the analysis scores them against
  `ink_f1`.
- Chosen (2026-11-23, Jonathan, from the 2026-11-15 trial): Claude Sonnet's shortlist, then the fit. The role does both itself: the
  `fontfit` model's `propose` option names the proposer, asked whenever a job gives no candidates (`propose = false` turns it off, as
  `exhaustive` does); if the call fails, every face is screened instead.
- Before the role is deployed, `scripts/evals/font_match_trial.py` runs the same candidates with the stages through the running service and
  the fit in its own process.

## Pictures in books: what kind each is, and line art as SVG (`image-kind`, `vectorise-plates`)
Two roles for strata-scan's pictures (2026-11-28, Jonathan: "detect which images are drawings, not photos, then vectorise"), with one
dataset builder, `scripts/evals/book_pictures.py`: the figures and picture pages strata-scan cut from Ward 1874, Collier and Cruikshank 1828
and Speaight's history, labelled by eye in `scripts/evals/image_kind/labels.toml` (a book, a page and the picture's shape, so it matches the
files of any export of the same books; who labelled and why a kind was hard are kept beside each).
- **`image-kind`** (`runtimes/imagekind.py`): 20 kinds, each in one of three groups. `illustration` (line drawing, engraving, wood engraving,
  woodcut, hand-coloured, lithograph, colour print, tonal drawing, painting, diagram, ornament, silhouette), `photo` (photograph, halftone),
  and `other`, for what is neither (pattern, binding, handwriting, stamp, text, blank): a marbled endpaper or a spine is not a picture to
  sort into photo or drawing, and a crop that is mostly a page of type says the crop is wrong. The kind is how the picture was made, not how
  the book printed it (a halftone of an engraving is an engraving). `line_art` marks the kinds a tracer redraws exactly. Engines: `rules`
  (numpy: tone, colour apart from the paper's tint, a halftone screen's spectral peak, edges), `clip` (zero-shot open_clip, three
  caption-like prompts a kind, on the CPU) and `vlm` (any vision-language model with preset `image-kind-v1`, its schema the kinds). The eval
  decides on `group_right`; `kind_right`, `line_right` and the macro F1s beside it, as the books are mostly engravings.
- **`vectorise-plates`** (`runtimes/vectorise.py`): 30 of those pictures, a spread of kinds. Engines: `potrace` (the paper flattened
  without whitening a woodcut's solid black, enlarged, cut at Otsu's threshold or a share of the way from ink to paper, traced by the
  potrace command), `potrace-tones` (stacked greys), `vtracer` (colour clustering, in-process), `lines-colour` (VTracer's washes under
  potrace's ink), and four that ask a model: `llm` (the model writes the SVG; `refine` shows it the picture beside its drawing and takes
  its correction), `llm-plan` (the model picks the tracer and its settings), `llm-colour` (the model draws the colour washes under potrace's
  ink; a picture with no colour skips the call) and `llm-clean` (the model tidies a trace under 60 KB). An answer is an SVG file and its
  rendering at the picture's size (`path`), which the Judge tab shows. No reference exists, so the drawing is scored against the picture
  with its paper made white (`evals/vector.py`): `vec_ink_f1` (lines, 1 px tolerance), `vec_ssim` (the look at reading size), `vec_tone`
  and `vec_colour` (light, dark and colour in their places at an eighth of the size), `vec_kb` and `vec_nodes` (what the file costs). People
  decide (`primary = "judged"`); a model judge (Opus through agy) stands beside them until it is measured.
- **Running them beside the live service**: `strata-models eval run NAME --local` runs the jobs in the CLI's own scheduler on a database
  of its own (`STRATAMODELS_DATABASE_URL=sqlite:///...`), refuses any model with vram, and sends the models a job's model asks in turn (a
  `vlm` reader, an `llm` drawer) to the service as jobs (`runtimes/delegate.py`), so the card stays the service's and cloud spend is in its
  ledger. That is how a branch's new roles are measured before they are deployed.
- Not candidates, and why: autotrace's centreline mode (no maintained package; Inkscape 1.x's centreline trace is the same idea, worth a
  try for handwriting), StarVector, OmniSVG and InternSVG (trained on icons and emoji, 1 to 8 B parameters on the GPU the rebuilds use;
  published fidelity on complex pictures far below VTracer's), VectorArk (CVPR 2026, code not released), LIVE and DiffVG optimisation
  (minutes a picture on the GPU for a few hundred paths, where an engraving has tens of thousands of strokes).

## The engraving programme: corpus, native metrics, specialist candidates (P1–P3)

The vectorisation research programme (the uploaded proposal of 2026-12-03) runs in three library phases beside the `vectorise-plates` eval, so its corpora and scores stay comparable and reproducible. Nothing here is a served role yet: the phases are scripts over pinned manifests, the deterministic backends' answers are reproducible, and the harness arms call them over MCP when the programme reaches P4.

- **P1, the corpus** (`evals/engraving_corpus.py`, `scripts/evals/engraving_corpus.py`): `schema_version = 1` item manifests with explicit artwork/scan rights and provenance; observation/evaluation separation enforced structurally (`strip_evaluator_only`, `verify_no_leakage`: agent runners never see the exact SVGs or stroke metadata); grouped `engraving-dev`/`engraving-test` splits by `(work_id, page_locator)` so neither multi-figure pages nor diagnostic crops straddle splits, with the historical Punch & Judy pilots pinned to dev; source-native crops (1:1 scan pixels); and a deterministic `Synthetic-Geometry` suite (6 archetypes × clean/degraded with exact vector ground truth, from tapered curves to a merged-black shadow).
- **P2, the native metrics and tuned baselines** (`evals/engraving_metrics.py`, `scripts/evals/engraving_baselines.py`): fidelity at the picture's own pixel grid, reporting missing and extra ink separately (a tracer that keeps every speck has perfect recall and poor precision), edge distances, ink ratio and 4x enlargement clarity, complexity as raw/gzipped bytes and nodes, and — where the exact drawing is known — a `gt_*` score against the ground truth, so copying scan defects is penalised there. Potrace and VTracer were tuned on the dev grid first: the selection (`tuned-fidelity` s3 o0.2, `tuned-compact` s1 t0.5 u8, `default` s2) is what every later candidate is compared against.
- **P3, the specialist candidates** (`evals/engraving_specialists.py`, `scripts/evals/engraving_specialists.py`): three deterministic backends, each with graceful fallback (ink nobody claims keeps its conventional contour — a potrace trace at the picture's native pixels, not the tuned scale-2 baseline; adopted structure is accepted only when it does not materially lose ink, so the worst case degrades toward a plain trace, never a broken picture):
  - `hatch_svg`: globally-clustered regular hatch families (a floating family with no border is still found; a cross-hatch yields one family per direction), each line a measured-width cubic centreline that keeps its curvature, in its own `<g id="hatch-family-N">`.
  - `strokes_svg`: junction-split, collinear-merged centreline strokes with measured widths; a crossing's tie may split one bar into arms, and the arms are fitted as their own strokes rather than discarded.
  - `hybrid_svg`: the deterministic selection baseline the agent has to beat — per component, the trace, the fitted strokes and any family lines covering it compete by *measured* local fidelity; a candidate within tolerance of the best is admissible and the fewest nodes wins, so structure is adopted only when it does not materially lose ink.
  - `residual_report` (`evals/engraving_metrics.py`): §13.1 classification of what a candidate misses or invents (explained boundary, incidental noise, missing structure, excess geometry, ambiguous), per component — the diagnostic that says why two equal-F1 candidates differ.

    uv run python scripts/evals/engraving_specialists.py --corpus /tmp/engraving_corpus_p1 --out /tmp/engraving_specialists_p3

  First dev benchmark (58 items, 2026-12-03): `hybrid-select` holds `potrace-default`'s fidelity (mean F1 0.999 against 1.000) with 43% fewer gzipped bytes (9.6 KB against 16.7) and zero unexplained residuals, while `potrace-tuned-compact` reaches 8.4 KB only by deleting real ink (9.8 missing-structure residuals per item); on `parallel-hatch-curved` the hatch backend draws the family in 68 nodes where the tracer needs 122. The specialists cost ~2.7 s an item against potrace's 0.1 s — the agent-routing question (P4) is whether that spend goes where it pays.

## One-shot code review: which model and prompt finds the bugs (`review-oneshot`, `review-oneshot-file`)
Jonathan, 2026-12-08: strata-agent's agentic PR reviewer found 0 of 16 of CodeRabbit's Major findings on the first commits of three PRs (Gemini 3.8 Flash, $0.98 and 110 tool calls)
and takes minutes a PR, so models and prompts cannot be compared in it cheaply. This asks the narrower question first: give a model the diff once and see whether it finds the bug.
- **Datasets** (`scripts/evals/review_oneshot.py`, needs `gh`; run it on the machine whose data folder holds the datasets): every Critical or Major inline comment CodeRabbit left on
  a merged PR of the four strata repositories, on the commit it reviewed (`original_commit_id`), with the diff from the PR's base to that commit, new-file lines numbered, and the
  PR title and description. `review-oneshot-full` is one item per (PR, commit): the whole diff, every such comment as a reference bug (`reference.bugs`: path, line, end_line, title, body).
  `review-oneshot-file` is one item per (PR, commit, file): only that file's diff, the "partial diff" case where the reviewer is told where to look. Items over 100,000 characters (about 28k tokens) are left out, and comments on deleted lines (their number is in the old file). The `-small` datasets (`review-oneshot-full-small`, `review-oneshot-file-small`) keep the items of at most 36,000 characters, which the local candidates (16k-token window, 3k answer) can read, and name them in their `items`. First build (2026-12-08): 20 full items with 40 bugs (12 items and 17 bugs in the small set), 27 file items with 40 bugs. Thin evidence: read intervals before differences.
- **Role `text`, presets `review-oneshot-v1` to `-v4`** (answer `{findings: [{path, line, title, body}]}`, grammar-constrained locally; v3 and v4 add an `analysis` field first):
  v1 plain, v2 a checklist (bad input, concurrency and retries, failure half-way, contracts, security), v3 analysis first, v4 analysis first and every plausible defect (recall over precision).
- **Metrics**: `bug_recall` (bugs a finding sits on: same file, within 10 lines of the bug's lines, over the known bugs; a ratio over the run, so a diff with five bugs counts five),
  `bug_file_recall` (same file, any line: looked in the right place), `findings_n` (findings per diff: the noise; also a guard, at most 3x the baseline), `parsed`, cost and time.
  A failed job or an answer that is not that JSON is a miss. Matching is by file and line, with no judge model, so a finding that describes the bug at another line scores a miss
  and a finding on the right lines that describes something else scores a hit: read the Failures and worst items, and check hits by hand before a decision.
- **Candidates**: Gemini 3.8 Flash (what the reviewer runs on today) with each prompt, then the checklist prompt on Flash-Lite, Claude Haiku and Sonnet (40 items each, batched),
  and three local models. No `gemini-4-argon-api`: a large paid model needs a stated reason. Run: `./strata-models eval run review-oneshot`; `review-oneshot-file` is the same
  candidates on the file datasets. The decision feeds strata-agent's `review_model` and prompt, and tells whether the agentic loop adds anything over one read.

## Colour: the per-shot fix on a tape (`colour-neutralise`), measured
The fix exists to give a flat, consistent picture for a look (a LUT) to sit on, so it is not judged by eye (Jonathan, 2026-12-08: "looks better"
is the wrong question); `scripts/evals/colour_neutralise.py` measures it. The rule, fixed before scoring: **eligible** if the mean share of
clipped pixels is at most 0.5 point above no fix and no shot is more than 3 above; then a **score** (lower better), the mean of the chroma left
on things that are white or grey, the spread of one surface's colour across the shots it is in (both marked by hand, relative to no fix), and
1 minus the share of an injected cast or level shift the fix removes; ties within 0.02 go to the setting that moves the pixels least. The
manifest (frames, marked patches) is private; the script says its shape. The arithmetic stands in for ffmpeg's filters while comparing many
settings, and the finalists are then read off real renders.

## Rules of thumb
- **External apps pushing evals over HTTP**: apps with multi-turn or app-local pipelines (`strata-agent`, `strata-voice`, etc.) can upsert datasets via `PUT /api/evals/datasets/{name}`, specs via `PUT /api/evals/{name}/spec`, and pre-computed candidate outputs via `PUT /api/evals/{name}/outputs/{candidate}` without touching `<data>/` or `models.toml`; analysis, reports, and blind judging work immediately.
- Compare on the same items, always; never compare numbers from two datasets or two dataset versions.
- One primary metric. Others are guards or context; they do not decide.
- A difference whose interval includes zero is "no clear difference", not "slightly better".
- Change the dataset, not the method, when results look wrong; then the version changes and the old report stays true for the old version.
- Keep failures in: a failed job is all errors for a rate and wrong for a share, never dropped.
