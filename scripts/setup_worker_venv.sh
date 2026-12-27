#!/usr/bin/env bash
# Make the venv a venv-worker model runs in: <models>/venvs/NAME (models dir: STRATAMODELS_MODELS, default ~/models). Needs uv (and git, curl).
#   scripts/setup_worker_venv.sh kokoro|chatterbox|qwen3-tts|whisper|asr-cohere|dfn|clearvoice|resemble|audio|audio-quality|music-beat-this|speaker|video|seedvr2|flashvsr-plus|keep|vapoursynth|ocr|shots|diarize-pyannote|diarize-diarizen|diarize-nemo|separate-tiger|separate-bandit|separate-demucs|recognise|sfx-moss|sfx-stable-audio|geocalib
# Each pins what its model needs; they are kept apart from the service's venv on purpose (Chatterbox wants torch 2.6, for one).
set -euo pipefail
name=${1:?give the venv name: kokoro, chatterbox, qwen3-tts, whisper, asr-cohere, dfn, clearvoice, resemble, audio, audio-quality, music-beat-this, speaker, video, seedvr2, flashvsr-plus, keep, vapoursynth, ocr, shots, diarize-pyannote, diarize-diarizen, diarize-nemo, separate-tiger, separate-bandit, separate-demucs, recognise, sfx-moss, sfx-stable-audio or geocalib}
models=${STRATAMODELS_MODELS:-$HOME/models}; venv=$models/venvs/$name
TORCH_INDEX=https://download.pytorch.org/whl/cu128   # CUDA 12.8 wheels: they bring their own CUDA libraries, any recent driver runs them
py=3.12
fetch() { [ -f "$2" ] || { mkdir -p "$(dirname "$2")"; curl -fSL --retry 3 -o "$2.part" "$1" && mv "$2.part" "$2"; }; }   # url file: skipped when present
fetch_sha() { fetch "$1" "$2"; echo "$3  $2" | sha256sum -c --quiet || { rm -f "$2"; echo "checksum mismatch: $2" >&2; exit 1; }; }   # url file sha256
checkout() { [ -d "$2/.git" ] || git clone -q "$1" "$2"; git -C "$2" fetch -q origin "$3" 2>/dev/null || true; git -C "$2" checkout -q "$3"; }   # repo dir commit
case $name in
  kokoro) pkgs="kokoro-onnx soundfile numpy" ;;          # model files: <models>/tts/kokoro/{kokoro-v1.0.onnx,voices-v1.0.bin}
  chatterbox) pkgs="chatterbox-tts soundfile setuptools<81" ;;   # its watermarker (resemble-perth) imports pkg_resources, gone from setuptools 81
  qwen3-tts) pkgs="qwen-tts soundfile" ;;
  whisper) pkgs="faster-whisper numpy nvidia-cublas-cu12 nvidia-cudnn-cu12" ;;   # CTranslate2 is built for CUDA 12; its libraries live here, apart from the service's CUDA 13
  # workers/asr.py engines cohere (Cohere Transcribe 2.0 and Nano, Apache-2.0) and parakeet (TDT 0.6B v3, CC-BY-4.0). Their model class is on transformers' main, not yet in a release (2026-12-08):
  # move to the release that carries cohere_asr_v2 when there is one. torchaudio is for the word timestamps, silero-vad for vad_filter.
  asr-cohere) pkgs="--index-strategy unsafe-best-match --extra-index-url $TORCH_INDEX torch torchaudio git+https://github.com/huggingface/transformers numpy silero-vad" ;;
  video) pkgs="torch spandrel numpy" ;;                  # workers/video.py, engines ffmpeg and spandrel; weights below, into <models>/spandrel/
  seedvr2) pkgs="" ;;                                    # SeedVR2 through numz/ComfyUI-SeedVR2_VideoUpscaler's CLI (Apache-2.0), cloned into <models>/src/seedvr2
  flashvsr-plus) pkgs=""; py=3.10 ;;                     # FlashVSR+ (OpenImagingLab, Apache-2.0), cloned into <models>/src/flashvsr-plus; wants Python 3.10 and torch <2.8
  keep) pkgs=""; py=3.10 ;;                               # KEEP (NTU S-Lab, ECCV 2024, NTU S-Lab License 1.0: non-commercial), cloned into <models>/src/keep; runs from its own folder
  # VapourSynth R82 and its plugins as PyPI wheels (no system packages, no sudo) with vsjetpack (MIT): QTGMC (vsdeinterlace.QTempGaussMC)
  # and SMDegrain-style motion-compensated denoise (vsdenoise.mc_degrain, on mvutensils: vsjetpack 3 calls core.mvu) for workers/video.py's
  # VapourSynth stage, which runs its vspipe
  vapoursynth) py=3.13; pkgs="vapoursynth vsjetpack vapoursynth-mvtools vapoursynth-mvutensils vapoursynth-znedi3 vapoursynth-zsmooth vapoursynth-bestsource vapoursynth-bwdif vapoursynth-resize2 vapoursynth-akarin vapoursynth-vszip numpy" ;;
  # Sound (workers/audio.py, audio_quality.py): numpy, scipy and soundfile in each. torch from PyTorch's CUDA 12.8 index (its own CUDA libraries).
  dfn) pkgs="--index-strategy unsafe-best-match --extra-index-url $TORCH_INDEX torch==2.8.* torchaudio==2.8.* numpy scipy soundfile deepfilterlib==0.5.6 loguru appdirs packaging requests" ;;
  clearvoice) pkgs="clearvoice scipy soundfile" ;;       # pins numpy<2 and an old opencv: the reason it has a venv of its own
  resemble) pkgs="resemble-enhance scipy soundfile"; py=3.11 ;;   # pins torch 2.1.1, so Python 3.11
  recognise) pkgs="shazamio" ;;                           # workers/shazam_probe.py (role music-recognise, backend shazamio): one clip a process, unofficial client
  audio) pkgs="numpy scipy soundfile noisereduce" ;;     # the CPU engines: none, afftdn (ffmpeg), noisereduce
  ocr) pkgs="--index-strategy unsafe-best-match --extra-index-url $TORCH_INDEX torch torchvision python-doctr" ;;   # workers/ocr.py (docTR); weights into <models>/doctr on first load
  # workers/shots.py: TransNet V2 (its weights ship in the transnetv2-pytorch wheel, 30 MB) and PySceneDetect on frames ffmpeg decodes;
  # transnetv2-pytorch's ffmpeg-python, pandas and tqdm come along unused
  shots) pkgs="--index-strategy unsafe-best-match --extra-index-url $TORCH_INDEX torch transnetv2-pytorch==1.0.5 scenedetect==0.7.3 opencv-python-headless numpy" ;;
  speaker) pkgs="--index-strategy unsafe-best-match --extra-index-url $TORCH_INDEX torch==2.8.* torchaudio==2.8.* speechbrain>=1.0.2,<2 numpy" ;;   # workers/speaker.py (ECAPA, role speaker-embedding); weights into <models>/speechbrain on first load; torchaudio pinned with torch as for dfn; SpeechBrain from 1.0.2 (earlier ones pass huggingface_hub a use_auth_token it no longer takes)
  face-judge) pkgs="--index-strategy unsafe-best-match --extra-index-url $TORCH_INDEX torch==2.8.* numpy pillow opencv-python-headless gdown onnxruntime-gpu<1.24" ;;   # workers/face_judge.py (AdaFace IR-101 WebFace12M, role face-judge)
  face-restore-blind) pkgs="--index-strategy unsafe-best-match --extra-index-url $TORCH_INDEX torch==2.8.* torchvision==0.23.* numpy pillow opencv-python-headless scipy pyyaml tqdm lmdb lpips gfpgan" ;;   # workers/face_restore.py (CodeFormer + GFPGAN v1.4, role face-restore-blind)
  face-restore-ref) py=3.13; pkgs="--index-strategy unsafe-best-match --extra-index-url $TORCH_INDEX torch==2.8.* torchvision==0.23.* numpy pillow opencv-python-headless omegaconf einops pytorch-lightning tqdm taming-transformers-rom1504 strata-python[images]>=1.7.4" ;;   # workers/face_restore_ref.py (ReF-LDM, role face-restore-ref)
  face-age) py=3.13; pkgs="--index-strategy unsafe-best-match --extra-index-url $TORCH_INDEX torch==2.8.* torchvision==0.23.* transformers==4.51.* timm==0.8.13.dev0 accelerate huggingface-hub onnxruntime opencv-python-headless pillow numpy scipy setuptools<81 strata-python[images]>=1.7.4" ;;   # workers/face_age.py (MiVOLO v2, FAHR-FaceAge, InsightFace genderage; role face-age)
  face-generate) py=3.13; pkgs="--index-strategy unsafe-best-match --extra-index-url $TORCH_INDEX torch==2.8.* torchvision==0.23.* diffusers==0.31.* transformers==4.51.* accelerate peft safetensors huggingface-hub einops timm insightface onnxruntime-gpu opencv-python-headless pillow numpy strata-python[images]>=1.7.4" ;;   # workers/face_generate.py (IP-Adapter FaceID Plus v2, PhotoMaker v2, InstantID; role face-generate)
  music-beat-this) pkgs="--index-strategy unsafe-best-match --extra-index-url $TORCH_INDEX torch==2.8.* torchaudio==2.8.* beat-this==1.1.0 numpy scipy soundfile" ;;   # workers/music.py engine beat-this (Beat This!, ISMIR 2024); its checkpoint downloads into torch's hub cache on first load
  audio-quality) pkgs="--index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cpu torch==2.8.* torchaudio==2.8.* onnxruntime pesq pystoi numpy scipy soundfile" ;;   # CPU only
  # workers/diarize.py (role diarize), one venv per engine because they pin different torches and pyannotes. Weights come from Hugging Face
  # into HF_HOME (<models>/hf) on first load; community-1 is gated (accept its conditions; the worker takes HF_TOKEN, else the token
  # `hf auth login` saved under ~/.cache/huggingface, which the moved HF_HOME would otherwise hide).
  diarize-pyannote) pkgs="--index-strategy unsafe-best-match --extra-index-url $TORCH_INDEX torch torchaudio pyannote.audio>=4,<5 numpy" ;;
  diarize-diarizen) pkgs=""; py=3.10 ;;                  # DiariZen at a fixed commit, with its own pyannote 3 and torch 2.1.1 (below)
  diarize-nemo) pkgs="--index-strategy unsafe-best-match --extra-index-url $TORCH_INDEX torch Cython packaging numpy" ;;   # Nemotron 3 Diarization through NeMo's SortformerEncLabelModel (its card: Python 3.12+); NeMo from main (3.1 dev, 2026-11-30) because 3.0.0 on PyPI refuses its self_attention_model 'rope': move to the 3.1 release when there is one
  starvector) pkgs="--index-strategy unsafe-best-match --extra-index-url $TORCH_INDEX torch==2.8.* torchvision==0.23.* transformers==4.51.* accelerate safetensors huggingface-hub einops timm pillow numpy resvg-py omegaconf open-clip-torch beautifulsoup4 lxml cairosvg svgpathtools scikit-image webcolors sentencepiece protobuf fairscale matplotlib setuptools>=68 wheel" ;;   # workers/vectorise_starvector.py (StarVector-1B, Apache-2.0, role vectorise; upstream starvector package installed below)
  # workers/svgdraw_omnisvg.py, vectorise_refinesvg.py (roles svg-draw, vectorise): Qwen2.5-VL based SVG models, one venv; bitsandbytes for the 7B/8B in 4 bit
  svgvlm) pkgs="--index-strategy unsafe-best-match --extra-index-url $TORCH_INDEX torch==2.8.* torchvision==0.23.* transformers==4.51.3 accelerate bitsandbytes safetensors huggingface-hub einops pillow numpy resvg-py cairosvg qwen-vl-utils ConfigArgParse pyyaml shapely scipy scikit-learn ipython moviepy==1.0.3" ;;
  # workers/vectorise_unlimitedsvg.py (role vectorise): the model's own remote code wants transformers 4.46.3 and tokenizers 0.20.3
  unlimitedsvg) pkgs="--index-strategy unsafe-best-match --extra-index-url $TORCH_INDEX torch==2.6.* torchvision==0.21.* transformers==4.46.3 tokenizers==0.20.3 safetensors pillow einops addict easydict accelerate huggingface_hub==0.36.0 numpy resvg-py" ;;
  # workers/separate_audio.py (role separate-audio): 3-stem speech / music / sfx separation candidates
  separate-tiger) pkgs="--index-strategy unsafe-best-match --extra-index-url $TORCH_INDEX torch==2.8.* torchaudio==2.8.* huggingface-hub safetensors librosa torch-complex numpy scipy soundfile" ;;
  separate-bandit) pkgs="--index-strategy unsafe-best-match --extra-index-url $TORCH_INDEX torch==2.8.* torchaudio==2.8.* pyyaml librosa einops asteroid-filterbanks tqdm numpy scipy soundfile" ;;
  separate-demucs) pkgs="--index-strategy unsafe-best-match --extra-index-url $TORCH_INDEX torch==2.8.* torchaudio==2.8.* demucs numpy scipy soundfile deepfilterlib==0.5.6 loguru appdirs packaging requests" ;;
  # workers/sound_effect.py (role sound-effect), one venv per engine: MOSS pins torch 2.9 and transformers 4.57, Stable Audio 3 torch 2.7.1 and
  # transformers 5. Both are installed from their authors' repositories at a fixed commit, third-party releases at least 48 hours old.
  sfx-moss) pkgs="" ;;
  sfx-stable-audio) pkgs="" ;;
  # workers/level.py (GeoCalib, role photo-level); GeoCalib itself is installed from its authors' repository at a fixed commit (below)
  geocalib) pkgs="--index-strategy unsafe-best-match --extra-index-url $TORCH_INDEX torch==2.8.* torchvision==0.23.* numpy pillow opencv-python-headless kornia matplotlib" ;;
  *) echo "no recipe for $name" >&2; exit 2 ;;
esac
mkdir -p "$models/venvs"; uv venv -q -p $py "$venv"
case $name in
  video)
    VIRTUAL_ENV=$venv uv pip install --index-strategy unsafe-best-match --extra-index-url $TORCH_INDEX $pkgs
    d=$models/spandrel   # the per-frame models of the video-enhance eval (the licence of each is in models.toml)
    fetch https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth "$d/RealESRGAN_x4plus.pth"
    fetch https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth "$d/RealESRGAN_x2plus.pth"
    fetch https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth "$d/realesr-general-x4v3.pth"
    fetch https://github.com/Phhofm/models/releases/download/4xNomosWebPhoto_RealPLKSR/4xNomosWebPhoto_RealPLKSR.pth "$d/4xNomosWebPhoto_RealPLKSR.pth"
    fetch https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/003_realSR_BSRGAN_DFOWMFC_s64w8_SwinIR-L_x4_GAN.pth "$d/003_realSR_BSRGAN_DFOWMFC_s64w8_SwinIR-L_x4_GAN.pth"
    # 1x VHS cleanup models (OpenModelDB; the cleanup stage's `model`): BleedOut Compact (zarxrax, WTFPL), BaldrickVHSFix v0.2 (nimrodzorg,
    # CC-BY-NC-SA-4.0) and BroadcastToStudio Lite (saurusx, CC-BY-NC-SA-4.0): non-commercial is fine for a private archive
    omdb=https://objectstorage.us-phoenix-1.oraclecloud.com/n/ax6ygfvpvzka/b/open-modeldb-files/o
    fetch_sha $omdb/1x-BleedOut-Compact.pth "$d/1x-BleedOut-Compact.pth" 86a9c0bbeb130aa01b7d5c3ea32691a521a4de65771d7133fa57a58ac4f5485c
    fetch_sha $omdb/1x-BaldrickVHSFixV0-2.pth "$d/1x-BaldrickVHSFixV0-2.pth" 9c945b10ab0d45f8f53d2e18f9bfe1017dbc3c6e7233d657cb4845de81cd5ea1
    fetch_sha $omdb/1x-BroadcastToStudioLite.pth "$d/1x-BroadcastToStudioLite.pth" 912ff494e454a135ba2341d522c38089736654daf32bd6c7bb81549bb9512d38
    ;;
  seedvr2)
    src=$models/src/seedvr2; checkout https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler "$src" 4490bd1f482e026674543386bb2a4d176da245b9   # v2.5.24
    VIRTUAL_ENV=$venv uv pip install --index-strategy unsafe-best-match --extra-index-url $TORCH_INDEX torch torchvision spandrel -r "$src/requirements.txt"   # spandrel: a cleanup stage's 1x model before the engine
    d=$models/seedvr2   # the CLI's --model_dir (workers/video.py passes it); it would download these itself, slowly, on the first run
    for f in seedvr2_ema_3b_fp8_e4m3fn.safetensors ema_vae_fp16.safetensors; do fetch "https://huggingface.co/numz/SeedVR2_comfyUI/resolve/main/$f" "$d/$f"; done
    ;;
  flashvsr-plus)
    src=$models/src/flashvsr-plus; checkout https://github.com/OpenImagingLab/FlashVSR_Plus "$src" b548a2cc2c929d3d4676f2973abe27876ec4dee7
    VIRTUAL_ENV=$venv uv pip install --index-strategy unsafe-best-match --extra-index-url $TORCH_INDEX "torch>=2.5,<2.8" spandrel -r "$src/requirements.txt"   # spandrel: a cleanup stage's 1x model
    VIRTUAL_ENV=$venv uv pip install --no-deps -e "$src"
    # The attention kernel: without BSA or this one, FlashVSR+ falls back to PyTorch SDPA, which refuses a 1536 x 1152 clip ("would
    # allocate too many mask entries"). Its own Triton kernel (the README's pick for consumer cards) needs flash-attn's utilities: the
    # prebuilt wheel for this venv (cp310, torch 2.7, CUDA 12, C++11 ABI), so nothing is compiled; the kernel is pure Triton.
    VIRTUAL_ENV=$venv uv pip install --no-deps "flash_attn @ https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1+cu12torch2.7cxx11abiTRUE-cp310-cp310-linux_x86_64.whl"
    VIRTUAL_ENV=$venv uv pip install "setuptools>=68" wheel   # --no-build-isolation builds with the venv's own backend, and uv venv seeds none (the kernel's pyproject uses setuptools.build_meta)
    VIRTUAL_ENV=$venv uv pip install --no-deps --no-build-isolation -e "$src/operators/flashvsr_attn"
    for f in TCDecoder.ckpt turbo/dit.safetensors turbo/lq_proj_in.safetensors base/dit.safetensors base/lq_proj_in.safetensors; do   # into the repo's ckpts/, where the CLI looks
      fetch "https://huggingface.co/ruchangyao/FlashVSR_plus/resolve/main/$f" "$src/ckpts/$f"
    done
    ;;
  keep)
    # KEEP's repo needs its gmflow submodule; its weights all come from the GitHub release. Nothing is pip-installed from
    # the repo: basicsr's setup.py imports torch at build time (which breaks build isolation), and running inference_keep.py
    # from its own folder finds the vendored basicsr/ through the script directory. huggingface_hub is pinned to the repo's
    # own pin: basicsr imports HfFolder, gone from newer releases.
    src=$models/src/keep
    if [ ! -d "$src/.git" ]; then git clone -q --recursive https://github.com/jnjaby/KEEP "$src"; fi
    git -C "$src" checkout -q f382730e329d5924fcaf5344b392a6036ba59a4d
    git -C "$src" submodule update -q --init
    VIRTUAL_ENV=$venv uv pip install --index-strategy unsafe-best-match --extra-index-url $TORCH_INDEX \
      "torch==2.8.*" "torchvision==0.23.*" addict future lmdb "numpy<2" opencv-python Pillow pyyaml requests scikit-image scipy \
      tqdm yapf lpips gdown einops "diffusers==0.11.0" "huggingface_hub==0.25.1" "pydantic==2.10.6" "ffmpeg-python" av
    for f in KEEP-b76feb75.pth; do
      fetch "https://github.com/jnjaby/KEEP/releases/download/v1.0.0/$f" "$src/weights/KEEP/$f"   # inference_keep.py loads it from weights/KEEP (its checkpoint_dir)
    done
    for f in RealESRGAN_x2plus.pth; do
      fetch "https://github.com/jnjaby/KEEP/releases/download/v1.0.0/$f" "$src/weights/realesrgan/$f"   # the bg upsampler's URL form resolves here
    done
    for f in gmflow_sintel-0c07dcb3.pth; do
      fetch "https://github.com/jnjaby/KEEP/releases/download/v1.0.0/$f" "$src/weights/$f"
    done
    for f in detection_Resnet50_Final.pth parsing_parsenet.pth yolov5l-face.pth shape_predictor_5_face_landmarks-c4b1e980.dat mmod_human_face_detector-4cb19393.dat; do
      fetch "https://github.com/jnjaby/KEEP/releases/download/v1.0.0/$f" "$src/weights/facelib/$f"
    done
    ;;
  diarize-diarizen)
    src=$models/src/diarizen; checkout https://github.com/BUTSpeechFIT/DiariZen "$src" 844f5555b0a98acd0931511fc641a8c5b8ba92c7   # main, 2026-11-30
    # its README's install, without the conda: torch 2.1.1 for CUDA 12.1, its requirements, its vendored pyannote-audio under its constraints, itself
    VIRTUAL_ENV=$venv uv pip install --index-url https://download.pytorch.org/whl/cu121 torch==2.1.1 torchvision==0.16.1 torchaudio==2.1.1
    VIRTUAL_ENV=$venv uv pip install -r "$src/requirements.txt" -c "$src/constraints.txt"
    VIRTUAL_ENV=$venv uv pip install -e "$src/pyannote-audio" -c "$src/constraints.txt"
    VIRTUAL_ENV=$venv uv pip install --no-deps -e "$src"
    ;;
  diarize-nemo)
    VIRTUAL_ENV=$venv uv pip install $pkgs "nemo-toolkit[asr] @ git+https://github.com/NVIDIA-NeMo/Speech@9ed722a2e806c61834899e63be540dfa2460b030"   # main, 2026-11-30
    ;;
  face-judge)
    src=$models/src/adaface; checkout https://github.com/mk-minchul/AdaFace "$src" c60eaa786a42c03444f3df7096dbaf9d57ae010d
    VIRTUAL_ENV=$venv uv pip install $pkgs
    mkdir -p "$models/adaface"
    ckpt=$models/adaface/adaface_ir101_webface12m.ckpt
    [ -f "$ckpt" ] || "$venv/bin/gdown" 1dswnavflETcnAuplZj1IOKKP0eM8ITgT -O "$ckpt"
    # the recognisers the face-embed role compares: buffalo_l's comes with the faces runtime (insightface fetches the pack), antelopev2's here
    ant=$models/insightface/models/antelopev2
    if [ ! -f "$ant/glintr100.onnx" ]; then
      mkdir -p "$ant"
      for f in 1k3d68.onnx 2d106det.onnx genderage.onnx glintr100.onnx scrfd_10g_bnkps.onnx; do
        fetch "https://huggingface.co/DIAMONIK7777/antelopev2/resolve/main/$f" "$ant/$f"
      done
    fi
    # LVFace (ICCV 2025, MIT): its ONNX nets take the same aligned 112x112 input as InsightFace's, so the `onnx` engine runs them
    for v in B L; do
      fetch "https://huggingface.co/bytedance-research/LVFace/resolve/main/LVFace-${v}_Glint360K/LVFace-${v}_Glint360K.onnx" "$models/lvface/LVFace-${v}_Glint360K.onnx"
    done
    ;;
  face-restore-blind)
    src=$models/src/codeformer; checkout https://github.com/sczhou/CodeFormer "$src" b33cc7d639d6545bfcccc7e0bc6ae51f24e79c2b
    VIRTUAL_ENV=$venv uv pip install $pkgs
    # CodeFormer vendors basicsr whose __init__ imports basicsr.version (generated by basicsr/setup.py),
    # and both vendored + PyPI basicsr import torchvision.transforms.functional_tensor (removed in torchvision 0.17).
    "$venv/bin/python" - "$src" <<'PY'
import importlib.util, os, sys
src = sys.argv[1]
ver_file = os.path.join(src, "basicsr", "version.py")
if not os.path.isfile(ver_file):
    open(ver_file, "w").write("__version__ = '1.4.2'\n__gitsha__ = 'unknown'\nversion_info = (1, 4, 2)\n")
targets = [os.path.join(src, "basicsr", "data", "degradations.py")]
spec = importlib.util.find_spec("basicsr")
if spec and spec.submodule_search_locations:
    targets.append(os.path.join(spec.submodule_search_locations[0], "data", "degradations.py"))
old = "from torchvision.transforms.functional_tensor import rgb_to_grayscale"
new = "from torchvision.transforms.functional import rgb_to_grayscale"
for p in targets:
    if os.path.isfile(p):
        s = open(p).read()
        if old in s:
            open(p, "w").write(s.replace(old, new))
            print("patched", p)
PY
    d=$models/face-restore; mkdir -p "$d"
    fetch https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/codeformer.pth "$d/codeformer.pth"
    fetch https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth "$d/GFPGANv1.4.pth"
    ;;
  face-restore-ref)
    src=$models/src/ref-ldm; checkout https://github.com/ChiWeiHsiao/ref-ldm "$src" af6690c19fdc6421802fd7996510bcfef259bfd1
    VIRTUAL_ENV=$venv uv pip install $pkgs
    d=$models/face-restore; mkdir -p "$d"
    fetch https://github.com/ChiWeiHsiao/ref-ldm/releases/download/1.0.0/refldm.ckpt "$d/refldm.ckpt"
    fetch https://github.com/ChiWeiHsiao/ref-ldm/releases/download/1.0.0/vqgan.ckpt "$d/vqgan.ckpt"
    ;;
  geocalib)
    VIRTUAL_ENV=$venv uv pip install $pkgs
    VIRTUAL_ENV=$venv uv pip install --no-deps "git+https://github.com/cvg/GeoCalib@1dedb29f94fc11b896c5f572005978aeebccd67f"
    fetch_sha https://github.com/cvg/GeoCalib/releases/download/v1.0/geocalib-pinhole.tar "$models/geocalib/pinhole.tar" 86d6aeacd8bbd974c59ce39f61854e00d36911c732ad89be471476fd708722ac
    ;;
  face-age)
    VIRTUAL_ENV=$venv uv pip install $pkgs
    VIRTUAL_ENV=$venv uv pip install --no-build-isolation --no-deps "git+https://github.com/WildChlamydia/MiVOLO.git@37475e3f8818b5f22448003feec3e64b01bfb188"
    d=$models/face-age; mkdir -p "$d"
    fetch https://huggingface.co/fridolin22/FAHR-Face/resolve/main/fahr_faceage.pth "$d/fahr_faceage.pth"
    ;;
  face-generate)
    checkout https://github.com/TencentARC/PhotoMaker "$models/src/photomaker" 060b4fcb10b76a4554edf565d6106b7e36c968f0
    checkout https://github.com/instantX-research/InstantID "$models/src/instantid" 2145b67f9607da6234702063692330185f374486
    checkout https://github.com/tencent-ailab/IP-Adapter "$models/src/ip-adapter" 62e4af9d0c1ac7d5f8dd386a0ccf2211346af1a2
    # diffusers 0.31 removed deprecated `resume_download` from `_get_model_file`
    sed -i '/resume_download=resume_download,/d' "$models/src/photomaker/photomaker/pipeline.py"
    VIRTUAL_ENV=$venv uv pip install $pkgs
    d=$models/face-generate; mkdir -p "$d"
    fetch https://huggingface.co/TencentARC/PhotoMaker-V2/resolve/main/photomaker-v2.bin "$d/photomaker-v2.bin"
    fetch https://huggingface.co/h94/IP-Adapter-FaceID/resolve/main/ip-adapter-faceid-plusv2_sd15.bin "$d/ip-adapter-faceid-plusv2_sd15.bin"
    fetch https://huggingface.co/h94/IP-Adapter-FaceID/resolve/main/ip-adapter-faceid-plusv2_sd15_lora.safetensors "$d/ip-adapter-faceid-plusv2_sd15_lora.safetensors"
    fetch https://huggingface.co/InstantX/InstantID/resolve/main/ip-adapter.bin "$d/instantid-ip-adapter.bin"
    ant=$models/insightface/models/antelopev2
    if [ ! -f "$ant/glintr100.onnx" ]; then
      mkdir -p "$ant"
      for f in 1k3d68.onnx 2d106det.onnx genderage.onnx glintr100.onnx scrfd_10g_bnkps.onnx; do
        fetch "https://huggingface.co/DIAMONIK7777/antelopev2/resolve/main/$f" "$ant/$f"
      done
    fi
    ;;
  starvector)
    src=$models/src/star-vector; checkout https://github.com/joanrod/star-vector "$src" 0e083c1911760aa31bc576ca7f337a7f8ee605ec
    # transformers 4.51 defaults mean_resizing=True, which crashes on meta tensors during StarCoderModel.__init__
    sed -i 's/model\.resize_token_embeddings(len(self\.tokenizer))/model.resize_token_embeddings(len(self.tokenizer), mean_resizing=False)/' "$src/starvector/model/llm/starcoder.py"
    VIRTUAL_ENV=$venv uv pip install $pkgs
    VIRTUAL_ENV=$venv uv pip install --no-deps --no-build-isolation -e "$src"
    ;;
  svgvlm)
    src=$models/src/omnisvg; checkout https://github.com/OmniSVG/OmniSVG "$src" 308b49b3e3df29c8b5424bbaa7f1f7c6ff218e8d
    VIRTUAL_ENV=$venv uv pip install $pkgs
    ;;
  separate-tiger)
    src=$models/src/tiger; checkout https://github.com/JusperLee/TIGER "$src" 9f18d4a10a7137e1ce8052cfb62215179f1287b6
    VIRTUAL_ENV=$venv uv pip install $pkgs
    ;;
  separate-bandit)
    src=$models/src/bandit-v2; checkout https://github.com/kwatcharasupat/bandit-v2 "$src" d5563d9031e95fdaa3e5a73d5020b9a0df61adb6
    VIRTUAL_ENV=$venv uv pip install $pkgs
    d=$models/bandit-v2; mkdir -p "$d"
    fetch https://zenodo.org/api/records/12701995/files/checkpoint-multi.ckpt/content "$d/checkpoint-multi.ckpt"
    fetch https://zenodo.org/api/records/12701995/files/checkpoint-eng.ckpt/content "$d/checkpoint-eng.ckpt"
    ;;
  sfx-moss)
    src=$models/src/moss-tts; checkout https://github.com/OpenMOSS/MOSS-TTS "$src" 6d24d68d3cb785c9ce8b627e18e1ae83c162c7f0
    VIRTUAL_ENV=$venv uv pip install --exclude-newer "48 hours" --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cu128 -e "$src/moss_soundeffect_v2[torch-cu128]"
    ;;
  sfx-stable-audio)
    src=$models/src/stable-audio-3; checkout https://github.com/Stability-AI/stable-audio-3 "$src" 4007b6f2987bcb760626c2b4ae3e3541753984e9
    VIRTUAL_ENV=$venv uv pip install --exclude-newer "48 hours" --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cu126 "torch==2.7.1" "torchaudio==2.7.1" -e "$src"
    ;;
  *) VIRTUAL_ENV=$venv uv pip install $pkgs ;;
esac
# a pip VapourSynth finds its Python through ~/.config/vapoursynth/vapoursynth.toml, keyed by this venv's own libvsscript (a system install keeps its entry)
if [ "$name" = vapoursynth ]; then "$venv/bin/vapoursynth" config; fi
if [ "$name" = dfn ] || [ "$name" = separate-demucs ]; then
  # deepfilternet 0.5.6 pins numpy<2 (it runs on 2) and imports torchaudio.backend.common, gone since torchaudio 2.1: install it without its
  # pins and give it a stand-in for the one type it imports (strata-360's scripts/patch_deepfilternet.py, the same patch).
  VIRTUAL_ENV=$venv uv pip install --no-deps deepfilternet==0.5.6
  "$venv/bin/python" - <<'PY'
import importlib.util, os
p = os.path.join(importlib.util.find_spec("df").submodule_search_locations[0], "io.py")
s = open(p).read()
old = "from torchaudio.backend.common import AudioMetaData"
if old in s and "stand-in" not in s:
    s = s.replace(old, "try:\n    from torchaudio.backend.common import AudioMetaData\nexcept Exception:  # stand-in (strata-models setup): df's own file loaders are not used\n    from dataclasses import dataclass\n    @dataclass\n    class AudioMetaData:\n        sample_rate: int = 0\n        num_frames: int = 0\n        num_channels: int = 0\n        bits_per_sample: int = 0\n        encoding: str = ''")
    open(p, "w").write(s)
    print("patched", p)
PY
fi
if [ "$name" = audio-quality ]; then   # DNSMOS P.835 (Microsoft DNS Challenge); SQUIM's weights come through torchaudio on first use
  mkdir -p "$models/audio-quality"; f=$models/audio-quality/sig_bak_ovr.onnx
  [ -f "$f" ] || { curl -fsSL -o "$f.part" https://github.com/microsoft/DNS-Challenge/raw/master/DNSMOS/DNSMOS/sig_bak_ovr.onnx && mv "$f.part" "$f"; }
fi
if [ "$name" = kokoro ]; then
  mkdir -p "$models/tts/kokoro"; cd "$models/tts/kokoro"
  for f in kokoro-v1.0.onnx voices-v1.0.bin; do [ -f $f ] || { curl -sSL -o $f.part https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/$f && mv $f.part $f; }; done
fi
echo "ready: $venv"
