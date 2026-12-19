#!/usr/bin/env bash
# Week 11 (interventions on real calls) on a NEW Thunder instance (RTX A6000).
# Usage:  bash thunder_setup_w11.sh "<data folder link>" "<recordings folder link>"
#   data folder: fyp_kaggle.zip, LA_model.pth, week11_realcall_interventions_thunder.ipynb, ffmpeg-release-amd64-static.tar.xz
#   recordings folder: the 10 WhatsApp, 10 no-call and 20 SIM recordings
# Share both "Anyone with the link" just for this download, then set them back to Restricted.
set -euo pipefail
LINK="${1:-}"; CALLS="${2:-}"
echo "== 1/6 folders"
sudo mkdir -p /kaggle/input/fyp /kaggle/working/calls_raw && sudo chown -R "$USER" /kaggle
echo "== 2/6 system packages"
sudo apt-get update -qq
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq ffmpeg libopus0 opus-tools git unzip wget tmux python3-venv python3-pip > /dev/null
echo "== 3/6 Python environment (~/w10env)"
[ -d ~/w10env ] || python3 -m venv --system-site-packages ~/w10env
source ~/w10env/bin/activate
pip -q install --upgrade pip
python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null || pip -q install torch
pip -q install jupyter nbconvert ipykernel gdown transformers soundfile pandas matplotlib scikit-learn scipy \
    webrtc-noise-gain huggingface_hub pyarrow
python -m ipykernel install --user --name w10 --display-name w10 > /dev/null
echo "== 4/6 files from Google Drive"
if [ -n "$LINK" ]; then gdown --folder "$LINK" -O /kaggle/input/fyp; fi
if [ -n "$CALLS" ]; then gdown --folder "$CALLS" -O /kaggle/working/calls_raw; fi
Z=$(find /kaggle/input/fyp ~ -maxdepth 3 -name fyp_kaggle.zip 2>/dev/null | head -1)
[ -n "$Z" ] && { unzip -q -o "$Z" -d /kaggle/input/fyp/unzipped && rm -f "$Z"; }
B=$(find ~ -maxdepth 1 -name LA_model.pth | head -1); [ -n "$B" ] && mv "$B" /kaggle/input/fyp/
NB=$(find /kaggle/input/fyp ~ -maxdepth 3 -name 'week11_realcall_interventions_thunder.ipynb' | head -1)
[ -n "$NB" ] && cp "$NB" /kaggle/working/week11.ipynb
echo "== 5/6 ffmpeg with AMR-NB"
T=$(find /kaggle/input/fyp ~ -maxdepth 3 -name 'ffmpeg-release-amd64-static.tar.xz' | head -1)
if [ -n "$T" ] && [ ! -x /kaggle/working/ffs/ffmpeg ]; then
  mkdir -p /kaggle/working/ffs && tar -xf "$T" -C /kaggle/working/ffs --strip-components=1
fi
echo "== 6/6 checks"
python - <<'PY'
import torch, glob, os, subprocess, re
print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')
for n in ['subset.csv', 'Best_LA_model_for_DF.pth', 'LA_model.pth']:
    print(f'{n:32s}', 'ok' if glob.glob(f'/kaggle/input/**/{n}', recursive=True) else 'MISSING')
print(f'{"notebook week11.ipynb":32s}', 'ok' if os.path.exists('/kaggle/working/week11.ipynb') else 'MISSING')
rec = [f for f in glob.glob('/kaggle/working/calls_raw/**/*', recursive=True) if os.path.isfile(f)
       and re.search(r'(?i)(whatsapp[ _-]*0*\d+|no[ _-]?call[ _-]*0*\d+|20261215_0[01]\d{4})', os.path.basename(f))]
print(f'{"call recordings":32s}', len(rec), 'ok' if len(rec) >= 40 else 'TOO FEW (expected 40)')
ff = '/kaggle/working/ffs/ffmpeg'
amr = os.path.exists(ff) and 'libopencore_amrnb' in subprocess.run([ff, '-hide_banner', '-encoders'], capture_output=True, text=True).stdout
print(f'{"ffmpeg with AMR-NB":32s}', 'ok' if amr else 'MISSING')
PY
echo "Setup done. Next:  export HF_TOKEN=<your token>   then   bash thunder_run.sh week11.ipynb"
