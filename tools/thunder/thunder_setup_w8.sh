#!/usr/bin/env bash
# Crop-shift check (week 8 + W8-7) on a NEW Thunder instance. Usage:  bash thunder_setup_w8.sh "<Google Drive folder link>"
# The Drive folder must hold: fyp_kaggle.zip, LA_model.pth, week8_cropshift.ipynb, ffmpeg-release-amd64-static.tar.xz,
# and the 20 recordings (whatsapp_01 ... whatsapp_10_4G .wav, NoCall01 ... NoCall10 .m4a), shared "Anyone with the link".
# (Any of these files can instead be dragged into the home folder in VS Code before running this script.)
set -euo pipefail
LINK="${1:-}"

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
Z=$(find /kaggle/input/fyp ~ -maxdepth 3 -name fyp_kaggle.zip 2>/dev/null | head -1)
[ -n "$Z" ] && { unzip -q -o "$Z" -d /kaggle/input/fyp/unzipped && rm -f "$Z"; }
B=$(find ~ -maxdepth 1 -name LA_model.pth | head -1); [ -n "$B" ] && mv "$B" /kaggle/input/fyp/
find /kaggle/input/fyp ~ -maxdepth 3 -type f \( -iname 'whatsapp_*' -o -iname 'nocall*' \) -exec mv -n {} /kaggle/working/calls_raw/ \;
NB=$(find /kaggle/input/fyp ~ -maxdepth 3 -name 'week8_cropshift*.ipynb' | head -1)
[ -n "$NB" ] && cp "$NB" /kaggle/working/week8.ipynb

echo "== 5/6 ffmpeg with AMR-NB (the download site blocks these servers, so it comes from your laptop/Drive)"
T=$(find /kaggle/input/fyp ~ -maxdepth 3 -name 'ffmpeg-release-amd64-static.tar.xz' | head -1)
if [ -n "$T" ] && [ ! -x /kaggle/working/ffs/ffmpeg ]; then
  mkdir -p /kaggle/working/ffs && tar -xf "$T" -C /kaggle/working/ffs --strip-components=1
fi

echo "== 6/6 checks"
python - <<'PY'
import torch, glob, os, subprocess
print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')
for n in ['subset.csv', 'Best_LA_model_for_DF.pth', 'LA_model.pth']:
    print(f'{n:30s}', 'ok' if glob.glob(f'/kaggle/input/**/{n}', recursive=True) else 'MISSING')
rec = sorted(os.listdir('/kaggle/working/calls_raw'))
print(f'{"recordings on the instance":30s}', len(rec), 'files (0 is fine: the notebook downloads the CallRecordings folder itself)')
print(f'{"notebook":30s}', 'ok' if os.path.exists('/kaggle/working/week8.ipynb') else 'MISSING')
ff = '/kaggle/working/ffs/ffmpeg'
amr = os.path.exists(ff) and 'libopencore_amrnb' in subprocess.run([ff, '-hide_banner', '-encoders'], capture_output=True, text=True).stdout
print(f'{"ffmpeg with AMR-NB":30s}', 'ok' if amr else 'MISSING')
PY
echo "Setup done. Next:  bash thunder_run.sh week8.ipynb"
