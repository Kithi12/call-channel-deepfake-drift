#!/usr/bin/env bash
# Week 12 fine-tuning on a NEW Thunder instance (RTX A6000, 8 vCPUs). Usage:  bash thunder_setup_w12.sh "<Google Drive folder link>"
# The Drive folder must hold: fyp_kaggle.zip, week12_finetune_thunder.ipynb, ffmpeg-release-amd64-static.tar.xz,
# shared "Anyone with the link" just for this download (set it back to Restricted afterwards).
# (Instead of the link, you can drag these three files into the home folder in VS Code and run the script without an argument.)
set -euo pipefail
LINK="${1:-}"

echo "== 1/7 folders"
sudo mkdir -p /kaggle/input/fyp /kaggle/working /kaggle/la19 && sudo chown -R "$USER" /kaggle

echo "== 2/7 system packages"
sudo apt-get update -qq
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq ffmpeg libopus0 opus-tools git unzip wget tmux python3-venv python3-pip > /dev/null

echo "== 3/7 Python environment (~/w10env)"
[ -d ~/w10env ] || python3 -m venv --system-site-packages ~/w10env
source ~/w10env/bin/activate
pip -q install --upgrade pip
python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null || pip -q install torch
pip -q install jupyter nbconvert ipykernel gdown transformers soundfile pandas matplotlib scikit-learn scipy \
    webrtc-noise-gain huggingface_hub pyarrow librosa
python -m ipykernel install --user --name w10 --display-name w10 > /dev/null

echo "== 4/7 files from Google Drive"
if [ -n "$LINK" ]; then gdown --folder "$LINK" -O /kaggle/input/fyp; fi
Z=$(find /kaggle/input/fyp ~ -maxdepth 3 -name fyp_kaggle.zip 2>/dev/null | head -1)
[ -n "$Z" ] && { unzip -q -o "$Z" -d /kaggle/input/fyp/unzipped && rm -f "$Z"; }
NB=$(find /kaggle/input/fyp ~ -maxdepth 3 -name 'week12_finetune_thunder.ipynb' | head -1)
[ -n "$NB" ] && cp "$NB" /kaggle/working/week12.ipynb

echo "== 5/7 ffmpeg with AMR-NB (from your Drive or home folder)"
T=$(find /kaggle/input/fyp ~ -maxdepth 3 -name 'ffmpeg-release-amd64-static.tar.xz' | head -1)
if [ -n "$T" ] && [ ! -x /kaggle/working/ffs/ffmpeg ]; then
  mkdir -p /kaggle/working/ffs && tar -xf "$T" -C /kaggle/working/ffs --strip-components=1
fi

echo "== 6/7 ASVspoof 2019 LA (7.6 GB) from Zenodo, checksum, unzip"
if [ ! -d /kaggle/la19/LA/ASVspoof2019_LA_train/flac ]; then
  wget -c -q --show-progress -O /kaggle/la19/LA.zip "https://zenodo.org/records/6906306/files/LA.zip?download=1"
  echo "30c98f11d8b2bc21f2c257bfd78bb5c5  /kaggle/la19/LA.zip" | md5sum -c -
  unzip -q /kaggle/la19/LA.zip -d /kaggle/la19 && rm -f /kaggle/la19/LA.zip
fi

echo "== 7/7 checks"
python - <<'PY'
import torch, glob, os, subprocess
print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE', '| vCPUs:', os.cpu_count())
for n in ['subset.csv', 'Best_LA_model_for_DF.pth']:
    print(f'{n:32s}', 'ok' if glob.glob(f'/kaggle/input/**/{n}', recursive=True) else 'MISSING')
print(f'{"notebook week12.ipynb":32s}', 'ok' if os.path.exists('/kaggle/working/week12.ipynb') else 'MISSING')
n = len(glob.glob('/kaggle/la19/LA/ASVspoof2019_LA_train/flac/*.flac'))
print(f'{"LA training clips":32s}', n, 'ok' if n == 25380 else 'WRONG (expected 25380)')
ff = '/kaggle/working/ffs/ffmpeg'
amr = os.path.exists(ff) and 'libopencore_amrnb' in subprocess.run([ff, '-hide_banner', '-encoders'], capture_output=True, text=True).stdout
print(f'{"ffmpeg with AMR-NB":32s}', 'ok' if amr else 'MISSING')
PY
echo "Setup done. Next:  bash thunder_run.sh week12.ipynb   (then: tail -f /kaggle/working/run.log)"
