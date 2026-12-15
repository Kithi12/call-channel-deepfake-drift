#!/usr/bin/env bash
# Week 10 on Thunder Compute: one-time setup. Usage:  bash thunder_setup.sh "<Google Drive folder link>"
# The Drive folder must hold: fyp_kaggle.zip, LA_model.pth, ASVspoof2019.LA.cm.eval.trl.txt,
# ASVspoof2019.LA.cm.dev.trl.txt and week10_verification_kaggle.ipynb (shared as "Anyone with the link" for now).
set -euo pipefail
LINK="${1:?give the Google Drive folder link in quotes}"

echo "== 1/5 folders laid out like Kaggle"
sudo mkdir -p /kaggle/input /kaggle/working
sudo chown -R "$USER" /kaggle

echo "== 2/5 system packages (ffmpeg, opus, unzip, tmux)"
sudo apt-get update -qq
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq ffmpeg libopus0 opus-tools git unzip wget tmux python3-venv python3-pip > /dev/null

echo "== 3/5 Python environment (~/w10env)"
python3 -m venv --system-site-packages ~/w10env
source ~/w10env/bin/activate
pip -q install --upgrade pip
python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null || pip -q install torch
pip -q install jupyter nbconvert ipykernel gdown transformers soundfile pandas matplotlib scikit-learn scipy \
    webrtc-noise-gain huggingface_hub pyarrow uv
python -m ipykernel install --user --name w10 --display-name w10 > /dev/null

echo "== 4/5 your files from Google Drive"
mkdir -p /kaggle/input/fyp
gdown --folder "$LINK" -O /kaggle/input/fyp
Z=$(find /kaggle/input/fyp -name fyp_kaggle.zip | head -1)
[ -n "$Z" ] || { echo "fyp_kaggle.zip did not download"; exit 1; }
unzip -q -o "$Z" -d /kaggle/input/fyp/unzipped && rm -f "$Z"
NB=$(find /kaggle/input/fyp -name 'week10_verification_kaggle.ipynb' | head -1)
[ -n "$NB" ] || { echo "week10_verification_kaggle.ipynb did not download"; exit 1; }
cp "$NB" /kaggle/working/week10.ipynb

echo "== 5/5 checks"
python - <<'PY'
import torch, glob, shutil
print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE  <-- stop here and tell Claude')
need = ['subset.csv', 'Best_LA_model_for_DF.pth', 'LA_model.pth', 'ASVspoof2019.LA.cm.eval.trl.txt', 'ASVspoof2019.LA.cm.dev.trl.txt']
for n in need:
    print(f'{n:36s}', 'ok' if glob.glob(f'/kaggle/input/**/{n}', recursive=True) else 'MISSING')
print('ffmpeg:', shutil.which('ffmpeg'))
PY
echo "Setup done. Next:  bash thunder_run.sh"
