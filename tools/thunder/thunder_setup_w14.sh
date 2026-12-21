#!/usr/bin/env bash
# Week 14 (three new seeds per fine-tuning arm) on a NEW Thunder instance (RTX A6000).
# Usage:  bash thunder_setup_w14.sh "<data folder link>" "<recordings folder link>"
#   data folder: fyp_kaggle.zip, LA_model.pth, week14_seeds_thunder.ipynb, ffmpeg-release-amd64-static.tar.xz
#   recordings folder: the 10 WhatsApp, 10 no-call and 20 SIM recordings
# Share both "Anyone with the link" just for this download, then set them back to Restricted.
set -euo pipefail
LINK="${1:-}"; CALLS="${2:-}"

echo "== 1/8 folders"
sudo mkdir -p /kaggle/input/fyp /kaggle/working/calls_raw /kaggle/la19 && sudo chown -R "$USER" /kaggle

echo "== 2/8 system packages"
sudo apt-get update -qq
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq ffmpeg libopus0 opus-tools git unzip wget tmux aria2 \
    python3-venv python3-pip build-essential pkg-config libogg-dev libopus-dev libopusfile-dev libflac-dev > /dev/null
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq libopusenc-dev > /dev/null 2>&1 || true

echo "== 3/8 opus-tools 0.2 (the Opus packet-loss stages need opusenc --speech)"
if ! opusenc --help 2>&1 | grep -q -- '--speech'; then
  ( set -e; cd /tmp
    if ! pkg-config --exists libopusenc; then
      wget -q https://downloads.xiph.org/releases/opus/libopusenc-0.2.1.tar.gz && tar xzf libopusenc-0.2.1.tar.gz
      cd libopusenc-0.2.1 && ./configure -q && make -s -j"$(nproc)" && sudo make -s install && sudo ldconfig && cd /tmp
    fi
    wget -q https://downloads.xiph.org/releases/opus/opus-tools-0.2.tar.gz && tar xzf opus-tools-0.2.tar.gz
    cd opus-tools-0.2 && ./configure -q && make -s -j"$(nproc)" && sudo make -s install ) > /tmp/opus_build.log 2>&1 || echo "   opus-tools build failed: see /tmp/opus_build.log"
  hash -r
fi
opusenc --version | head -1

echo "== 4/8 Python environment (~/w10env)"
[ -d ~/w10env ] || python3 -m venv --system-site-packages ~/w10env
source ~/w10env/bin/activate
pip -q install --upgrade pip
python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null || pip -q install torch
pip -q install jupyter nbconvert ipykernel gdown transformers soundfile pandas matplotlib scikit-learn scipy \
    webrtc-noise-gain huggingface_hub pyarrow librosa
python -m ipykernel install --user --name w10 --display-name w10 > /dev/null

echo "== 5/8 files from Google Drive"
if [ -n "$LINK" ]; then gdown --folder "$LINK" -O /kaggle/input/fyp; fi
if [ -n "$CALLS" ]; then gdown --folder "$CALLS" -O /kaggle/working/calls_raw; fi
Z=$(find /kaggle/input/fyp ~ -maxdepth 3 -name fyp_kaggle.zip 2>/dev/null | head -1)
[ -n "$Z" ] && { unzip -q -o "$Z" -d /kaggle/input/fyp/unzipped && rm -f "$Z"; }
B=$(find ~ -maxdepth 1 -name LA_model.pth | head -1); [ -n "$B" ] && mv "$B" /kaggle/input/fyp/
NB=$(find /kaggle/input/fyp ~ -maxdepth 3 -name 'week14_seeds_thunder.ipynb' | head -1)
[ -n "$NB" ] && cp "$NB" /kaggle/working/week14.ipynb

echo "== 6/8 ffmpeg with AMR-NB"
T=$(find /kaggle/input/fyp ~ -maxdepth 3 -name 'ffmpeg-release-amd64-static.tar.xz' | head -1)
if [ -n "$T" ] && [ ! -x /kaggle/working/ffs/ffmpeg ]; then
  mkdir -p /kaggle/working/ffs && tar -xf "$T" -C /kaggle/working/ffs --strip-components=1
fi

echo "== 7/8 ASVspoof 2019 LA (7.6 GB) from Zenodo, 16 connections, checksum, unzip"
if [ ! -d /kaggle/la19/LA/ASVspoof2019_LA_train/flac ]; then
  aria2c -x 16 -s 16 -c -q --console-log-level=warn --summary-interval=60 -d /kaggle/la19 -o LA.zip \
      "https://zenodo.org/records/6906306/files/LA.zip?download=1" \
    || wget -c -q --show-progress -O /kaggle/la19/LA.zip "https://zenodo.org/records/6906306/files/LA.zip?download=1"
  echo "30c98f11d8b2bc21f2c257bfd78bb5c5  /kaggle/la19/LA.zip" | md5sum -c -
  unzip -q /kaggle/la19/LA.zip -d /kaggle/la19 && rm -f /kaggle/la19/LA.zip
fi

echo "== 8/8 checks"
python - <<'PY'
import torch, glob, os, subprocess, re, tempfile, numpy as np, soundfile as sf
ok = True
def show(name, good, extra=''):
    global ok; ok &= bool(good); print(f'{name:32s}', ('ok ' if good else 'PROBLEM ') + str(extra))
show('GPU', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')
for n in ['subset.csv', 'Best_LA_model_for_DF.pth', 'LA_model.pth']:
    show(n, glob.glob(f'/kaggle/input/**/{n}', recursive=True))
show('notebook week14.ipynb', os.path.exists('/kaggle/working/week14.ipynb'))
rec = [f for f in glob.glob('/kaggle/working/calls_raw/**/*', recursive=True) if os.path.isfile(f)
       and re.search(r'(?i)(whatsapp[ _-]*0*\d+|no[ _-]?call[ _-]*0*\d+|20261215_0[01]\d{4})', os.path.basename(f))]
show('call recordings', len(rec) >= 40, f'{len(rec)} (expected 40)')
ff = '/kaggle/working/ffs/ffmpeg'
show('ffmpeg with AMR-NB', os.path.exists(ff) and 'libopencore_amrnb' in subprocess.run([ff, '-hide_banner', '-encoders'], capture_output=True, text=True).stdout)
n = len(glob.glob('/kaggle/la19/LA/ASVspoof2019_LA_train/flac/*.flac'))
show('LA training clips', n == 25380, f'{n} (expected 25380)')
with tempfile.TemporaryDirectory() as d:          # the exact Opus packet-loss commands the notebook uses
    sf.write(f'{d}/in8.wav', (0.1 * np.random.default_rng(0).standard_normal(16000)).astype('float32'), 8000)
    a = subprocess.run(['opusenc', '--quiet', '--bitrate', '8', '--speech', '--framesize', '20', f'{d}/in8.wav', f'{d}/a.opus'], capture_output=True, text=True)
    b = subprocess.run(['opusdec', '--quiet', '--rate', '16000', '--packet-loss', '10', f'{d}/a.opus', f'{d}/o.wav'], capture_output=True, text=True) if a.returncode == 0 else a
    show('Opus packet loss (opus-tools)', a.returncode == 0 and b.returncode == 0, (a.stderr or b.stderr).strip()[:150])
print('\nALL CHECKS OK' if ok else '\nSOME CHECKS FAILED: send me this output before starting the run')
PY
echo "Next: type export HF_TOKEN=..., export HF_BACKUP_REPO=Kith12/fyp-week13-backup, export HF_WRITE_TOKEN=..., export W14_ARMS=codec (control on the second instance), then: bash thunder_run.sh week14.ipynb"
