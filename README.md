# call-channel-deepfake-drift

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24440109.svg)](https://doi.org/10.5281/zenodo.24440109)

Code, notebooks and per-utterance results for:

> K. K. Kaluarachchi, A. Aponso, and M. Edirisooriya, "Low-Bitrate Coding Pushes Genuine Speech Toward Spoof in Self-Supervised Deepfake Detectors: A Layer-Wise Analysis," submitted to *IEEE Access*, 2026.

This release (**v1.2.1**) matches manuscript **v2.16**. No audio is redistributed: not from ASVspoof, RTCFake or ElevenLabs/Respeecher, and not the WhatsApp re-recordings.

**DOIs.** `10.5281/zenodo.24440109` is the *concept* DOI: it always resolves to the newest release (the badge above). Each release also has its own *version* DOI, shown on its Zenodo page. The paper cites the version DOI of the release that matches it.

## What the study does

ASVspoof 2019 LA evaluation audio (1,988 utterances) is passed through 22 sample-aligned call stages (band-limiting, resampling, G.711, AMR-NB/WB, GSM, Opus, frame and packet loss, WebRTC processing) and 12 held-out channels. Three frozen detectors built on XLS-R (two SSL-AASIST checkpoints and XLSR-SLS), plus the raw-waveform AASIST for behaviour, score each clean and call copy. The call-induced drift is followed through the 24 XLS-R layers, tested by adding it to clean activations and removing it from call activations (with orthogonal, random and harmless-codec controls), and related to how much each channel hurts each detector. External checks: ASVspoof 2021 LA (real transmission), RTCFake (paired real-app recordings), ElevenLabs/Respeecher fakes, and ten WhatsApp calls of our own with a no-call control.

## Repository layout

```
pilot_lib.py        shared code: call-stage simulator, codec-delay alignment, detector loaders,
                    layer taps and interventions (LayerShift), metrics
subset.csv          the 1,988 evaluation and 998 development utterances (ASVspoof 2019 LA, seed 1234)
notebooks/          one notebook per stage of the work (week1 ... week8), see below
scores/, scores_B/  per-utterance scores per call stage, checkpoints A and B (eval__<stage>.csv)
week1/              behaviour per stage
week2/              layer geometry, probes, first test-time correction, threshold robustness, ElevenLabs
week3/              layer sweep, baselines at the chosen layer, call gate, ASVspoof 2021 LA,
                    random directions, fit/test split, speaker-level bootstrap
week04/             all 22 stages for A, B and XLSR-SLS: behaviour, layer geometry, drifts,
                    axis/orthogonal split, drift-to-rejection predictor
week5/              12 held-out channels, multi-split layer choice, nearest attacks,
                    transplant by layer, raw AASIST
week6/              RTCFake paired offline/online scores, layers and correction
week7/              confirmatory test (protocol, manifest, per-trial scores), equal tuning,
                    codec-agnostic gate, controlled Opus packet loss, margin-aware prediction
week8/              own WhatsApp calls: playlist manifest, call log, alignment quality,
                    per-clip scores, drift by layer, call-level statistics
```

## Which file reproduces what (numbering as in manuscript v2.16)

| Paper | File(s) |
|---|---|
| Table 2 (call stages) | `pilot_lib.py` (stage definitions) |
| Fig. 1, Table 3 (behaviour per stage, A and B) | `week1/summary_week1.csv`; per utterance: `scores/`, `scores_B/` |
| Table 4 (realistic channels) | `scores/eval__*`; `week2/week2_results.csv`; all detectors: `week04/behaviour_all_stages.csv` |
| Sec. IV-D (threshold robustness) | `week2/week2_threshold_robustness.csv` |
| Sec. IV-F (silence, loudness, floor) | `scores/*__rms.csv`, `scores/*__trim.csv`, `week3/shortcut_controls.csv` |
| Sec. IV-G (ElevenLabs/Respeecher) | `week2/elevenlabs_scores.csv` |
| Sec. IV-H (other detectors) | `week04/behaviour_all_stages.csv`, `week04/sls_gates.csv`, `week5/aasist_week4_stages.csv` |
| Sec. IV-I (controlled packet loss) | `week7/packet_loss_controlled.csv` |
| Fig. 2, Sec. V-A, V-C (layer geometry, probes) | `week2/inside_geometry.csv`, `week2/inside_probes.csv`, `week04/geometry_all_stages.csv` |
| Fig. 3 (noise vs coding by layer) | `week5/heldout_stages.csv` (columns `proj_L0`...`proj_L23`), `week04/geometry_all_stages.csv` |
| Sec. V-B (transplant), Table 6 (axis split) | `week5/transplant_by_layer.csv`, `week04/axis_split.csv` |
| Sec. V-D (nearest attacks) | `week5/nearest_attack.csv` |
| Table 5 (corrections by layer) | `week2/test_time_fix.csv`, `week3/layer_sweep.csv` |
| Fig. 4 (layer sweep, chosen layer) | `week3/layer_sweep.csv`, `week3/chosen_layers.json`; other splits: `week5/multi_split_layer_choice.csv` |
| Table 7 (baselines at layer 17), speaker intervals | `week3/baselines_at_chosen_layer.csv`, `week3/random_draws_L17.csv`, `week3/speaker_level_bootstrap.csv` (`python week3/speaker_bootstrap.py`) |
| Table 8 (operating point), call gate | `week3/baselines_at_chosen_layer.csv`, `week3/gate_end_to_end.csv`, `week3/gate_detection.csv` |
| Table 9 (confirmatory test) | `week7/confirmatory_results.csv`, `week7/fresh_scores_<stage>.csv`, `week7/confirmatory_per_attack.csv`, `week7/protocol.json` |
| Sec. V-E (equal tuning, codec-agnostic gate) | `week7/equal_tuning.csv`, `week7/equal_tuning_layer_choice.csv`, `week7/gate_codec_agnostic.csv` |
| Table 10, Fig. 5 (ASVspoof 2021 LA) | `week3/la21_behaviour.csv`, `week3/la21_geometry.csv`, `week3/la21_transplant.csv` |
| Sec. V-G (RTCFake) | `week6/rtcfake_dev_pair_scores.csv`, `week6/rtcfake_summary.csv`, `week6/rtcfake_layers.csv`, `week6/rtcfake_correction_A.csv` |
| Sec. V-H (own WhatsApp calls) | `week8/realcall_scores.csv`, `week8/realcall_effects_ci.csv`, `week8/realcall_drift_layers.csv`, `week8/realcall_per_clip.csv`, `week8/realcall_correction_A.csv`, `week8/alignment_quality.csv`, `week8/call_log.csv`; call-level statistics: `python week8/week8_call_level_stats.py` |
| Sec. VI-A, Fig. 6 (drift ranks damage) | `week04/predictor_table.csv`, `week04/predictor_correlations.csv` |
| Table 11 (held-out channels) | `week5/heldout_stages.csv` |
| Sec. VI-C (across corpora) | `week7/rtcfake_margin_aware_prediction.csv`, `week8/realcall_margin_prediction.csv` |

Scores are each detector's bona fide logit (higher = more genuine). Rates use each detector's clean development EER threshold. The CSV column `actDCF_asv5` is the ASVspoof 5 detection cost at that threshold (DCF<sub>thr</sub> in the paper), not the official Bayes-threshold actDCF.

## Notebooks

| Notebook | Runs on | Produces |
|---|---|---|
| `week1_pilot_ssl_aasist.ipynb` | Colab, T4 | `week1/`, `scores/`, `scores_B/` |
| `week2_inside_channels_shortcut.ipynb` | Colab, T4 | `week2/` |
| `week03_notebook.ipynb` (`week3_soundness_tests.ipynb` on Colab) | Kaggle, T4 | `week3/` |
| `Week04- does the mechanism predict damage.ipynb` | Kaggle, T4 x2 | `week04/` |
| `week5-prediction on unseen channels.ipynb` | Kaggle, T4 x2 | `week5/` |
| `week6-rtcfake.ipynb` | Kaggle, T4 x2 | `week6/` |
| `week7- confirmatory test, fair baselines, codec-agnostic gate, controlled packet loss.ipynb` | Kaggle, T4 x2 | `week7/` |
| `week8-own whatsapp calls.ipynb` | Kaggle, T4 x2 | `week8/` |

Each notebook skips steps whose outputs already exist. Where a notebook expects data from Google Drive, the link is replaced by `<YOUR_GOOGLE_DRIVE_LINK>`: put your own copy of the data there, or attach it as a Kaggle Dataset.

## Detectors and data

- **SSL-AASIST** (Tak et al., Odyssey 2022), code from [TakHemlata/SSL_Anti-spoofing](https://github.com/TakHemlata/SSL_Anti-spoofing) at commit `4acaa61`, XLS-R 300M front end. Checkpoint A = `Best_LA_model_for_DF.pth`, checkpoint B = `LA_model.pth`. All weights frozen.
- **XLSR-SLS**: Hugging Face `SpeechAntiSpoofingBenchmarks/XLSR-SLS`. **AASIST**: [clovaai/aasist](https://github.com/clovaai/aasist) at commit `a04c986`.
- **ASVspoof 2019 LA**: [Edinburgh DataShare](https://datashare.ed.ac.uk/handle/10283/3336); the confirmatory set (week 7) used the Hugging Face copy `SpeechAntiSpoofingBenchmarks/ASVspoof2019_LA`.
- **ASVspoof 2021 LA**: [asvspoof.org](https://www.asvspoof.org/index2021.html); Hugging Face copy `SpeechAntiSpoofingBenchmarks/ASVspoof2021_LA`.
- **RTCFake**: Hugging Face `JunXueTech/RTCFake` (gated; registration and acceptance of its terms are required). We use the English development pairs.
- **ElevenLabs and Respeecher fakes**: Mendeley Data, doi:10.17632/79g59sp69z.1.
- **WhatsApp calls (week 8)**: 150 test-half ASVspoof 2019 LA clips replayed from a laptop loudspeaker into a Samsung Galaxy S21 Ultra, sent over ten WhatsApp calls between two of the first author's accounts and captured on WhatsApp Desktop; each playlist was also recorded without a call. Only scores, the manifest and the call log are released.

## Reproducing

1. Obtain the datasets and checkpoints above. Place the audio listed in `subset.csv` and the checkpoints as each notebook's first cells describe.
2. Run the notebooks in order (week 1 to week 8). GPU: one or two NVIDIA T4.
3. The speaker split is deterministic: speakers sorted, shuffled with `numpy.random.default_rng(1234)`, first half fit (33 speakers, 1,063 utterances), second half test (34 speakers, 925 utterances); see `week3/fit_test_split.csv`.

Notes: G.711 frame loss is seeded per utterance. Outside week 7, Opus packet loss uses `opusdec --packet-loss`, which draws losses from an unseeded generator, so every file gets the same loss pattern at a given rate; week 7 uses one libopus encoder/decoder with five seeded patterns per rate. Encoders through ffmpeg 7.0.2: libopencore-amrnb (AMR-NB), libvo-amrwbenc (AMR-WB), libopus (Opus), libgsm (GSM full rate).

## Citation

Please cite the paper and this archive. Citation metadata for all three authors is in `CITATION.cff`.

## License

Code: MIT (see `LICENSE`). The datasets and checkpoints keep their own licences and are not redistributed here.
