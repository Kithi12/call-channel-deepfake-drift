# call-channel-deepfake-drift

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24440109.svg)](https://doi.org/10.5281/zenodo.24440109)

Code, notebooks and per-utterance results for:

> K. K. Kaluarachchi, A. Aponso, L. Chandradeva, and M. Edirisooriya, "Low-Bitrate Coding Pushes Genuine Speech Toward Spoof in XLS-R-Based Deepfake Detectors: A Layer-Wise Analysis," submitted to *IEEE Access*, 2026.

This release (v1.8.1) matches the submitted manuscript of December 2026. It adds no new runs. It lists which results are released per utterance and which as summaries, describes the use of AI tools, and updates the figure scripts. v1.8.0 added scripts that recompute the new columns of Tables 4 and 5 and the alignment check of Section III-C, and that redraw Figs. 1, 3 and 4. v1.7.0 added three new seeds per arm for the codec-augmented fine-tuning (`week14/`, Table 11). v1.6.0 added the repeated codec-augmentation pilot with all 22 stages, held-out channels and real calls (`week13/`, Table 11), the multi-layer intervention (Section V-B) and speaker-level intervals for Table 7 to v1.5.0.

**DOIs.** `10.5281/zenodo.24440109` is the *concept* DOI: it always resolves to the newest release (the badge above). Each release also has its own *version* DOI, shown on its Zenodo page. The paper cites the version DOI of the release that matches it.

## What the study does

ASVspoof 2019 LA evaluation audio (1,988 utterances) is passed through 22 call stages (band-limiting, resampling, G.711, AMR-NB/WB, GSM, Opus, frame and packet loss, WebRTC processing) and 12 held-out channels. Each copy is aligned to its clean original by cross-correlation, which is not exact for every pair (Section III-C of the paper). Three frozen detectors built on XLS-R (two SSL-AASIST checkpoints and XLSR-SLS), plus the raw-waveform AASIST for behaviour, score each clean and call copy. The call-induced drift is followed through the 24 XLS-R layers, tested per utterance by adding it to clean activations and removing it from call activations (with orthogonal, random and harmless-codec controls), and related to how much each channel hurts each detector. Frozen HuBERT Large, WavLM Large and XLS-R backbones are checked the same way, and checkpoint A is fine-tuned with and without codec-augmented training audio. External checks: ASVspoof 2021 LA (real transmission), RTCFake (paired real-app recordings), ElevenLabs/Respeecher fakes, and our own calls: ten WhatsApp calls with a no-call control, and twenty SIM-to-SIM mobile calls (ten on 2G, ten on 4G).

## Repository layout

```
pilot_lib.py        shared code: call-stage simulator, codec-delay alignment, detector loaders,
                    layer taps and interventions (LayerShift), metrics
subset.csv          the 1,988 evaluation and 998 development utterances (ASVspoof 2019 LA, seed 1234)
notebooks/          one notebook per stage of the work (week1 ... week14), see below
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
week8/              own calls: WhatsApp (playlist manifest, call log, alignment, per-clip scores,
                    drift by layer, call-level statistics), SIM calls (sim_*), crop-shift check (cropshift_*)
week9/              HuBERT Large and WavLM Large: trained heads, behaviour, geometry,
                    axis/orthogonal intervention, drift-to-damage ranks
week9_xlsr/         frozen, pretrained XLS-R 300M with the same head and training clips:
                    behaviour, geometry, axis/orthogonal intervention, drift-to-damage ranks
week10/             verification runs: port parity, provenance, speaker split, speaker-resampled
                    geometry, per-utterance intervention with controls (A, B, XLSR-SLS)
week10/analysis/    speaker-clustered bootstrap, predictor baselines, local parity checks
week11/             layer-17 interventions on real calls (WhatsApp, SIM 2G/4G) and RTCFake,
                    dose-response on the simulated core stages
week12/             codec-augmented fine-tuning of checkpoint A and its no-codec control:
                    training log, 22-stage behaviour, geometry, intervention, confirmatory test
week13/             the fine-tuning pilot repeated (weights kept), all 22 stages, held-out channels, real calls,
                    and the multi-layer intervention on the frozen detectors
week14/             three new seeds (11, 22, 33) per fine-tuning arm, codec and control: all 22 stages, held-out
                    channels, confirmatory set, real calls (Table 11; weights not released)
tools/thunder/      scripts used to run notebooks on a rented GPU (Thunder Compute,
                    NVIDIA L40 and RTX A6000)
tools/recompute_tables_4_5.py  mid-gap column of Table 4, EER in Table 5, alignment check (Sec. III-C)
tools/plot_fig1_3_4.py         redraws Figs. 1, 3 and 4 from the released scores
tools/relabel_fig5.py          changes only the y-axis label of Fig. 5
```

## Which file reproduces what (numbering as in the submitted manuscript)

| Paper | File(s) |
|---|---|
| Table 2 (call stages) | `pilot_lib.py` (stage definitions) |
| Sec. III-A, IV-A (port parity, provenance) | `week10/parity_released_weights.csv`, `week10/provenance.json`, `week10/environment.json`; local checks: `week10/analysis/parity/` |
| Fig. 1, Table 3 (behaviour per stage, A and B) | `week1/summary_week1.csv`; per utterance: `scores/`, `scores_B/`; plot: `python tools/plot_fig1_3_4.py . <output folder>` |
| Table 4 (realistic channels) | `scores/eval__*`; `week2/week2_results.csv`; all detectors: `week04/behaviour_all_stages.csv`; mid-gap column: `python tools/recompute_tables_4_5.py` |
| Sec. III-C (alignment check) | column `lag` in `scores/eval__*.csv`; `python tools/recompute_tables_4_5.py` |
| Speaker-clustered intervals (Sec. III-D, IV) | `week10/analysis/speaker_bootstrap_2000.csv` (`python week10/analysis/speaker_bootstrap.py`); `week10/speaker_split.csv` |
| Sec. IV-D (threshold robustness) | `week2/week2_threshold_robustness.csv` |
| Sec. IV-F (silence, loudness, floor) | `scores/*__rms.csv`, `scores/*__trim.csv`, `week3/shortcut_controls.csv` |
| Sec. IV-G (ElevenLabs/Respeecher) | `week2/elevenlabs_scores.csv` |
| Sec. IV-H (other detectors) | `week04/behaviour_all_stages.csv`, `week04/sls_gates.csv`, `week5/aasist_week4_stages.csv` |
| Sec. IV-I (controlled packet loss) | `week7/packet_loss_controlled.csv` |
| Fig. 2, Sec. V-A, V-C (layer geometry, probes; plot: `python week2/plot_fig2.py week2/inside_geometry.csv fig2.pdf`) | `week2/inside_geometry.csv`, `week2/inside_probes.csv`, `week04/geometry_all_stages.csv`; speaker-resampled intervals: `week10/geometry_speaker_intervals.csv` |
| Fig. 3 (noise vs coding by layer) | `week5/heldout_stages.csv` (columns `proj_L0`...`proj_L23`), `week04/geometry_all_stages.csv`; plot: `tools/plot_fig1_3_4.py` |
| Table 5, Sec. V-B (per-utterance intervention with controls; EER: `python tools/recompute_tables_4_5.py`) | `week10/intervention_results_v2.csv`; per utterance: `week10/intervention_scores_v2_<A,B,SLS,SLSm>_L17_<stage>.csv` (SLSm = XLSR-SLS on the logit margin); sample and protocol: `week10/intervention_sample.csv`, `week10/protocol10.json`; earlier run: `week10/intervention_results.csv`; earlier transplant: `week5/transplant_by_layer.csv`, `week04/axis_split.csv` |
| Sec. V-B (equal-norm random control, development-attack axis, frame-level patching) | `week10/intervention_results_v3.csv`, `week10/intervention_summary_v3.csv`, `week10/intervention_results_v4_frames.csv`, `week10/w10c_scores_*.npz`, `week10/w10d_scores_*.npz`, `week10/devaxis_*.npy`, `week10/week10e_summary.txt` |
| Sec. V-D (nearest attacks) | `week5/nearest_attack.csv` |
| Table 6 (corrections by layer) | `week2/test_time_fix.csv`, `week3/layer_sweep.csv` |
| Fig. 4 (layer sweep, chosen layer) | `week3/layer_sweep.csv`, `week3/chosen_layers.json`; plot: `tools/plot_fig1_3_4.py`; other splits: `week5/multi_split_layer_choice.csv` |
| Table 7 (baselines at layer 17) | `week3/baselines_at_chosen_layer.csv`, `week3/random_draws_L17.csv`, `week3/speaker_level_table7.csv` (speaker-level intervals, `week3/speaker_level_table7.py`), `week3/speaker_level_bootstrap.csv` (`python week3/speaker_bootstrap.py`) |
| Sec. V-E (operating point, a table in earlier versions), call gate | `week3/baselines_at_chosen_layer.csv`, `week3/gate_end_to_end.csv`, `week3/gate_detection.csv` |
| Table 8 (confirmatory test) | `week7/confirmatory_results.csv`, `week7/fresh_scores_<stage>.csv`, `week7/confirmatory_per_attack.csv`, `week7/protocol.json` |
| Sec. V-E (equal tuning, codec-agnostic gate) | `week7/equal_tuning.csv`, `week7/equal_tuning_layer_choice.csv`, `week7/gate_codec_agnostic.csv` |
| Table 9 (ASVspoof 2021 LA; per-layer shares, a figure in earlier versions) | `week3/la21_behaviour.csv`, `week3/la21_geometry.csv`, `week3/la21_transplant.csv` |
| Sec. V-G (RTCFake) | `week6/rtcfake_dev_pair_scores.csv`, `week6/rtcfake_summary.csv`, `week6/rtcfake_layers.csv`, `week6/rtcfake_correction_A.csv` |
| Sec. V-H (own WhatsApp calls) | `week8/realcall_scores.csv`, `week8/realcall_effects_ci.csv`, `week8/realcall_drift_layers.csv`, `week8/realcall_per_clip.csv`, `week8/realcall_correction_A.csv`, `week8/alignment_quality.csv`, `week8/call_log.csv`; call-level statistics: `python week8/week8_call_level_stats.py` |
| Sec. V-H (own SIM calls) | `week8/sim_call_log.csv`, `week8/sim_scores.csv`, `week8/sim_behaviour.csv`, `week8/sim_drift.csv`, `week8/sim_perclip.csv`, `week8/sim_alignment_quality.csv`, `week8/sim_summary.txt` |
| Sec. V-H (crop boundaries) | `week8/cropshift_scores.csv`, `week8/cropshift_summary.csv`, `week8/cropshift_summary.txt` |
| Table 10, Sec. V-H (interventions on real calls and RTCFake) | `week11/realcall_intervention_results.csv`; per clip: `week11/realcall_intervention_scores_<set>_<A,B,SLS>_L17.csv`; per set and detector: `week11/rows_<set>_<detector>.csv`; RTCFake pairs: `week11/rtcfake_pairs.csv`; protocol: `week11/protocol11.json`; summary: `week11/week11_summary.txt` |
| Sec. V-B (dose-response) | `week11/dose_response.csv`, `week11/dose_<A,B,SLS>.csv` |
| Sec. VI-A, Fig. 5 (drift ranks damage) | `week04/predictor_table.csv`, `week04/predictor_correlations.csv` |
| Sec. VI-B (held-out channels, predictor baselines; a table in earlier versions) | `week5/heldout_stages.csv`; baselines: `week10/analysis/predictor_results.csv`, `week10/analysis/predictor_fits.csv` (`python week10/analysis/predictor_baselines.py`) |
| Sec. VI-B (across corpora) | `week7/rtcfake_margin_aware_prediction.csv`, `week8/realcall_margin_prediction.csv` |
| Sec. VI-C (frozen HuBERT, WavLM and XLS-R) | `week9_xlsr/` (frozen XLS-R); `week9/week9_summary_L17.txt`, `week9/axis_split_L17.csv`, `week9/behaviour_22_stages.csv`, `week9/geometry_22_stages.csv`, `week9/drift_ranks_damage.csv`, `week9/heads.json`, `week9/head_HUB.pt`, `week9/head_WLM.pt`, `week9/week9_layers.png`; layer 9: `week9/axis_split_L9.csv`, `week9/week9_summary_L9.txt` |
| Sec. VI-D (first run of the fine-tuning pilot) | `week12/week12_summary.txt`, `week12/protocol12.json`, `week12/train_log.csv`, `week12/train_list.csv`, `week12/behaviour_22_stages.csv`, `week12/confirmatory.csv`, `week12/fresh_manifest.csv`, `week12/geometry.csv`, `week12/intervention_L17.csv`, `week12/int_<model>_<stage>.csv`, `week12/ranking.csv` (summaries; the fine-tuned weights, 3.8 GB each, are not released) |
| Table 11, Sec. VI-D (repeated fine-tuning pilot: 22 stages, held-out channels, real calls, layer-17 intervention, confirmatory) | `week13/week13_summary.txt`, `week13/protocol13.json`, `week13/train_log.csv`, `week13/behaviour_22_stages.csv`, `week13/heldout_12.csv`, `week13/realcall_finetuned.csv` (per clip: `week13/realcall_scores_<set>_<A,control,codec>.csv`), `week13/geometry.csv`, `week13/intervention_L17.csv`, `week13/confirmatory.csv` (summaries; the fine-tuned weights are not released) |
| Table 11, Sec. VI-D (three seeds per arm, mean and SD) | `week14/table11_summary_<codec,control>.csv`, per seed `week14/table11_per_seed_<codec,control>.csv`, `week14/week14_summary_<codec,control>.txt`, `week14/protocol14_<codec,control>.json`, `week14/train_log_<codec,control>.csv`, `week14/behaviour_22_stages_*.csv`, `week14/heldout_12_*.csv`, `week14/confirmatory_*.csv`, `week14/realcall_seeds_*.csv` (per clip: `week14/realcall_scores_<set>_<arm>_s<seed>.csv`), `week14/geometry_*.csv` |
| Sec. V-B (intervention at layers 11, 17, 21 and 23, frozen A, B and XLSR-SLS) | `week13/multilayer_intervention.csv`, `week13/multilayer_<A,B,SLS>.csv` (summaries) |

Scores are each detector's bona fide logit (higher = more genuine). Rates use each detector's clean development EER threshold. The CSV column `actDCF_asv5` is the ASVspoof 5 detection cost at that threshold (DCF<sub>thr</sub> in the paper), not the official Bayes-threshold actDCF.

## Notebooks

| Notebook | Runs on | Produces |
|---|---|---|
| `week1_pilot_ssl_aasist.ipynb` | Colab, T4 | `week1/`, `scores/`, `scores_B/` |
| `week2_inside_channels_shortcut.ipynb` | Colab, T4 | `week2/` |
| `week03_notebook.ipynb` (`week3_soundness_tests.ipynb` on Colab) | Kaggle, T4 (one GPU used) | | `week3/` |
| `Week04- does the mechanism predict damage.ipynb` | Kaggle, T4 (one GPU used) | `week04/` |
| `week5-prediction on unseen channels.ipynb` | Kaggle, T4 (one GPU used) | `week5/` |
| `week6-rtcfake.ipynb` | Kaggle, T4 (one GPU used) | `week6/` |
| `week7- confirmatory test, fair baselines, codec-agnostic gate, controlled packet loss.ipynb` | Kaggle, T4 (one GPU used) | `week7/` |
| `week8-own whatsapp calls.ipynb` | Kaggle, T4 (one GPU used) | `week8/` (WhatsApp) |
| `week8_cropshift_sim_kaggle.ipynb` | Colab, T4 | `week8/` (`sim_*`, `cropshift_*`) |
| `week9_backbones_kaggle.ipynb` | Kaggle, GPU | `week9/` |
| `week9_layer9_rerun.ipynb` (reuses the saved heads) | Thunder Compute, RTX A6000 | `week9/axis_split_L9.csv` |
| `week9_xlsr_frozen.ipynb` (frozen XLS-R control, Section VI-C) | Thunder Compute, RTX A6000 | `week9_xlsr/` |
| `week10_verification_kaggle.ipynb` (`week10_verification_colab.ipynb` on Colab) | Thunder Compute, L40 | `week10/` |
| `week10b_removal_controls_colab.ipynb` (removal controls, XLSR-SLS logit margin; Table 5) | Colab, T4 | `week10/*_v2*` |
| `week10c_controls_colab.ipynb` (equal-norm random control, development-attack axis; Section V-B) | Colab, T4 | `week10/*_v3*`, `week10/w10c_scores_*`, `week10/devaxis_*` |
| `week10d_frames_colab.ipynb` (frame-level patching, norm-matched orthogonal control; Section V-B) | Colab, T4 | `week10/*_v4_frames*`, `week10/w10d_scores_*` |
| `week10e_finish_kaggle.ipynb` (finishes week 10c for checkpoint B under G.711 with loss and Opus, and XLSR-SLS) | Kaggle, T4 | `week10/*_v3*`, `week10/w10c_scores_*`, `week10/week10e_summary.txt` |
| `week11_realcall_interventions_thunder.ipynb` (`_colab` and `_kaggle` variants; resumes from saved `rows_*.csv`) | Colab, then Thunder Compute, RTX A6000 | `week11/`; executed copy: `week11/week11_executed_thunder.ipynb` (its week 8 figure cell failed to render a label, which no result uses) |
| `week12_finetune_thunder.ipynb` (two fine-tuning runs, about 1 h each, then evaluation; its Opus packet-loss stages were skipped because that machine's opusenc lacked `--speech`) | Thunder Compute, RTX A6000 | `week12/`; executed copy: `week12/week12_executed_thunder.ipynb` |
| `week13_finetune_realcalls_thunder.ipynb` (repeats week 12 with opus-tools 0.2, keeps the weights, adds held-out channels, real calls and the multi-layer intervention; stops if any stage is missing; optional backup of each result to a private Hugging Face repository) | Thunder Compute, RTX A6000 | `week13/`; executed copy: `week13/week13_executed_thunder.ipynb` (its week 8 figure cell failed to render a label, which no result uses) |
| `week14_seeds_thunder.ipynb` (the week-13 fine-tuning with three new seeds per arm; set `W14_ARMS` to run one arm per instance; every model's weights and results backed up to a private Hugging Face repository) | Thunder Compute, two RTX A6000 instances | `week14/`; executed copies: `week14/week14_executed_<codec,control>_thunder.ipynb` (the same week 8 figure cell failed to render a label, which no result uses) |

Each notebook skips steps whose outputs already exist. Where a notebook expects data from Google Drive, the link is replaced by `<YOUR_GOOGLE_DRIVE_LINK>` or left blank: put your own copy of the data there, or attach it as a Kaggle Dataset. To run a notebook on a rented GPU with the same `/kaggle/...` paths, see `tools/thunder/` (`bash thunder_setup.sh "<DRIVE_FOLDER_LINK>"`, then `bash thunder_run.sh <notebook>`; week 11 and week 12 have their own setup scripts, `thunder_setup_w11.sh`, `thunder_setup_w12.sh` and `thunder_setup_w13.sh`; the last two download ASVspoof 2019 LA from Zenodo record 6906306, and the last builds opus-tools 0.2 for the Opus packet-loss stages). Hugging Face and Kaggle credentials are read from the environment or the platform's secrets and are never stored in a notebook.

## Detectors and data

- **SSL-AASIST** (Tak et al., Odyssey 2022), code from [TakHemlata/SSL_Anti-spoofing](https://github.com/TakHemlata/SSL_Anti-spoofing) at commit `4acaa61`, XLS-R 300M front end. Checkpoint A = `Best_LA_model_for_DF.pth`, checkpoint B = `LA_model.pth`. All weights frozen. Our port's parity with the original code is in `week10/parity_released_weights.csv`; checkpoint hashes are in `week10/provenance.json`.
- **XLSR-SLS**: Hugging Face `SpeechAntiSpoofingBenchmarks/XLSR-SLS`. **AASIST**: [clovaai/aasist](https://github.com/clovaai/aasist) at commit `a04c986`.
- **HuBERT Large** (`facebook/hubert-large-ll60k`) and **WavLM Large** (`microsoft/wavlm-large`) from Hugging Face, frozen, each with a small head trained on ASVspoof 2019 LA train (`week9/heads.json`, `week9/train_manifest.csv`).
- **ASVspoof 2019 LA**: [Edinburgh DataShare](https://datashare.ed.ac.uk/handle/10283/3336); the confirmatory set (week 7) used the Hugging Face copy `SpeechAntiSpoofingBenchmarks/ASVspoof2019_LA`.
- **ASVspoof 2021 LA**: [asvspoof.org](https://www.asvspoof.org/index2021.html); Hugging Face copy `SpeechAntiSpoofingBenchmarks/ASVspoof2021_LA`.
- **RTCFake**: Hugging Face `JunXueTech/RTCFake` (gated; registration and acceptance of its terms are required). We use the English development pairs.
- **ElevenLabs and Respeecher fakes**: Mendeley Data, doi:10.17632/79g59sp69z.1.
- **WhatsApp calls (week 8)**: 150 test-half ASVspoof 2019 LA clips replayed from a laptop loudspeaker into a Samsung Galaxy S21 Ultra, sent over ten WhatsApp calls between two of the first author's accounts and captured on WhatsApp Desktop; each playlist was also recorded without a call. Only scores, the manifest and the call log are released.
- **SIM calls (week 8)**: the same ten playlists replayed the same way into the S21 Ultra (SLT-Mobitel) and sent over ordinary mobile calls to a Tecno BG6m (Dialog) in another room, recorded with the Tecno's built-in call recorder (AAC, 16 kHz, about 25 kbit/s). Ten calls with both phones on 2G and ten on 4G; both sets are narrowband (band edge about 3.6 kHz). Only scores and the call log (`week8/sim_call_log.csv`) are released.

## Reproducing

1. Obtain the datasets and checkpoints above. Place the audio listed in `subset.csv` and the checkpoints as each notebook's first cells describe.
2. Run the notebooks in order (week 1 to week 13). GPU: one or two NVIDIA T4, or one NVIDIA L40 or RTX A6000 (used for weeks 11 and 12).
3. The speaker split is deterministic: speakers sorted, shuffled with `numpy.random.default_rng(1234)`, first half fit (33 speakers, 1,063 utterances), second half test (34 speakers, 925 utterances); see `week3/fit_test_split.csv` and `week10/speaker_split.csv`.

Notes: G.711 frame loss is seeded per utterance. Outside week 7, Opus packet loss uses `opusdec --packet-loss`, which draws losses from an unseeded generator, so every file gets the same loss pattern at a given rate; week 7 uses one libopus encoder/decoder with five seeded patterns per rate. Encoders through ffmpeg 7.0.2: libopencore-amrnb (AMR-NB), libvo-amrwbenc (AMR-WB), libopus (Opus), libgsm (GSM full rate). The software versions of the verification run are in `week10/environment.json`.

## What is released per utterance and what as summaries

Per-utterance scores are released for the main behavioural results (checkpoints A and B on all 22 stages), the layer-17 interventions (simulated stages and real calls), the confirmatory test, drift removal (week 3) and the real-call scores.

Only summary values are released for the ASVspoof 2021 LA results (Table 9), the geometry and probe analyses (Figs. 2 and 3), the 12 held-out channels (Fig. 5), the frozen backbones (Section VI-C), the multi-layer intervention (Section V-B), the other Table 6 variants, the controlled packet-loss test, the codec-agnostic gate, the equal-tuning comparison, the corrections on RTCFake and our own calls, and the simulated stages of Section VI-D. Fine-tuned weights and audio are not released.

## Use of AI tools

Claude (Anthropic) and ChatGPT (OpenAI) were used to write first versions of the code and plotting scripts, to help check and interpret result summaries and plan later experiments, and to draft text, as disclosed in the paper. All values come from running the code. Most comments in the notebooks that mention Claude were removed on 16 December 2026 and remain in the earlier archived releases.

## Version History

- **v1.8.1** (December 2026): no new runs. README sections on per-utterance data against summaries and on the use of AI tools; `tools/plot_fig1_3_4.py` updated and `tools/relabel_fig5.py` added (y-axis label of Fig. 5).
- **v1.8.0** (December 2026): no new runs. `tools/recompute_tables_4_5.py` (mid-gap column of Table 4, EER in Table 5, alignment check of Section III-C) and `tools/plot_fig1_3_4.py` (Figs. 1, 3 and 4); the README no longer calls every pair sample-aligned; L. Chandradeva added to the citation file.
- **v1.7.0** (December 2026): three new seeds (11, 22, 33) per arm for the codec-augmented fine-tuning and its control, evaluated on all 22 stages, the held-out channels, the confirmatory set and real calls (`week14/`, `notebooks/week14_seeds_thunder.ipynb`, `tools/thunder/thunder_setup_w14.sh`); Table 11 now reports mean and standard deviation over seeds.
- **v1.6.0** (December 2026): the codec-augmentation pilot repeated with all 22 stages (opus-tools 0.2), the 12 held-out channels, WhatsApp, SIM and RTCFake for A, the control and the codec model, and the intervention at layers 11, 17, 21 and 23 for the frozen detectors (`week13/`); speaker-level intervals for Table 7 (`week3/speaker_level_table7.*`). Table numbering follows the revised manuscript (the operating-point and held-out-prediction tables were removed, so the confirmatory test is Table 8, ASVspoof 2021 Table 9, the real-call intervention Table 10 and the fine-tuning pilot Table 11).
- **v1.5.0** (December 2026): layer-17 interventions on our WhatsApp and SIM calls and on RTCFake, with norm-matched orthogonal, shuffled and equal-norm random controls (`week11/`, Table 11), dose-response on the simulated core stages (`week11/dose_*`, Section V-B), and codec-augmented fine-tuning of checkpoint A with a no-codec control (`week12/`, Section VI-D, Table 13). README numbering follows the manuscript (the ASVspoof 2021 per-layer figure was removed, so the drift-to-damage figure is now Fig. 5 and the held-out-channel table Table 12).
- **v1.4.2** (December 2026): equal-norm random control, development-attack axis and frame-level patching for checkpoints A, B and XLSR-SLS (`week10/*_v3*`, `week10/*_v4_frames*`, Section V-B); README section numbers updated to the final manuscript.
- **v1.4.1** (December 2026): per-utterance removal controls and XLSR-SLS on the logit margin (`week10/*_v2*`, Table 5).
- **v1.4.0** (December 2026): frozen, pretrained XLS-R 300M with the same head and training clips as HuBERT and WavLM (`week9_xlsr/`, Section VI-D); call log carrier fields completed.
- **v1.3.1** (December 2026): layer-9 rerun of the HuBERT/WavLM intervention (`week9/axis_split_L9.csv`, notebook `week9_layer9_rerun.ipynb`; the three Opus packet-loss stages did not run there, so its 22-stage tables are not used), plotting script for Fig. 2, corrected dates of no-call recordings 1–3 in `week8/call_log.csv`, citation metadata fixed.
- **v1.3.0** (December 2026): verification runs and new real-call data for the IEEE Access revision.
  - `week9/`: HuBERT Large and WavLM Large frozen-backbone checks (Sec. VI-D).
  - `week10/`: port parity against the original code, provenance and checkpoint hashes, the speaker split, speaker-resampled geometry intervals, and the per-utterance intervention with controls for A, B and XLSR-SLS (Table 5).
  - `week10/analysis/`: speaker-clustered bootstrap of the behavioural results, predictor baselines (size-only, always-safe) and local parity checks.
  - `week8/`: twenty SIM-to-SIM calls (2G and 4G, SLT-Mobitel to Dialog) and the crop-shift check (offsets of ±20 to ±500 ms) for the WhatsApp and SIM calls.
  - `notebooks/`: week 8 (SIM and crop-shift), week 9 and week 10 notebooks, with Drive links blank.
  - `tools/thunder/`: scripts for running the notebooks on a rented GPU.
  - Table numbers updated: the new Table 5 (per-utterance intervention) moves corrections by layer to Table 6; the old axis-split table is now in the text of Sec. V-B.
- **v1.2.1**: weeks 1 to 8.

## Citation

Please cite the paper and this archive. Citation metadata for this software archive is in `CITATION.cff`.

## License

Code: MIT (see `LICENSE`). The datasets and checkpoints keep their own licences and are not redistributed here.
