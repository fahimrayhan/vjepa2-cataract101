# V-JEPA 2 vs. DINOv3 for Surgical Phase Recognition (Cataract-101)

> 📌 **Personal copy** of our Group G course project for *1MD049 Contemporary Methods* (Uppsala University, HT26).
> Original repository: [1MD049-Contemporary-Methods-Course/HT26_Group_G_VJEPA2_Cataract101](https://github.com/1MD049-Contemporary-Methods-Course/HT26_Group_G_VJEPA2_Cataract101)

Can a frozen **video world model** (V-JEPA 2) recognise what is happening in a cataract surgery better than a frozen **image model** (DINOv3) when only a small head is trained on top? And does it still win when the image model gets the **same 8 frames**?

This repository holds one self-contained notebook that answers that question on the [Cataract-101](https://doi.org/10.1145/3204949.3208137) dataset. It also covers label efficiency, generalisation to an unseen surgeon, online (causal) recognition, phase anticipation, latent-forecast "surprise", and an exploratory look at surgeon experience.

<p align="center">
  <img src="figures/timelines.png" width="900" alt="Predicted vs. ground-truth phase timelines for five test surgeries">
</p>

---

## TL;DR

| Frozen features | Linear probe acc. | TCN acc. | TCN + HMM acc. | TCN + HMM Edit | Online (causal) acc. | Unseen-surgeon acc. | Acc. with 3 labelled videos |
|---|---|---|---|---|---|---|---|
| **V-JEPA 2** (video, last layer) | **63.5** | **85.5** | **87.6** | **91.9** | **79.9** | 78.9 | **68.3** |
| DINOv3 (1 frame) | 55.2 | 82.0 | 83.5 | 90.7 | 77.1 | 79.4 | 65.6 |
| DINOv3 (8-frame mean) | 58.7 | 84.5 | 85.9 | 90.2 | 78.6 | **79.5** | 66.5 |
| Hand-crafted colour + motion | 27.3 | 61.0 | – | – | – | – | – |

*All values are % accuracy (mean over 8 test videos) unless marked Edit. Unseen-surgeon = mean over leave-one-surgeon-out folds.*

**Main findings**

1. **Per clip, video beats image.** With a linear probe, V-JEPA 2 beats single-frame DINOv3 by **+8.3 pp** (95 % CI [+3.3, +13.3]). Against the fair 8-frame DINOv3 baseline the gap is smaller (+4.8 pp) and its CI includes zero.
2. **With a temporal model the gap mostly closes.** Once a TCN sees the whole surgery, all three frozen encoders land at 82–86 % and the differences are within the confidence intervals. V-JEPA 2 still gives clearly **less flickering** than single-frame DINOv3 (Edit +7.9).
3. **Phase order matters a lot.** An HMM/Viterbi decoder whose transition matrix is learned from the training videos raises the Edit score by +30 points for every encoder, and accuracy by 1.4–2.1 pp.
4. **Away from phase boundaries V-JEPA 2 is far more reliable.** More than 30 s from a boundary its error rate is **1.7 %**, against 11–12 % for DINOv3. Most of its remaining errors sit right at the transitions.
5. **No advantage on an unseen surgeon.** In leave-one-surgeon-out testing all encoders reach about 79 %. Surgeon 1 is hard for every model (about 65 %).
6. **Anticipation beats the no-image baselines.** At 30 s and 60 s ahead, the causal models beat a Markov chain over phases. In the windows where the phase actually changes, V-JEPA 2 scores 57 % against 31 % for the Markov chain at 30 s.
7. **"Surprise" is a weak boundary detector.** Latent-forecast error is only slightly better than chance (AUROC 0.56 for V-JEPA 2, 0.70 for DINOv3) and does not beat plain feature change.
8. **Skill cannot be separated from surgeon identity.** In this subset each surgeon has exactly one experience level, so the effective sample size is 4. Surgery duration alone separates the groups perfectly. Treat the embedding results as confounded.

> ⚠️ **Scale:** this is a **20-video subset** of Cataract-101 (10 train / 2 val / 8 test, split by video) run on a single T4 GPU. The confidence intervals are wide. A fully supervised end-to-end MS-TCN++ reports about 90 % on a different, full split, which is the reference upper bound (dotted line in the accuracy plot).

---

## My contributions

- Designed the experiment: video model (V-JEPA 2) vs. a fair 8-frame image baseline (DINOv3), split by video
- Built the feature-extraction pipeline (parallel video decoding, cached embeddings) and ran it on UPPMAX
- Implemented the TCN heads, HMM-Viterbi decoding and the statistics (bootstrap CIs, paired Wilcoxon tests with Holm correction)
- Ran the label-efficiency, leave-one-surgeon-out, online/anticipation and latent-surprise analyses

---

## Research questions

1. **Phase recognition:** which of the 10 surgical phases is happening? Does a frozen video model beat a frozen image model, including when the image model gets the same 8 frames?
2. **Label efficiency:** how good is it with only 3, 5 or 10 labelled surgeries?
3. **Generalisation:** how well does it recognise phases for a surgeon it has never seen (leave-one-surgeon-out)?
4. **World-model view:** can latent forecasting ("surprise") find phase boundaries? Can the upcoming phase be anticipated from the past only?
5. **Skill (exploratory):** can moderate and highly experienced surgeons be told apart?

## Method

```
video ──► 8-frame clip every 2 s (256×256, centre crop)
             │
             ├─► V-JEPA 2 ViT-L (frozen) ──► mean-pooled tokens (1024-d)   [+ layers 8/12/16/20, 2×2 grid]
             ├─► DINOv3 ViT-B/16 (frozen) ──► middle frame  |  mean of 8 frames  |  mean + Δ
             └─► hand-crafted colour/motion on a 4×4 grid (64-d, non-learned floor)
                             │
                             ▼
       small trainable head:  linear probe  |  dilated TCN (offline or causal)
                             │
                             ▼
                 optional HMM-Viterbi decoding (transitions from training videos only)
```

| Component | Setting |
|---|---|
| Video encoder | `facebook/vjepa2-vitl-fpc64-256` (frozen, predictor skipped) |
| Image encoder | `facebook/dinov3-vitb16-pretrain-lvd1689m` (frozen; DINOv2-base fallback if no HF token) |
| Clips | 8 frames, every 4th frame, one clip per 2 s, 256 × 256 |
| Heads | Logistic/linear probe (per clip) · dilated TCN (7 layers, 64 channels, offline or causal) |
| Decoding | Raw argmax · 5-clip majority filter · hybrid HMM + Viterbi |
| Split | 10 / 2 / 8 videos, **by video**, fixed seed; normalisation fitted on training videos only |
| Metrics | Accuracy (per-video mean, 95 % bootstrap CI over videos), macro-F1, **Edit score**, **F1@{10, 25, 50}** |
| Statistics | Paired bootstrap CIs and Wilcoxon tests (Holm-corrected) against V-JEPA 2 |

## Results gallery

| | |
|---|---|
| **Accuracy with 95 % CI** (linear vs. TCN) <br> ![](figures/accuracy_ci.png) | **Per-phase F1 and confusion matrices** <br> ![](figures/per_phase_f1_confusion.png) |
| **Effect of HMM decoding on the timelines** <br> ![](figures/timelines_hmm.png) | **Label efficiency** (3 / 5 / 10 surgeries) <br> ![](figures/label_efficiency.png) |
| **Layer-wise probing of V-JEPA 2** <br> ![](figures/layerwise.png) | **Leave-one-surgeon-out** <br> ![](figures/loso_phase.png) |
| **Anticipation 10 / 30 / 60 s ahead** <br> ![](figures/anticipation.png) | **Latent-forecast surprise vs. phase starts** <br> ![](figures/surprise_trace.png) |
| **t-SNE of test clips** <br> ![](figures/tsne.png) | **Phase durations by experience** <br> ![](figures/phase_durations.png) |
| **Experience classification (LOSO)** <br> ![](figures/skill.png) | |

## Repository structure

```
vjepa2-cataract101/
├── vjepa2_cataract101_v5_final.ipynb   # the full pipeline: data → features → experiments → figures
├── figures/                            # every figure produced by the notebook
│   ├── accuracy_ci.png
│   ├── anticipation.png
│   ├── label_efficiency.png
│   ├── layerwise.png
│   ├── loso_phase.png
│   ├── per_phase_f1_confusion.png
│   ├── phase_durations.png
│   ├── skill.png
│   ├── surprise_trace.png
│   ├── timelines.png
│   ├── timelines_hmm.png
│   └── tsne.png
├── requirements.txt
└── .gitignore
```

When it runs, the notebook writes its working files to `PROJECT_DIR` (default `./surgery_jepa/`, which is git-ignored):

```
surgery_jepa/
├── archive/  meta/  data/     # Cataract-101 zip, CSV annotations, videos
├── features/<video>.npz       # cached embeddings, labels and thumbnails per video
├── figures/
└── *.csv                      # phase_results, paired_tests, decoding_results, label_efficiency,
                               # ablation_results, loso_phase_results, online_vs_offline, headline_results
```

## How to run

**1. Environment**

```bash
pip install -r requirements.txt
```

The notebook was run on **UPPMAX** (Tesla T4). It also detects **Google Colab** and mounts Drive automatically.

**2. Hugging Face access**

DINOv3 weights are gated. Accept the licence on the model page, then:

```bash
export HF_TOKEN=hf_xxx          # or: huggingface-cli login
```

Without a token the notebook falls back to DINOv2-base (`ALLOW_DINOV2_FALLBACK = True`).

**3. Data**

Nothing needs to be downloaded by hand. The notebook fetches `cataract-101.zip` (from the ITEC/AAU server, or Zenodo as a mirror) **only if** the features for the selected videos are not already cached. Once `features/*.npz` exist, the raw videos are no longer needed.

**4. Run all cells**

Key settings sit at the top of the notebook:

| Variable | Default | Meaning |
|---|---|---|
| `N_VIDEOS` | `20` | number of Cataract-101 videos (set to `None` for all 101) |
| `CLIP_EVERY_S` | `2` | seconds between clips |
| `WIN, STEP` | `8, 4` | frames per clip, frame stride |
| `VJEPA_LAYERS` | `(8, 12, 16, 20)` | intermediate layers saved for probing |
| `PROJECT_DIR` | `./surgery_jepa` | output and cache directory (env var) |

Changing an extraction setting changes the feature `SIGNATURE`, so affected videos are re-extracted automatically.

## Dataset

**Cataract-101**: 101 cataract surgeries recorded through the operating microscope, annotated with 10 phases and with the surgeon's ID and experience level (moderate or high), from 4 surgeons.

> K. Schoeffmann, M. Taschwer, S. Sarny, B. Münzer, M. J. Primus, D. Putzgruber. *Cataract-101: Video Dataset of 101 Cataract Surgeries.* ACM Multimedia Systems Conference (MMSys), 2018. https://doi.org/10.1145/3204949.3208137

The videos and annotations are **not** redistributed in this repository. Please obtain them from the original source and follow its terms of use.

## Limitations

- **Small sample.** 20 of 101 videos with 8 test videos, so most between-encoder differences for the TCN are not statistically significant.
- **Frozen encoders only.** No fine-tuning; the original V-JEPA 2 predictor is not used. "Surprise" comes from a small causal forecaster trained in V-JEPA's latent space.
- **Short context per clip.** One 8-frame clip covers about 1.3 s; longer-range temporal information comes only from the TCN and HMM.
- **Skill analysis is confounded.** Experience is a pure function of surgeon ID in this subset (4 surgeons). The results there are a sanity check, not evidence about skill.

## References

- Assran et al., *V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning*, 2025.
- Siméoni et al., *DINOv3*, Meta AI, 2025.
- Li, Farha et al., *MS-TCN++: Multi-Stage Temporal Convolutional Network for Action Segmentation*, TPAMI 2020.
- Schoeffmann et al., *Cataract-101*, MMSys 2018.

## Authors

Group G, 1MD049 Contemporary Methods, Uppsala University (HT26):
- Fahim Rayhan ([@fahimrayhan](https://github.com/fahimrayhan))
- Jianwei Yang (Alaric) 
- Nusrat Khan
