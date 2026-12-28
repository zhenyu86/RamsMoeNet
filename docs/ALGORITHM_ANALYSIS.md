> Historical research notes. See README.md for the current architecture and commands.

# Algorithm analysis and research plan

This note records why RAMS-Net is built the way it is, and how to turn the implementation into a defensible
paper.  It is an analysis of the local baseline code, not a claim of measured superiority.

## 1. What the five baselines actually optimise

| Baseline | Core mechanism | Strong point | Cost / failure mode on IRDST-H + IRSTD-UAV |
|---|---|---|---|
| SSTNet (TGRS 2024) | Cross-slice ConvLSTM and a motion-coupling neck | Models past/future slices explicitly | Hidden states accumulate drift over long sequences; recurrent cost is high |
| TDCNet (AAAI 2026) | TDC re-parameterisation plus a parallel 3D backbone and cross-attention | Strong joint spatio-temporal representation | Heavy 3D/attention path; sensitive to registration and background motion |
| CHAL (CVPR 2026) | Background neural field, anomaly decomposition, causal guidance | Recasts target detection as background anomaly | A generative background branch is expensive to train and tune |
| Loddis (AAAI 2026) | Domain-auxiliary learning, background swapping, HSIC/contrastive terms | Cross-domain robustness | Domain machinery does not directly solve single-domain box regression |
| MPR-Net (TGRS 2026) | Motion prior, CLIP target prototypes, Top-K candidate graph, one stride-8 head | Strong motion reasoning and candidate sparsity | A stride-8 map loses subpixel localisation; a global graph is expensive and can be ill-conditioned |

## 2. Failure evidence from the local reproduction

The local MPR-Net comparison is the only quantitative evidence available before RAMS-Net training:

| Dataset | Paper | Official checkpoint, local eval | Local self-trained | Main diagnosis |
|---|---:|---:|---:|---|
| IRDST-H | 63.50 | 62.48 | 38.28-38.58 | AP50 can be high while AP75 collapses; box regression is the bottleneck |
| IRSTD-UAV | 95.20 | 95.14 | 93.05-93.23 | Close to the paper; suitable as a second benchmark |

The IRDST-H diagnostic (300 training images) showed official AP50/AP75 of `99.01 / 55.98`, versus
`86.12 / 0.52` for the self-trained model.  The median centre shift was about `(-0.75, -1.40)` pixels on a
median `7x7` target.  That is enough to destroy AP75.  Therefore the first design requirement is not "more
temporal context", but "preserve spatial precision while using temporal evidence".

## 3. RAMS-Net design logic

**Principle 1: temporal evidence is conditional, not additive.**
SSTNet and TDCNet fuse motion through recurrent or 3D representations.  RAMS-Net instead predicts a per-pixel
reliability map from appearance-motion agreement and gates the motion residual.  This follows robust
model-selection logic: a motion cue is admitted only where it agrees with the visual evidence.  It directly
targets parallax, registration error and background texture, which otherwise create false positives.

**Principle 2: explicit and learned motion cues are complementary.**
The supplied difference map is stable but dataset-specific; the frame residual adapts to the sequence but is
noisy.  `TemporalResidualFusion` combines them with a bounded correction, so the network cannot discard the
prior at the beginning of training.  This avoids the early-training instability of a free fusion branch.

**Principle 3: localisation precision must be architectural, not only a loss term.**
Resizing a stride-8 feature map cannot recover a 5-9 pixel target's centre.  RAMS-Net builds a real stride-4
feature from `dark2` with a lateral connection and adds a stride-4 head.  The stride-8 head retains context.
NWD stabilises tiny-box regression; CIoU corrects centre and aspect ratio for larger boxes.

**Principle 4: relation modelling should be sparse and local.**
MPR-Net's global graph is expensive and, under extreme sparsity, can have few valid edges.  RAMS-Net selects
Top-K candidate locations and gathers a dense local neighbourhood for each.  Every selected node receives
context, and cost remains `O(K r^2)` rather than `O(N^2)`.  This is a graph prior suited to moving targets:
motion evidence co-occurs with a target in a local spatio-temporal neighbourhood.

**Principle 5: avoid unnecessary foundation-model dependencies.**
CLIP prototypes tie the detector to text semantics and an extra frozen tower.  A single-class infrared target
has no useful open-vocabulary distinction here.  A lightweight learnable targetness prior is sufficient and
removes an external dependency and a failure point.

## 4. What is genuinely novel versus inherited

Inherited and acknowledged: YOLOX CSPDarknet, dynamic assignment, PAFPN topology, NWD and CIoU.  The new
components are the reliability-gated dual-source motion fusion, the real stride-4/stride-8 dual-scale design,
and local candidate graph attention.  A paper should present these as an integrated detector for subpixel
moving targets, not claim that every building block is new.

## 5. Experiment plan for a strong submission

1. **Fix the baseline first.**  Reproduce MPR-Net at `62.48 / 95.14` with the official checkpoint under the
   stated protocol.  Do not report a 38 mAP IRDST-H run as a baseline.
2. **Train RAMS-Net with full epochs.**  Use `300` epochs as the default; a `30-50` epoch run is only a
   convergence check.  Save best weights by validation mAP, not only validation loss.
3. **Run the controlled ablation** in README section 8.  The decisive comparison is A4 vs A1 on AP75, not only
   mAP50.  Report all metrics on both datasets.
4. **Report cost honestly.**  Include params, FLOPs, FPS, GPU type and batch size.  Measured RAMS-Net cost is
   `7.375M` params, `36.94 GFLOPs` at `512x512`, and `46.17 GFLOPs` at `512x640`.
5. **Analyse failures.**  Show AP50 versus AP75, centre-error distributions and false positives under
   background motion.  This is more convincing than a single aggregate mAP.
6. **Do not tune on test.**  Select hyperparameters and checkpoints on validation; evaluate test once per
   final variant.  Keep the synthetic/real split and sequence boundaries fixed.

## 6. Realistic risk assessment

IRSTD-UAV is already near saturation (`~95` mAP50), so a large gain there is unlikely; the credible claim is
equal or slightly better accuracy with lower cost and better AP75.  IRDST-H is the discriminating benchmark:
a gain of several mAP50 points together with a clear AP75 improvement would be meaningful.  If RAMS-Net only
matches MPR-Net on mAP50 but improves AP75 and cost, that is still a defensible paper, provided the ablation
isolates the cause.
