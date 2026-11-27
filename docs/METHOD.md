# Method

RegionDPDL decides two things for every candidate region produced by a frozen
MaskDINO detector: **is it a defect at all** (validity `V`), and **does it belong
to a class seen during training** (unknownness `U`/`B`). The detector is never
fine-tuned by this code; all scoring lives on cached region descriptors.

```
radiograph ──► frozen MaskDINO R50 ──► all 300 queries (class, box, mask)
                                            │
                          mask + ring + box pooling (1024-d)
                                            │
                               mask/ring encoder 768 ──► 128
                                            │
                          stochastic bridge (4 Euler steps)
                                     │                    │
                    8 normal Gaussians        5 × 1 known-class Gaussians
                        A (normality)                B (known-class)
                                            │
                       BBv2 Δ, empirical-CDF calibration ──► B
                                            │
                 validity gate V          bounded residual r  (S = B + 0.10·tanh(h))
                          └───────────────┬───────────────┘
                                          ▼
                    background / known defect / unknown defect
```

![Scoring pipeline](figures/scoring_pipeline.svg)

## 1. Candidate regions

`mask_dpdl/detector.py` runs one image through MaskDINO up to the decoder and
returns **all** `Q = 300` queries *before* top-k filtering, so low-confidence
unknown defects are not discarded by the closed-set detector. For each query it
returns the pixel embeddings `mask_features` (256 channels, stride 4), the
per-query mask logits, the predicted boxes, the class probabilities, the mask
quality (mean positive-mask probability) and a composite confidence
`C = max_class_probability × mask_quality`.

## 2. Region descriptor

`mask_dpdl/region.py:pool_region_features` builds a descriptor from three
spatial supports, all differentiable and at stride-4 resolution:

| support | definition |
| --- | --- |
| mask interior | mask probability `p` weighted mean of the pixel embeddings |
| exterior ring | `max_pool2d(p, k=9) - p`, i.e. the context band around the mask |
| box | the predicted box region (pooling/ablation only) |

The descriptor is the concatenation
`[f_mask, f_ring, f_mask − f_ring, f_box] ∈ R^{4C}` (`C = 256`, so 1024-d).
`RegionEncoder` reads the first three groups (768-d) and maps them to a
128-d embedding `z0`. The ring makes a candidate's appearance relative to its
local neighbourhood instead of the whole image, which matters because weld
defects are low-contrast and share most of their texture with the weld bead.

## 3. Distribution prototypes

`DistributionPrototypes` holds

* `8` Gaussian prototypes for normal / background regions, and
* `1` diagonal Gaussian per known defect class (5 in the paper's setting).

The distance of an embedding `z` to a prototype `(μ, ℓ)` is a diagonal
Mahalanobis term plus its log-determinant,

```
d(z, μ, ℓ) = Σ_j (z_j − μ_j)² exp(−ℓ_j) + Σ_j ℓ_j ,   ℓ clipped to [−6, 6]
```

so a prototype can control its own precision. `A = min_j d(z, normal_j)` and
`B = min_k d(z, known_k)` are the two axes of the decision.

A dispersion regularizer keeps the normal mixture from collapsing
(normalised cosine between normal means, a small variance penalty, and a floor
on the embedding spread).

## 4. Stochastic bridge

`BridgeVelocity` is a time-conditioned vector field `v_θ(x_t, z0, t)`:
`[x_t, z0] → Linear(256)` into three residual blocks with shift/scale/gate time
injection, output 128. Training draws

```
t ~ U(0.02, 0.98),  z* ~ N(μ_y, exp(ℓ_y)),  ε ~ N(0, I),  σ = 0.1
x_t = (1 − t) z0 + t z* + σ √(t(1 − t)) ε
u_t = z* − z0 + σ (1 − 2t) ε / (2 √(t(1 − t)))
```

and regresses `v_θ(x_t, z0, t)` onto `u_t` with SmoothL1. The target `z*` is
sampled from the prototype of the region's **training label**: a normal
prototype for background, the class prototype for a known defect. At inference
the embedding is transported by `K = 4` explicit Euler steps from `t = 0`
(training supervision uses the same field with `K = 2`, sharing weights).

The training objective (`RegionDPDL.loss`) is

```
L = attraction + 0.2 · L_bridge + 0.5 · L_margin(m = 2.0)
  + 0.2 · L_class + 0.05 · L_regularization
```

where `attraction` pulls a region towards its own prototype family, `L_margin`
pushes it away from the closest other family/class, `L_class` is a cross-entropy
over negative class distances for known regions, and the regularizer combines
dispersion with an anti-collapse spread floor.

The two frozen score axes are then normalised with training-set median/IQR and
clipped to `[−12, 12]` (`RobustScoreNormalizer`), giving `a` and `b`.

## 5. BBv2: unknownness from the change across the bridge

The endpoint score alone mixes "far from every known class" with "far from
everything". `mask_dpdl/bridge_v2.py` therefore scores the **change** in
known-class compatibility:

```
endpoint   = min_k d(z1, known_k)
source     = min_k d(z0, known_k)
same       = d(z1, k*) − d(z0, k*),  k* = argmin_k d(z1, known_k)
delta      = endpoint − source
```

Each of the three raw quantities is calibrated to a percentile by an empirical
CDF fitted on **training-cache known regions only** (up to 4,096 per class),
which makes the score comparable across classes and depths. The default
unknownness score is `B = delta`; `joint = 0.5 (endpoint + delta)` is the
pre-declared alternative. Higher `B` means "looks less like a known defect after
transport than before".

## 6. Validity gate V

`mask_dpdl/vccg.py:BridgeValidityHead` is a 2-layer MLP (64 hidden) on

`[a, b_endpoint, b_delta, 1 − class_confidence, mask_quality]`

trained with balanced BCE on "valid defect vs background" candidates across
leave-one-class-out folds. Its threshold `τ_V` is not a trained parameter: it is
the empirical order statistic that retains 95 % of valid candidates in *every*
fold / known / unknown group (`choose_validity_operating_point`). Feature-set
ablations (`full`, `no_class_confidence`, `structure_only`) are serialized in the
checkpoint, so an ablation cannot silently change the input vector.

## 7. Bounded residual r

`ResidualUtilityHead` is an MLP (38 → 64 → 64 → 1) whose last layer is
initialised to zero, so the model starts as the identity. It predicts

```
S = B + λ · tanh(h(z)),   λ = 0.10
```

The 38 inputs are the 8 base signals `(a, b_endpoint, b_delta, 1 − C, mask_quality,
C, mask_area, ring_area)` plus, for each of the two class-distance vectors
(`known_distances`, `same_class_delta`), 15 aggregates of the per-class z-scores
and conformal-style p-values (min, second min, margin, mean, std, max, and
p-value counts).

Because `|r| ≤ 0.10`, pairs whose base scores differ by more than 0.20 keep
their order — the residual refines ranking without destroying the base score.
Training (`mask_dpdl/residual_v2.py`) samples **instances**, not queries: one
representative query per source ground-truth instance (greedy one-to-one winner
preferred), balanced across known classes, pseudo-unknown classes
(leave-one-class-out) and background, with a per-parent-image share cap. The
loss is

```
L = pairwise(known < unknown) + β · pairwise(background < unknown)
  + 0.01 · mean(tanh(h)²),   temperature 0.1
```

Selection uses 5-fold parent CV with internal calibration parents; `λ` and the
epoch count are chosen on fixed-protocol instance metrics, never on the target
unknown classes.

## 8. Three-way decision

`mask_dpdl/utility_gate.py:UtilityGate.decide` (learned utility) or
`mask_dpdl/vccg.py:VCCGate.decide` (conformal variant) turn `V` and `U` into

| condition | decision |
| --- | --- |
| `V < τ_V` | background — candidate dropped |
| `V ≥ τ_V` and `U < τ_U` | known defect — detector class and mask kept |
| `V ≥ τ_V` and `U ≥ τ_U` | unknown defect — mask kept, class marked unknown |

`τ_U` retains 95 % of known candidates, either globally or per predicted class
(`retention_threshold`, `thresholds_by_predicted_class`).

## 9. Evaluation

Two levels are reported separately, because a ranking metric on matched
candidates hides misses:

* **Candidate level** — AUROC, AUPR-Out and FPR95 over all valid candidates,
  with 5,000 paired parent-image bootstrap resamples for confidence intervals
  (`mask_dpdl/metrics.py`, `scripts/analyze_paired_bootstrap.py`). The bootstrap
  draws source radiographs, not candidates, and recomputes every method on the
  same multiplicities, so between-method differences stay paired.
* **Instance level** — predictions and ground truth are matched one-to-one at
  mask IoU ≥ 0.5. Each *unmatched ground-truth instance* receives the worst
  score (1), so missed defects count against the method, and candidate coverage
  is reported next to the ranking metrics (`evaluate_region_gt_instances.py`).

Splits are made over **source radiographs** (parents), never over tiles, so
overlapping tiles of the same radiograph cannot leak across train/validation.
