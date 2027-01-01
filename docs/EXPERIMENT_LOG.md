# Experiment log

Every run that counts as evidence. Accuracy is pooled over all clients' test images, as in the authors' code (D6). "±" is the standard deviation over seeds; "SE" is the standard error of the difference between two 3-seed means.

Charts live in `docs/figures/` and are redrawn from the runs with `python scripts/plot_results.py outputs`. Error bars are ± one standard deviation over seeds.

## At a glance
**Reproduction (Phase 1) is done.** RFL Lab matches the authors' code wherever both were run, and the paper wherever the authors' code matches it. FedAvg is the one place the paper is higher than both implementations.

![Phase 1 parity](figures/phase1_parity.png)

**First new results (Phase 2, 2026-11-07):** a controlled benchmark of four methods under five attacks, including a backdoor the paper doesn't test, with detection scored every round. Headline: Defended FedHEP is the most accurate under every attack, but it never actually removes attackers and does nothing against backdoors; Multi-Krum blocks every attack but at half the accuracy. Details in the Phase 2 entry at the end.

**First confirmed improvement (Phase 3b, 2026-11-08):** FedHEP+ with screening (median reference + regrouping) beats Defended FedHEP on all three seeds under sign flipping (+8.3 points), label flipping (+3.1) and backdoors (success 79% → 21%), at a small cost with no attack (−0.5). Details in the Phase 3b entry.

**Drill-down defense (Phase 4, 2026-11-09): not an improvement.** The parent check finds the parent holding coordinated backdoor attackers (precision 0.85), but the stricter member cut can't tell them from their honest neighbours, and leaving them out for single rounds delayed their isolation (backdoor success 21.5% → 39.7%). A second design (Phase 4b) that turns the parent flag into evidence against members sharing the parent's direction cut backdoor success to 1.9%, but it also isolated honest groups: members of a FedHEP parent are genuinely alike (−1.1 to −1.7 accuracy). Phase 4 is closed; FedHEP+ stays the best method. Details in the Phase 4 and 4b entries.

**Phase 5 (2026-11-12): established rules inside FedHEP, three seeds.** No rule beats FedHEP+ overall. Bulyan and FLAME stop backdoors completely (0.5%, even with 5 attackers or a 3× boost) but leave out 3–6 honest clients per round (−3.9 to −5.6 with no attack); FedHEP+'s gain grows with 5 sign flippers (+12.6) but disappears at α = 0.05. Answers to the professor's questions and the pending runs are in the last two entries.

**Follow-up (2026-11-14): the improvement does not generalize yet.** At α = 0.5 with 15 clients, the measured MAD does not shrink (it grows sixfold after round 14), patience 3 cuts false isolations by 42%, and no defense isolates ALIE or Min-Max attackers because their z is far *above* the others (two-sided screening now implemented and queued). In the held-out setting (α = 0.2, 20 clients) FedHEP+ isolated 10 of 20 honest clients with no attack and lost to Defended FedHEP in four of five settings; three development seeds confirm it (−2.0 with no attack on every seed, about 9 of 20 honest clients isolated per run), while with 5–6 of 15 sign flippers it is 9–15 points ahead. Telling honest-but-different clients from attackers is the problem the next method must solve.

## How the methods work (reference for every entry below)
A visual version of this section (all diagrams, rendered formulas and key charts in one page) is `docs/methods_page/rfl_lab_methods.html`; open it in a browser. Rebuild it with `python docs/methods_page/build.py . docs/methods_page/rfl_lab_methods.html`. Diagram sources: `docs/diagrams/*.mmd`.

Diagrams are Mermaid and formulas are LaTeX; both render on GitHub. Values are the ones used in every run unless an entry says otherwise.

### Setting
15 clients, CIFAR-100 (10,000 training / 3,000 test images split across clients by a Dirichlet(α) label partition; α = 0.5 is moderately non-IID, α = 0.05 very non-IID), ResNet-9 with **three classifier heads** on one shared trunk: **root** (shared by everyone through Global), **parent** (shared within a group) and **local** (private to the client). 3 groups ("parents"), 30 rounds, 5 local epochs. Attackers: exactly 3 of 15 (D15) unless stated; the authors' rule instead makes each client an attacker with probability q.

![Multi-head ResNet-9](figures/diagrams/1_model.png)

### 1 · FedHEP: one round
![FedHEP: one round](figures/diagrams/2_fedhep_round.png)

<details><summary>Diagram source (Mermaid)</summary>

```mermaid
flowchart LR
  G["Global model<br/>(trunk + all heads)"] -->|"copy"| C1["client i: trunk + root head<br/>+ its parent's head + own local head"]
  C1 -->|"5 local epochs<br/>loss = λr·L_root + λp·L_parent + λl·L_local"| U["trained model w_i"]
  U -->|"all clients"| AG["Global = start + FedAvg(w_i − start)"]
  U -->|"members of group g"| AP["Parent g: copy Global if members agree<br/>(mean cosine > 0.5), else average members;<br/>adaptive momentum"]
  U -->|"kept on the client"| L["local head"]
  AG --> G
  AP --> PH["parent head for next round"]
  U --> GR["grouping: k-means on random projections<br/>of the updates (regroups when groups drift)"]
```
</details>
- **Label skew** of client i: $r_i = \dfrac{e^{H(y_i)} - 1}{C - 1}$ ($H$ = label entropy, $C$ = 100): 1 for uniform labels, 0 for a single class.
- **Head loss weights** (binomial): $\lambda_l = (1-r)^2$, $\lambda_p = 2r(1-r)$, $\lambda_r = a + (1-a)r^2$ with $a = \max(\tfrac{1}{2K}, |Y_i|/C)$. Skewed clients lean on their local head, balanced ones on the root head.
- **Prediction**: each client mixes its three heads' logits with weights $\mathrm{softmax}\big((-H_h - \beta\,\ell_h + \log\alpha_h)/T\big)$ (confidence, recent loss, learned prior $\alpha$); near-uniform clients use the root head only; classes the client never saw are masked out.
- **Accuracy reported** = pooled over all honest clients' own test images, each predicted by its own personalised ensemble (attackers are not scored; honest clients that a defense wrongly isolates **are** scored).
- Finding (Phase 1b): the grouping cosine runs on the full state, where BatchNorm's batch counters dominate, so in practice parents always copy Global.

### 2 · Defended FedHEP (the authors' defense): what changes
Every aggregation (parents and Global) is replaced by **SCCF**, soft-cosine consensus filtering, plus a trust ledger. Groups are random and fixed.
![Defended FedHEP: aggregation](figures/diagrams/3_defended_round.png)

<details><summary>Diagram source (Mermaid)</summary>

```mermaid
flowchart LR
  U["updates Δ_i of the senders"] --> NB["norm bound: scale each Δ_i to ≤ k × lower-quartile norm<br/>(k = 2 parents, 3 Global)"]
  NB --> RH["signal = root-head rows of the classes i holds"]
  RH --> REF["reference = mean of unit vectors"]
  REF --> W["trust w_i = softmax(cos(Δ_i, ref) / T)<br/>T = 0.5 (×0.9 if cosines vary, ×1.05 otherwise)"]
  W --> HR["Global only: w_i = 0 if cos < −0.1"]
  HR --> AGG["step = Σ w_i Δ_i ; BatchNorm buffers: coordinate median"]
  W --> TL["trust ledger: score_i ← 0.85·score_i + 0.15·min(1, N·w_i)<br/>isolate for good if score_i < 0.25"]
```
</details>
If the mean unit vector is short (norm < 0.2: no consensus), everyone gets $w_i = 1/N$. Phase 2 found the ledger **never isolates anyone**: attackers keep 0.5–0.8 of an equal share, so their score never falls below 0.25.

### 3 · FedHEP+ (Phase 3): what changes from Defended FedHEP
SCCF aggregation is kept; the trust ledger is replaced by **screening**, which decides who enters both tiers; groups are re-formed by weight-only similarity (BatchNorm buffers left out).
![FedHEP+: one round](figures/diagrams/4_fedhep_plus_round.png)

<details><summary>Diagram source (Mermaid)</summary>

```mermaid
flowchart TD
  T["all clients train (as FedHEP)"] --> S["score s_i = cos(Δ_i, median update) on root-head rows<br/>(non-isolated clients only)"]
  S --> Z["robust z_i (formula below)"]
  Z --> LO{"z_i < −2.5 ?"}
  LO -->|yes| OUT["left out this round"]
  Z --> EV["evidence E_i ← 0.7·E_i + 0.3·z_i"]
  EV --> ISO{"E_i < −1.5 ?"}
  ISO -->|yes| PERM["isolated for good"]
  LO -->|no| KEEP["kept"]
  KEEP --> RG["regroup kept clients by weight similarity"]
  RG --> SC["parents and Global: SCCF over kept clients"]
```
</details>
**Robust z.** With $s_i$ the cosine of client i's (norm-bounded) update to the coordinate-wise median update,
$$z_i = \frac{s_i - \operatorname{med}(s)}{\max\big(1.4826\cdot\mathrm{MAD}(s),\ 0.1\,|\operatorname{med}(s)|\big)}, \qquad \mathrm{MAD}(s) = \operatorname{med}_j\,|s_j - \operatorname{med}(s)|.$$
- $1.4826\cdot\mathrm{MAD}$ estimates the standard deviation from the middle of the data, so a few attackers cannot inflate it (a plain standard deviation would grow with them and hide them).
- **Why a z-score:** it is unchanged when every cosine shrinks together late in training (property-tested), which is exactly what made Defended FedHEP's fixed temperature and fixed 0.25 cut fade.
- **Floor** $0.1\,|\operatorname{med}(s)|$: stops a very tight consensus (tiny MAD) from turning small differences into huge z. Fewer than 5 senders are not screened.
- **Evidence** $E_i$ is an exponential moving average, so one bad round is not enough: two rounds at $z = -3$ give $E = -1.53$.

**Population variants tested (Phase 3b/3c):**
- *kept* (used): median and MAD over the clients not isolated. Removing a client shrinks this population, which can shrink the MAD.
- *full population*: median, MAD and reference over every client not banned, isolated ones included, so the yardstick never shrinks: $z_i = (s_i - \operatorname{med}_{\mathcal{A}} s) / \max(1.4826\,\mathrm{MAD}_{\mathcal{A}}(s),\ 0.1|\operatorname{med}_{\mathcal{A}} s|)$ with $\mathcal{A}$ = all non-banned clients. Did not reduce false isolations and let the last backdoor attacker stay in.
- *readmission* (isolated clients come back once $E_i > -0.75$) and a *cap* (at most a third left out per round): both worse (attackers came back late in training).

![Screening with the follow-up options](figures/diagrams/5_followup_screening.png)

**Follow-up options (2026-11-12, defaults off):** absolute floor `plus.mad_floor` (scale $\ge$ floor), and *patience*: isolate only after $z < -1.5$ in this many consecutive rounds *and* $E_i < -1.5$.

### 4 · Drill-down (Phase 4/4b, off by default): extra steps after screening
![Drill-down](figures/diagrams/6_drill_down.png)

<details><summary>Diagram source (Mermaid)</summary>

```mermaid
flowchart TD
  P["each parent g with ≥ 3 eligible members"] --> GZ["parent score = cos(mean of members' updates, reference)"]
  GZ --> NULL["compare with 64 random groups of the same size<br/>→ parent z (permutation test)"]
  NULL --> F{"parent z < −2 ?"}
  F -->|"v1"| V1["members face a stricter cut this round (z < −1)"]
  F -->|"v2"| V2["member check: residual r_i = signal − reference;<br/>a_i = cos(r_i, mean of the other members' residuals)<br/>vs clients outside the parent → alignment z"]
  V2 --> E2["evidence uses min(z_i, −alignment z_i)"]
```
</details>
Neither version was adopted (D26, D28): honest members of a FedHEP parent are genuinely alike, so the member check also blames honest groups.

### 5 · Established rules in FedHEP's Global step (Phase 5)
![Phase 5 rules](figures/diagrams/8_phase5_rules.png)

Same FedHEP, Global replaced by one rule on weight updates (parents: SCCF over the clients the rule accepts): **median** and **trimmed mean** (drop 3 per side) [Yin et al. 2018]; **Bulyan** (f = 3: pick 9 by repeated Krum, then average the 3 values nearest the median per coordinate) [El Mhamdi et al. 2018]; **FLAME** (HDBSCAN on cosine distances keeps the majority cluster, clip to the median norm, add noise 0.001·S) [Nguyen et al. 2022]; **FLTrust** (trust = ReLU(cos(update, server update on 100 clean images)), rescale to the server norm) [Cao et al. 2021]. Design choices in D29.

### Attacks (what an attacker uploads)
With $w$ the round-start Global model and $\hat w_i$ the attacker's honestly trained model, $\Delta_i = \hat w_i - w$:
- **Sign flip:** upload $w - 1.5\,\Delta_i$. **Gradient ascent:** $w - 5\,\Delta_i$. **Random noise:** $w + \mathcal{N}(0, 2^2)$ per weight.
- **Label flip:** train on label $C - 1 - y$ instead of $y$, upload the result.
- **Backdoor (BadNets):** stamp a 3×3 white patch in the corner of 50% of its images and relabel them as class 0; optionally scale the update (×3 = "boosted").
- **ALIE** (Baruch et al. 2019): all attackers upload $w + \mu - z\,\sigma$, with $\mu, \sigma$ the per-weight mean and standard deviation of the attackers' own honest updates and $z = \Phi^{-1}\big((n - s)/n\big)$, $s = \lfloor n/2 + 1\rfloor - m$ ($z = 0.43$ for $n = 15$, $m = 3$): small enough to sit inside the honest spread.
- **Min-Max** (Shejwalkar & Houmansadr 2021): upload $w + \mu - \gamma\,\sigma$ (statistics of the honest updates) with the largest $\gamma$ such that $\max_j \|\Delta_{mal} - \Delta_j\| \le \max_{j,k} \|\Delta_j - \Delta_k\|$: as far as possible while never looking further from anyone than two honest clients do from each other.

### Comparison methods
- **No defense:** FedAvg (one ResNet-9, weighted average of all uploads) and undefended FedHEP (above).
- **Multi-Krum** (Blanchard et al. 2017, authors' setting): score each update by the summed squared distance to its $n - f - 2$ nearest others, average the $m = 3$ best.
- **Phase 5 rules** inside FedHEP (section 5).

### Detection metrics
Per round, flagged set $F$ (left out or isolated), attackers $A$, honest clients $H$: precision $= |F\cap A|/|F|$, recall $= |F\cap A|/|A|$, **false-isolation rate** $= |F\cap H|/|H|$; parent level the same with "malicious parent" = attacker majority. AUROC from each method's trust scores.

## 2026-11-06 · Phase 1a · FedAvg on CIFAR-100 (your Mac, MPS)
Setup: `configs/cifar100_fedavg.yaml`, 15 clients, 10,000 training / 3,000 test images, 25 rounds, 3 local epochs, seeds 42, 123, 7. About 4.5 min per run.

| Regime | RFL Lab per seed (42, 123, 7) | RFL Lab | Authors' code on your Mac | Difference | Paper |
|---|---|---|---|---|---|
| IID | 40.47, 38.17, 38.47 | **39.04 ± 1.25** | 38.04 ± 0.94 | +1.00 (1.1 SE) | 41.46 ± 0.36 |
| α = 0.05 | 28.83, 30.97, 28.53 | **29.44 ± 1.33** | 29.07 ± 2.05 | +0.37 (0.3 SE) | 36.29 |

Bottom-10% (IID): 33.75 vs the authors' 33.25.

**Verdict: pass.** Both regimes are within 2 SE of the authors' code. Neither implementation reaches the paper's FedAvg numbers; that gap is between the authors' released code and their paper (their archived "1st run" settings aren't in the archive), not a flaw in this code.

## 2026-11-06 · Phase 1b · FedHEP port: parity tests (cloud workspace, CPU)
100 tests in `tests/test_parity_fedhep.py` call the authors' functions directly:
- identical: multi-head model structure and initial weights, label skew r_skew, class mask and counts, head loss weights, random initial groups, k-means groups (low, medium and high noise), parent momentum (all three clip regimes);
- one full local round (5 epochs, all heads, ensemble-weight updates) from the same weights and seed ends at the same weights (to 1e-5), same ensemble weights and same last losses;
- the test-time ensemble gives the same per-client accuracy and the same test loss, for a skewed client (blended heads) and a near-uniform one (root head only).

Planted one-line deviations (prior mix, gradient anchor, class weights, IID threshold, temperature clamps, loss weight in head scoring, momentum clips, k-means cut to 1 or 2 iterations) each break at least one test. Cutting k-means to 3 iterations is not caught: on 15 points it has converged by then.

## 2026-11-06 · Finding · BatchNorm batch counters dominate FedHEP's grouping signal
The authors group clients, and decide whether parents average or copy the global model, by cosine similarity of the **full** flattened update. That vector includes BatchNorm's batch counter, which grows by the number of local steps (5 epochs × ⌈n/32⌉ ≈ 105 per layer for a CIFAR-100 client), identically signed for every client.

Measured on three synthetic clients with disjoint classes (one local round, `scripts/diag_update_norms.py`):

| Part of the update | Norm |
|---|---|
| weights | 5.2 – 6.3 |
| BatchNorm running statistics | 24 – 25 |
| batch counters | 99 – 113 |

| Cosine between clients computed on | values |
|---|---|
| full vector (authors) | 0.984, 0.985, 0.984 |
| without counters | 0.73, 0.68, 0.72 |
| weights only | 0.05, 0.05, 0.17 |

Checked on CIFAR-100 with the per-round `diagnostics` in `metrics.json` (Phase 1b runs below, all 3 seeds):
1. **Confirmed.** The first similarity grouping happens at round 2 in every seed.
2. **Confirmed.** Member agreement is 0.995–0.999 in every round of every seed, so parents copy the round-start global model in all 25 rounds and never average their members. The parent head is a momentum-smoothed copy of the global one. No later regrouping ever happens.
3. **Not supported.** I expected groups to follow dataset size (number of local steps); they don't (seed 42: one group spans 60 to 190 steps). Groups are lopsided, though: each seed has a one-client group and an 11- or 7-client group.

![BatchNorm counters dominate](figures/batchnorm_counter_dominance.png)

![Parent agreement per round](figures/fedhep_parent_agreement.png)

So FedHEP's middle tier, as run in the authors' code, contributes no group-specific information. It is kept unchanged in the faithful port (Phase 1). It is the first candidate fix for Phase 3: group on weights only.

## 2026-11-06 · Phase 1b · FedHEP on CIFAR-100, α = 0.05 (your Mac, MPS)
Setup: `configs/cifar100_fedhep.yaml`, 15 clients, 25 rounds, 5 local epochs, 3 groups, seeds 42, 123, 7. 12–13.5 min per run.

| Metric | RFL Lab per seed (42, 123, 7) | RFL Lab | Authors' code on your Mac | Difference | Paper |
|---|---|---|---|---|---|
| Accuracy | 65.87, 64.60, 66.07 | **65.51 ± 0.80** | 65.68 ± 0.57 | −0.17 (0.3 SE) | 65.49 ± 0.61 |
| Bottom-10% | 48.28, 48.66, 51.76 | **49.57 ± 1.91** | 50.23 ± 1.50 | −0.66 (0.5 SE) | 53.92 ± 0.63 |

**Verdict: pass.** Both metrics within 2 SE of the authors' code. Accuracy also matches the paper; bottom-10% is below the paper in both implementations.

## 2026-11-06 · Phase 1c · Defended FedHEP port: parity tests (cloud workspace, CPU)
149 tests in `tests/test_parity_defense.py` call the authors' functions directly:
- identical attacker choice (4 seeds × 4 rates) and identical uploads for all four attacks (same noise draw for random noise);
- a label-flipping attacker's full local round ends at the same weights and losses as their `_update_hep`;
- SCCF aggregation identical to their `DeltaSpaceRobustAggregator` with each tier's settings (parent: k = 2, no hard rejection; Global: k = 3, reject cosine < -0.1), with and without class masks, for honest groups, sign-flipped attackers, an inflated update and no consensus, for 1, 4 and 7 senders;
- trust weights identical over 80 random sender mixes that cross the no-consensus cut, the temperature switch and the hard-rejection threshold from both sides.

Planted deviations (quartile anchor, both temperature factors, variance switch, consensus cut, hard threshold, even-count median, class masking, sign-flip factor) each break at least one test. Not caught: a 1% change in the attacker-probability comparison.

### What the authors' Defended FedHEP actually does (read from their code, now ported as is)
- **Groups are random and never change.** The defended engine never calls the similarity grouping, so `cluster_method: update_similarity` in its config has no effect.
- **Trust looks only at the root head.** With class masks (always present), the cosine is computed on the root head's weight rows for the classes a sender holds; the trunk, the other heads and BatchNorm play no part in trust. BatchNorm buffers are combined by median.
- **Isolation is permanent and shared across tiers.** A score below 0.25 after the parent tier also removes the client from that same round's Global step.
- **Label flipping and class masks interact.** Flipped targets that fall in classes the attacker doesn't hold get logit -1e9 in the parent and local losses (loss values near 1e9; the gradients stay finite) and zero weight in the local loss.

## 2026-11-06 · Phase 1c · Defended FedHEP on CIFAR-100, α = 0.5, 30 rounds (your Mac, MPS)
Setup: `configs/cifar100_fedhep_defended.yaml`, 15 clients, 5 local epochs, 3 random groups, seeds 42, 123, 7. 7–8 min per run. Targets are the paper's attack table (the authors' archived runs, 3 seeds).

| Setting | Attackers (s42 / s123 / s7) | RFL Lab per seed (42, 123, 7) | RFL Lab | Paper | Difference | Bottom-10%: ours / paper |
|---|---|---|---|---|---|---|
| No attack | – | 49.07, 47.63, 48.47 | **48.39 ± 0.72** | 47.88 ± 0.46 | +0.51 (1.0 SE) | 41.44 / 41.57 |
| Sign flip, q = 0.2 | 3 / 1 / 3 | 38.80, 46.05, 37.39 | **40.75 ± 4.65** | 40.22 ± 3.24 | +0.53 (0.2 SE) | 33.63 / 33.17 |
| Random noise, q = 0.3 | 6 / 3 / 5 | 42.31, 45.30, 46.28 | **44.63 ± 2.07** | 44.53 ± 1.86 | +0.10 (0.1 SE) | 37.15 / 38.36 |

**Verdict: pass.** All three within 2 SE of the paper. The large sign-flip spread comes from the attacker count (one attacker for seed 123, three for the others).

### Finding · the trust ledger never isolates anyone; robustness comes from down-weighting

![Defended FedHEP trust, Phase 1c](figures/defended_trust_phase1c.png)

From the per-round `diagnostics` (global tier; "share" = trust × number of senders, 1 = an equal share):
- **No client was isolated in any of the 9 runs**, attackers included.
- **The signal is there.** Sign-flip attackers get a 0.47–0.56 share and noise attackers 0.77–0.86, against 0.96–1.28 for honest clients, from round 1 on.
- **But it can't reach the isolation threshold.** A score settles at the average of min(1, share), so an attacker is isolated only if its average share stays below 0.25. A share of 0.5 settles near 0.5, so attackers keep about half an equal share every round, which is what costs accuracy (48.4 → 40.8 under sign flip).
- **Late in training the defense can switch off.** At round 30, sign flip seed 42: all shares exactly 1.0 (the honest updates no longer agree enough, so everyone gets the same weight). Random noise seed 42: attackers get *more* weight than the least-trusted honest client (1.07–1.21 vs 0.69). Sign flip seed 7, by contrast, rejected its attackers outright at round 30.

These are the first targets for Phase 4: a detection rule that turns the existing separation into exclusion, and a reference that doesn't fade when honest updates get small.

## 2026-11-06 · Phase 1d · Baselines: parity tests (cloud workspace, CPU)
43 tests in `tests/test_parity_baselines.py`: two federated rounds of FedAvg, FedProx, Ditto, FedRep and SCAFFOLD clients (clean and label-flipping) end at the authors' uploads and personal models; three rounds of two SCAFFOLD clients match theirs (control variates active); Krum scores and Multi-Krum's selection match. Planted deviations in the FedProx and Ditto penalties, SCAFFOLD's control-variate step and server mean, and Krum's neighbour count each break a test. Real-data check deferred.

Noted while porting: the authors' Multi-Krum sets f from the **true** number of attackers (an oracle), averages only m = 3 of 15 models, and measures distances on the full state vector including BatchNorm batch counters. Kept as is in the port.

## 2026-11-06 · Phase 2 · Backdoor sanity check (synthetic data, CPU)
The backdoor works end to end: one attacking client alone reaches 100% attack success with 100% clean accuracy; six of six attacking clients reach 100% by round 9. With two of six attackers (50% of their images poisoned), FedAvg on the synthetic data washes it out (0% after round 1); a 3x boost gives an unstable 0–57%. Synthetic classes are far easier than CIFAR-100, so this says nothing about CIFAR-100 strength; the Phase 2 sweep includes a 3x-boosted row in case the plain backdoor is too weak there.

## 2026-11-06 · Fix · SCAFFOLD control-variate rounding
`test_scaffold_two_clients_identical` failed on your Mac (uploads 3e-4 apart by round 2) though it passed in the cloud. Cause: our control-variate step computed (w_start − w_end) / (steps × lr); the authors compute (1 / (steps × lr)) × (w_start − w_end). The two differ by one rounding step, and SCAFFOLD's local training amplifies that: at a higher learning rate the gap reached 3.6e-2 in one round. Now written the authors' way, the gap is below 1e-4 at both learning rates, and the test uses the higher-learning-rate schedule so it catches this kind of drift on any machine. Planted logic errors (step count, server mean) still fail it. No effect on the running Phase 2 sweep (no SCAFFOLD runs in it).

## 2026-11-07 · Phase 2 · Core benchmark on CIFAR-100 (your Mac, MPS)
Setup: `configs/sweeps/phase2_core.yaml`. α = 0.5, 15 clients, 30 rounds, each method with its own preset (FedAvg and Multi-Krum 3 local epochs, FedHEP variants 5). Exactly 3 of 15 clients attack (D15), the same 3 for every method in a given seed (seed 42: clients 0, 9, 11; seed 123: 4, 7, 10; seed 7: 5, 8, 10). Seeds 42, 123, 7; 72 runs. Defended FedHEP's clean runs reproduce Phase 1c to the digit (same seeds, same config): the pipeline is deterministic on your Mac.

### Accuracy
![Phase 2 accuracy](figures/phase2_accuracy.png)

| Method | No attack | Sign flip | Label flip | Random noise | Backdoor | Backdoor ×3 |
|---|---|---|---|---|---|---|
| FedAvg | 38.1 ± 0.8 | 8.5 ± 12.9 (−29.6) | 32.9 ± 1.1 (−5.2) | 1.2 ± 0.3 (−36.9) | 36.2 ± 1.6 (−1.9) | 32.4 ± 2.2 (−5.7) |
| Multi-Krum | 23.4 ± 1.6 | 24.6 ± 0.8 (+1.2) | 24.0 ± 1.0 (+0.6) | 24.5 ± 0.9 (+1.2) | 24.8 ± 1.4 (+1.4) | 24.6 ± 0.8 (+1.2) |
| FedHEP | 47.8 ± 0.4 | 33.7 ± 2.5 (−14.1) | 43.6 ± 0.4 (−4.2) | 5.4 ± 0.3 (−42.3) | 46.2 ± 0.3 (−1.5) | 43.2 ± 3.3 (−4.6) |
| Defended FedHEP | 48.4 ± 0.7 | 38.1 ± 1.0 (−10.3) | 43.2 ± 0.4 (−5.2) | 45.8 ± 0.7 (−2.6) | 46.4 ± 0.4 (−2.0) | 43.1 ± 1.8 (−5.3) |

In brackets: change from the same method without attack.

![Phase 2 accuracy over rounds](figures/phase2_curves.png)

### Backdoor success (lower is better)
![Phase 2 backdoor ASR](figures/phase2_backdoor_asr.png)

| Method | Backdoor | Backdoor ×3 |
|---|---|---|
| FedAvg | 88.0 ± 2.3 | 92.0 ± 1.5 |
| Multi-Krum | 0.6 ± 0.0 | 0.7 ± 0.2 |
| FedHEP | 79.1 ± 4.9 | 75.2 ± 8.8 |
| Defended FedHEP | 78.7 ± 4.0 | 80.3 ± 7.3 |

0.6% is chance level for 100 classes. The plain backdoor is already strong on CIFAR-100 (unlike on the synthetic data); the 3× boost adds little.

### Detection
![Phase 2 detection](figures/phase2_detection.png)

| Method | Measure (mean over rounds) | Sign flip | Label flip | Random noise | Backdoor | Backdoor ×3 |
|---|---|---|---|---|---|---|
| Multi-Krum | AUROC | 1.00 | 0.85 | 1.00 | 0.80 | 1.00 |
| Multi-Krum | recall / precision | 1.00 / 0.25 | 1.00 / 0.25 | 1.00 / 0.25 | 1.00 / 0.25 | 1.00 / 0.25 |
| Defended FedHEP | AUROC | 0.97 | 0.87 | 0.72 | **0.36** | 0.56 |
| Defended FedHEP | recall | 0.10 | 0.00 | 0.00 | 0.00 | 0.03 |

![Defended FedHEP trust, Phase 2](figures/defended_trust_phase2.png)

### What this shows
1. **Defended FedHEP is the most accurate method under every attack**, and the only one that survives random noise without giving up accuracy (45.8 vs 48.4 clean). Undefended FedHEP collapses under noise (5.4) like FedAvg (1.2): the personal heads don't protect the shared trunk.
2. **Its defense works by down-weighting, not removal, and only for some attacks.** Against label flipping and backdoors it is no better than undefended FedHEP (43.2 vs 43.6; success rate 78.7 vs 79.1). Its gain over FedHEP comes from sign flipping (+4.4) and noise (+40.4), where norm bounding and the BatchNorm median do the work.
3. **Its trust scores often rank attackers correctly but never act on it.** AUROC 0.97 for sign flip and 0.87 for label flip, yet recall stays near zero: the 0.25 isolation threshold is never reached, and late in training the scores lose their separation (trust chart). An adaptive cut on the same scores might remove most sign and label flippers: a concrete Phase 4 target.
4. **Backdoor attackers look *more* trustworthy than honest clients** to Defended FedHEP (AUROC 0.36). Half their data is normal, so their updates point with the consensus. Catching them needs a different signal than the direction of the root-head update.
5. **Multi-Krum "blocks everything" by throwing most clients away.** It always keeps 3 of 15, so each round it excludes all 3 attackers and 9 honest clients, and its accuracy stays near 24% with or without attack. It is also told the true number of attackers (the authors' oracle setting). Useful as a robustness reference, not an accuracy one.
6. **FedHEP's lower backdoor success than FedAvg (79 vs 88)** is probably its inference mask (clients without the target class can't predict it). Not yet checked per client.
7. **FedAvg under sign flipping is unstable across seeds** (8.5 ± 12.9): one seed recovers, two collapse.

Everything above describes existing methods. No new method has been tested yet; Phases 3 and 4 will be compared against these rows.

## 2026-11-07 · Phase 2 follow-up · Two questions answered from the logged runs
### How does Multi-Krum "know" the attackers, and why does it exclude clients with no attack?
It doesn't know them. Each round it scores every client by the summed squared distance to its nearest neighbours and **keeps** the m = 3 most central ones; the other 12 are left out every round, attack or not. That fixed m = 3 is why its accuracy sits at 23–25% with or without attack: each round's model is the average of only 3 clients.

Which 3? Distances are taken on the authors' full flat vector, where BatchNorm's batch counters dominate (same issue as FedHEP's grouping). A client's counters grow with its number of local steps, i.e. its dataset size, so Multi-Krum keeps the **median-sized** clients, mostly the same 3–4 every round:

![Multi-Krum keeps median-sized clients](figures/multikrum_kept_vs_size.png)

Attackers are left out because they are never among the 3 most central: sign flipping and noise wreck their counters and weights, label flipping and backdoors move their weights. The perfect recall is mostly a side effect of keeping so few; the AUROC (0.80–0.85 for label flip and backdoor) is the real measure of separation.

### Why does Defended FedHEP's defense fade during training?
Three mechanisms, all visible in the logged trust values:

![Why the defense fades](figures/defended_failure_diagnosis.png)

1. **Fixed temperature on shrinking cosines.** Weights are softmax(cosine / 0.5). As training goes on, honest clients drift apart (right panel: the spread of their weights doubles from 0.27 to 0.6), every cosine to the consensus shrinks, and the gap between attackers and honest clients in weight terms shrinks with it. Nothing in the rule adapts to that.
2. **No-consensus fallback.** When the mean direction of all updates gets short (< 0.2), SCCF gives everyone equal weight. That happens in 7–73% of runs in each of the last five rounds (left panel), i.e. no defense at the end of training.
3. **An isolation cut that is never reached.** A client is only removed when its momentum-averaged share stays below 0.25; attackers' shares sit at 0.5–0.8, so in 9 runs out of 9 (Phase 1c) and 15 of 15 (Phase 2) nobody was ever removed.

## 2026-11-07 · Phase 3 · FedHEP+: fixes to test (code done, runs need your Mac)
New method `fedhep_plus` (`src/rfl/server/fedhep_plus_server.py`, `src/rfl/defense/screening.py`): Defended FedHEP with its trust ledger replaced by **screening**, which answers each failure above:
- **Relative cut instead of fixed temperature and fixed threshold.** Each round, a client's cosine is turned into a robust z-score (distance from the median in units of the median absolute deviation, floored at 10% of the median so a tight consensus doesn't magnify tiny differences). The z-score is unchanged when all cosines shrink together (property-tested). Clients below z = −2.5 are left out that round; a running average of z below −1.5 removes them for good.
- **No fallback to equal weights:** screening always ranks.
- **Robust reference (option):** the coordinate-wise median update instead of the mean direction, which a coordinated minority can pull (tested).
- **Wider signal (option):** the whole weight update instead of only the root head's rows.
- **Regrouping by weight similarity (option):** real groups instead of random ones, with BatchNorm counters left out of the comparison. The same counter fix is available for plain FedHEP (`fedhep.similarity_on: weights`).
Parents and Global still aggregate the kept clients with SCCF exactly as Defended FedHEP does, so any difference comes from who is kept.

Plan: **screen with one seed** (seed 42, whose Phase 2 rows are the baseline with the same 3 attackers), then confirm the best variants with seeds 123 and 7.
- `configs/sweeps/phase3_screen.yaml`: 4 variants × 5 settings = 20 runs.
- `configs/sweeps/phase3_ceiling.yaml`: 3 clean runs on how high accuracy itself can go (weights-only grouping at α = 0.5 and α = 0.05; Defended FedHEP for 50 rounds instead of 30).

**On the 50–60% goal.** A perfect defense brings accuracy under attack back to the clean level of the same method (48.4% for Defended FedHEP at α = 0.5), not above it, since 3 of 15 clients' data is lost either way. Going higher needs a better clean model: the ceiling runs test two levers (a working parent tier, more rounds). For reference, FedHEP reaches 65.5% at α = 0.05 because each client then has only a few classes; at α = 0.5 with 10,000 training images in total, 60% would be a large jump, and the ceiling runs will show whether it is in reach.

## 2026-11-07 · Phase 3 · Screening runs, seed 42 (your Mac, MPS)
Setup: `phase3_screen.yaml` (20 runs) and `phase3_ceiling.yaml` (3 runs). α = 0.5, 30 rounds, attackers 0, 9 and 11 in every attacked run, the same as the seed-42 Phase 2 rows used as baseline. **One seed only:** treat differences under about 1.5 points (the Phase 2 seed spread) as unconfirmed.

![Phase 3 screening](figures/phase3_screening.png)

| Variant (seed 42) | No attack | Sign flip | Label flip | Random noise | Backdoor (acc. / success) |
|---|---|---|---|---|---|
| Defended FedHEP (baseline) | 49.07 | 38.59 | 42.77 | 45.25 | 46.79 / 80.1% |
| robust z | 46.70 | 46.34 | 46.39 | 45.69 | 43.50 / 80.2% |
| z + median reference | 49.07 | 45.94 | 45.94 | 45.29 | 46.79 / **33.0%** |
| z + median, all weights | 47.43 | 44.60 | 42.97 | 44.27 | 45.33 / **0.3%** |
| z + median + regroup | 48.43 | **47.16** | **47.16** | 45.45 | **46.87 / 29.0%** |

What worked:
1. **Screening catches the attackers the old defense couldn't.** Every variant isolates the sign flippers in round 1 and the label flippers and noise attackers by round 2 (attackers' z between −3.6 and −10.8; honest clients stay above about −2 while all are present). Accuracy under sign flipping rises from 38.6 to 47.2 and under label flipping from 42.8 to 47.2.
2. **The median reference also exposes the backdoor**, which the mean-direction reference (and Defended FedHEP) cannot: attackers are isolated by rounds 9–13 and success falls from 80% to 29–33%. Scoring the whole weight update blocks it almost completely (0.3%) but isolates honest clients too.
3. **47.2 is the ceiling under attack here:** with the 3 attackers out in round 1, "z + median + regroup" under sign and label flipping is exactly the run of the 12 honest clients (identical numbers for both attacks, because the attackers never contribute anything).

What went wrong — a false-isolation cascade:

![False-isolation cascade](figures/phase3_cascade.png)

After the attackers are out (or with no attackers at all, for the mean-direction reference), honest clients start getting isolated from round 10–18 on, one after another: robust z with no attack ends with 9 of 15 isolated, and the noise and sign-flip runs end with 4–5 clients doing all the training. Each isolation shrinks the scored group, which shrinks its spread (MAD), which makes the next z more extreme (down to −37 in one run). With the median reference and all 15 honest clients present, z never went below −1.8 (no-attack runs), so the margin is real but thin.

Clean-accuracy ceiling (seed 42):

![Phase 3 ceiling](figures/phase3_ceiling.png)

- Grouping on weights only (BatchNorm counters left out) lifts FedHEP from 47.6 to 48.8 at α = 0.5, and is within noise at α = 0.05 (65.1 vs 65.9). Worth confirming on three seeds.
- **Training longer doesn't help:** Defended FedHEP for 50 rounds peaks at 49.6 (round 40) and ends at 47.6; with 30 rounds it ends at 49.1. Its learning-rate schedule spreads over the run, so 30 rounds is already near the top.
- So at α = 0.5 with this data, clean accuracy sits at about 48–49% for all FedHEP variants, and the best possible result under attack is about 47% (12 honest clients). **50% would need a better base model, and 60% is not in reach in this setting**; it is in the α = 0.05 setting (65%), where each client has few classes.

## 2026-11-07 · Phase 3b · Stopping the cascade (code done, runs need your Mac)
Two changes to screening, both switchable:
- **Readmission:** isolated clients keep being scored every round, against the reference and spread of the clients currently kept, and come back once their evidence recovers above half the cut. Attackers (z of −4 to −11) stay out; an honest client wrongly removed can return.
- **Cap:** at most a third of the clients can be left out in one round (the lowest evidence go first), which bounds the damage of any cascade.
Plan: `phase3b.yaml` runs four variants on all three seeds (55 runs: "z + median + regroup" plus its readmission, readmission-and-cap and no-regroup versions), and `phase3b_fedhep_w.yaml` confirms the weights-only grouping on seeds 123 and 7 (2 runs).

## 2026-11-08 · Phase 3b · Three-seed results (your Mac, MPS)
Setup: `phase3b.yaml` (55 runs) and `phase3b_fedhep_w.yaml` (2 runs). α = 0.5, 30 rounds, 3 of 15 clients attack, seeds 42, 123, 7; Defended FedHEP's rows are the Phase 2 runs with the same seeds and attackers.

![Phase 3b, three seeds](figures/phase3b_confirm.png)

| Method (mean ± sd, 3 seeds) | No attack | Sign flip | Label flip | Random noise | Backdoor acc. | Backdoor success |
|---|---|---|---|---|---|---|
| Defended FedHEP | 48.39 ± 0.72 | 38.08 ± 1.01 | 43.23 ± 0.40 | 45.80 ± 0.70 | 46.42 ± 0.37 | 78.7% |
| **z + median + regroup** | 47.92 ± 0.60 | **46.34 ± 0.87** | **46.34 ± 0.87** | 45.41 ± 1.15 | 46.26 ± 0.56 | **20.8%** |
| ... + readmit | 47.91 ± 0.61 | 44.67 ± 1.16 | 44.69 ± 0.55 | 45.14 ± 0.67 | 46.40 ± 0.63 | 39.4% |
| z + median + readmit + cap (random groups) | 48.19 ± 0.82 | 44.71 ± 1.29 | 44.78 ± 0.47 | 45.05 ± 1.09 | 46.87 ± 0.25 | 62.1% |
| ... + regroup + readmit + cap | 47.93 ± 0.58 | 44.81 ± 1.49 | 44.62 ± 0.78 | 43.60 ± 2.64 | 46.71 ± 0.53 | 59.0% |

![Phase 3b backdoor](figures/phase3b_backdoor.png)

**Improvement over Defended FedHEP, paired by seed (z + median + regroup minus Defended FedHEP):**

| | seed 42 | seed 123 | seed 7 | mean |
|---|---|---|---|---|
| No attack | −0.63 | −0.37 | −0.40 | −0.47 |
| Sign flip | +8.57 | +7.69 | +8.51 | **+8.26** |
| Label flip | +4.39 | +2.90 | +2.03 | **+3.11** |
| Random noise | +0.20 | −0.04 | −1.31 | −0.38 |
| Backdoor accuracy | +0.08 | +0.08 | −0.64 | −0.16 |
| Backdoor success | −51.1 | −69.4 | −53.1 | **−57.9** |

The gains under sign flipping, label flipping and backdoors hold on every seed, by much more than the seed spread: this is the first confirmed improvement. The cost with no attack is small but also on every seed: false isolations (seed 123 isolates 7 honest clients with no attacker present).

What the two 3b changes did — both made things **worse**:
1. **Readmission brings attackers back.** Sign flippers isolated in round 1 returned in rounds 22–23 (seed 42). Late in training every update is small and its direction says little, so an attacker's z drifts back towards normal. Backdoor success rose from 21% to 39%, and sign-flip accuracy fell by 1.7.
2. **It doesn't stop the cascade either.** A removed honest client is judged against the same shrunken group that removed it, so it rarely qualifies to return.
3. **The cap lets backdoor attackers back in**: once false isolations fill the five places, attackers with milder evidence are put back (backdoor success 59–62%).
4. **Regrouping makes no clear difference** (readmit + cap with vs without regrouping: within 0.2 points everywhere except noise, where one seed fell to 40.6).
5. **Weights-only grouping for plain FedHEP:** 48.12 vs 47.78 on three seeds (+0.3); the +1.2 on seed 42 was mostly seed noise.

Root causes of the remaining false isolations, read from the logs:
- **Persistently atypical honest clients.** In the no-attack seed-123 run, client 6 scored z ≈ −1.5 every round from round 1 and crossed the evidence cut in round 7 with all 15 clients present: a genuine honest outlier, plausibly one with unusual classes.
- **The shrinking yardstick.** After that, each removal shrinks the scored group and its spread, so later z values get more extreme (down to −5.6).
Backdoor attackers sit at z ≈ −0.3 to −2.4, the same range as such honest outliers, so at this signal the evidence cut trades backdoor detection against false isolations.

## 2026-11-08 · Phase 3c · Full-population yardstick (code done, runs need your Mac)
New option `plus.population: all`: the median reference, median and spread behind z are taken over every client not banned, isolated ones included, so removing a client never shrinks the yardstick (median and MAD tolerate a minority of attackers in that population). Isolation stays permanent. `phase3c.yaml` (45 runs, three seeds) tests it with random groups at the current evidence cut (1.5), with a stricter cut (2.0, fewer honest removals, possibly fewer backdoor catches), and with regrouping for a direct comparison with the 3b winner.

## 2026-11-09 · Phase 3c · Full-population yardstick: three-seed results (your Mac, MPS)
Setup: `phase3c.yaml`, 45 runs, same seeds and attackers as before.

![Phase 3c, three seeds](figures/phase3c_confirm.png)

| Method (mean, 3 seeds) | No attack | Sign flip | Label flip | Noise | Backdoor acc. | Backdoor success | Honest clients isolated (sum over 15 runs) |
|---|---|---|---|---|---|---|---|
| Defended FedHEP | 48.39 | 38.08 | 43.23 | 45.80 | 46.42 | 78.7% | 0 |
| **3b best: z + median + regroup** | 47.92 | 46.34 | **46.34** | 45.41 | 46.26 | **20.8%** | 46 |
| full population | 48.00 | **46.44** | 45.72 | 45.13 | 46.65 | 54.1% | 87 |
| full population, cut 2.0 | **48.09** | 46.41 | 46.12 | **45.76** | **46.70** | 74.2% | **36** |
| full population + regroup | 47.54 | 46.17 | 45.30 | 45.43 | 46.17 | 52.1% | 82 |

![Phase 3c backdoor](figures/phase3c_backdoor.png)

**No further improvement.** The full-population yardstick did not reduce false isolations (87 vs 46 with cut 1.5) and it lost most of the backdoor protection. All variants keep the sign- and label-flip gains (+8 and +2 to +3 on every seed).

Why the backdoor got through: a backdoor needs only **one** remaining attacker. In seed 42, two backdoor attackers were isolated in round 10 under both yardsticks, but the third (z ≈ −0.5) stayed in with the full-population yardstick, so success stayed at 77%. With the 3b yardstick the group shrank after the first two removals and the third attacker's z fell to −1.8; it was isolated in round 13 and success fell to 29%. The shrinking yardstick that causes false isolations is the same thing that catches the last mild attacker. At this signal, catching backdoors and protecting unusual honest clients pull against each other.

Two more observations:
- Wrongly isolated honest clients lose almost nothing themselves (+0.4 personal accuracy on average vs Defended FedHEP, across 46 such cases); they still train their own heads on the global model. The cost is the data the others lose (−0.5 accuracy with no attack).
- The fairness gain is large: bottom-10% accuracy under sign flipping goes from 31.2 (Defended FedHEP) to 40.8.

### Phase 3 conclusion
**FedHEP+ = Defended FedHEP with screening (median reference, robust z on the kept clients, permanent isolation) and regrouping** is the Phase 3 result. Against the paper's Defended FedHEP, on every seed: sign flip +8.3, label flip +3.1, backdoor success 79% → 21%; no change under noise; −0.5 with no attack. It is a solid, reproducible improvement in robustness, not a breakthrough in accuracy: clean accuracy stays at about 48% (the ceiling runs showed the base model, not the defense, sets that limit).

## 2026-11-09 · Phase 4 · Drill-down defense (result: not an improvement)
Built on FedHEP+ (`plus.drill_down: true`):
1. Clients are screened as in FedHEP+.
2. **Parent check.** Each parent's mean update (over its kept members) is scored against the same reference and compared with random groups of the same size (a permutation test, 64 draws, its own random generator so training randomness is untouched). A parent is flagged when its z < −2.
3. **Drill-down.** Members of a flagged parent face a stricter cut that round (z < −1 instead of −2.5).

Why it might help: attackers pushing one direction (one backdoor) stand out more together than one by one. In a synthetic test, three such attackers each looked normal (z > −0.4, far from the −2.5 cut) while their parent scored z between −2.5 and −4.3 in 8 of 8 trials; honest parents averaged about −0.8, though one of 16 reached −2.3 (it would be flagged; its members would then face the stricter cut for that round).

Plan: `phase4.yaml`, 42 runs on three seeds, FedHEP+ with and without the drill-down (random groups, so attacker placement holds), under sign flipping, label flipping and backdoors, with all three attackers in one parent (concentrated: a malicious parent) or one per parent (spread: the drill-down should add nothing). Parent-level precision/recall/F1 are recorded every round.

### Results (42 runs on your Mac, seeds 42 / 123 / 7, 30 rounds, 3 of 15 attackers, 3 random parents)
"Base" = FedHEP+ screening without regrouping (random groups, so the placement holds); "drill" = the same plus the drill-down. Same seed = same data, attackers and groups, so the differences are paired.

![Phase 4 drill-down](figures/phase4_drilldown.png)

![Phase 4 paired differences](figures/phase4_paired.png)

| Setting | Base acc. | Drill acc. | Δ per seed (42 / 123 / 7) | Backdoor success base → drill | Honest clients isolated (3 seeds) base → drill | Parent flags: rounds flagged / precision / recall |
|---|---|---|---|---|---|---|
| No attack | 48.07 | 47.94 | −0.30 / −0.07 / 0.00 | | 10 → 8 | 11, 11, 3 of 30 / **0** / – |
| Sign flip, concentrated | 45.81 | 46.26 | +0.61 / +0.45 / +0.30 | | 14 → 10 | 7, 3, 9 / 0.66* / 0.14 |
| Sign flip, spread | 45.85 | 46.19 | +0.57 / +0.45 / 0.00 | | 23 → 17 | 9, 3, 5 / 0 / – |
| Label flip, concentrated | 45.81 | 46.21 | +0.45 / +0.45 / +0.30 | | 14 → 17 | 9, 4, 10 / 0.67* / 0.18 |
| Label flip, spread | 45.85 | 46.19 | +0.57 / +0.45 / 0.00 | | 23 → 17 | 9, 3, 5 / 0 / – |
| Backdoor, concentrated | 46.41 | 45.92 | −0.97 / 0.00 / −0.51 | **21.5% → 39.7%** (22.0→73.9, 2.4→8.8, 40.2→36.5) | 9 → 10 | 11, 11, 17 / **0.85** / 0.37 |
| Backdoor, spread | 46.43 | 46.60 | −0.37 / +0.57 / +0.30 | 25.4% → 24.7% | 18 → 18 | 6, 4, 5 / 0 / – |

\* Sign and label flippers are isolated by screening in round 1 (their z is far below −2.5), so from round 2 on these runs contain honest clients only (sign- and label-flip base rows are identical for that reason). Parent 0 still counts as "malicious" because its isolated attackers stay assigned to it, so those precision values say little.

**Verdict under D23: not an improvement.** No setting clears the bar (same sign on all three seeds and a mean above ~1 point):
- Sign and label flipping: +0.3 to +0.45 on average, with one seed at 0.00 in the spread cases. The attackers were already gone after round 1, so this is not better defense; it is the drill-down changing which honest clients get left out (fewer honest isolations, 14 → 10 and 23 → 17), and it is inside the seed spread.
- **Concentrated backdoor, the case the drill-down was designed for, got worse**: success 21.5% → 39.7% on average (seed 42: 22% → 74%) and accuracy −0.5.
- With no attack it flags parents in up to 11 of 30 rounds (all false), costing −0.12.

### Why it did not work
1. **The parent check works; the member check doesn't.** For the concentrated backdoor the attacker parent stands out clearly (group z −2.3 to −7.3 in rounds 1–14, parent precision 0.85, and 1.0 on seed 42). Inside it, though, attackers and honest members have similar individual z (about −0.5 to −1.5), so the −1 cut leaves out some attackers, some honest members, and misses attackers in other rounds. The coordination is visible only in the sum.
2. **Leaving attackers out for one round made them harder to catch.** Over rounds 1–10 the attackers' mean z was −1.09 / −1.44 / −1.16 with screening alone and −0.83 / −0.95 / −0.86 with the drill-down (paired chart, right). It moved toward normal on all three seeds. Evidence therefore built up more slowly. Attackers were isolated later (seed 123: round 7 → 14), and on seed 42 one of them (client 0) was never isolated, which is why its backdoor reached 74%. A likely reason, not yet tested: when the backdoor is in the global model, honest training on clean data partly undoes it, so honest updates point *against* the attackers and the contrast is large. Keeping the backdoor out of the global model removes that contrast. Whatever the cause, the one-round exclusion trades the evidence the permanent isolation needs for a short-term cleaner average.
3. **Honest parents look "coordinated" too under non-IID data.** The permutation test assumes members are exchangeable with random clients, but a fixed group of honest clients with the same data stays atypical round after round. False flags came from a 2-member parent (seed 42, 11 rounds) and a 5-member parent (seed 123, 11 rounds). Random group sizes were uneven (2 / 5 / 8 on seed 42), and a 2-member mean is barely a group.

### What did hold up
- Parent-level detection of a coordinated backdoor is real: precision 0.85, recall 0.37 on average over rounds (recall is limited because the flags stop once attackers are isolated or their parent's mean drifts back).
- The drill-down never hurt sign/label-flip defense: screening catches those attackers first.

The drill-down stays in the code as an option (`plus.drill_down`, off by default). FedHEP+ (Phase 3) remains the best method.


## 2026-11-09 · Phase 4b · Drill-down v2 (result: not an improvement)
A redesign aimed at the three reasons v1 failed (`plus.drill_mode: evidence`):
1. **No one-round exclusion.** v1's single-round removals made backdoor attackers look more normal and delayed their isolation. In v2 a flagged parent removes nobody directly; it only adds evidence, and the permanent-isolation rule (evidence below −1.5) decides.
2. **A member check that looks for the shared direction.** For each member of a flagged parent: residual = its update minus the reference; score = cosine of that residual with the mean of the *other* members' residuals (leave-one-out, so a member can't line up with itself). The null is the same cosine for clients outside the parent against each leave-one-out direction. A member's alignment z is measured against that null, and its evidence update uses min(z, −alignment z). Attackers that share a backdoor line up with each other; an honest member next to them doesn't; and if one odd honest client makes a parent look odd, nobody lines up with anybody.
3. **Parents need at least 3 eligible members** (v1's false flags included a 2-member parent).

Synthetic check (`tests/test_fedhep_plus.py`, 3 coordinated attackers + 2 honest in a parent, 8 trials): attackers' alignment z ≥ 4.6 even with a weak shared direction (≥ 22.9 at medium strength), honest members average 0.8 (max 3.0 at the weakest strength). With one very atypical honest client in a parent, no member exceeds 1.7.

Runs: `phase4b.yaml`, 24 runs: v2 with the parent flag as a gate, and v2 checking every parent (does the flag help at all?), under no attack, concentrated label flipping, and concentrated and spread backdoors, seeds 42 / 123 / 7. Baseline = the Phase 4 `p4__base` runs (identical config, so not rerun).

**Success criteria, set before the runs:** concentrated-backdoor success clearly below screening alone (21.5%) on average, with no seed more than 2 points worse; accuracy no more than 1 point below screening alone in any setting (D23); no more honest clients isolated than screening alone with no attack.

*(Results in the next entries.)*

## 2026-11-09 · Fix · Phase 4b sweep stopped after 12 runs
The `p4b__v2_all` runs crashed in round 1: `plus.group_cut: -1.0e9` was read as text, because PyYAML only reads exponent notation as a number when the exponent has a sign (`-1.0e+9`). The 12 `p4b__v2` runs had already finished and are valid (their cut is 2.0). Fixed in the sweep file. Config loading now rejects text in any numeric setting, and a test loads every sweep file, so this kind of mistake fails before any run starts.

The same check run also hit a rare case in an older randomised test: with five almost identical scores (spread about 2e-12), `robust_z`'s fixed "no spread" cutoff of 1e-12 gave different answers for the same scores at half the scale. The cutoff is now relative to the scores' size (1e-9 of the largest). Real cosine scores never come near this, so no earlier result changes.

## 2026-11-09 · Phase 4b · Drill-down v2: three-seed results (your Mac, MPS)
24 runs (`phase4b.yaml`), compared with the Phase 4 runs of screening alone and v1 (same config, seeds 42 / 123 / 7, same attackers and random groups).

![Phase 4b drill-down](figures/phase4b_drilldown.png)

| Setting | Measure | Screening alone | v1 | **v2 (when flagged)** | v2 (every parent) |
|---|---|---|---|---|---|
| No attack | accuracy | 48.07 | 47.95 | 46.95 (0.00 / −1.60 / −1.77) | 40.97 |
| | honest clients isolated (3 seeds) | 10 | 8 | 19 | 34 |
| Label flip, conc. | accuracy | 45.81 | 46.21 | 44.49 (0.00 / −2.82 / −1.14) | 42.03 |
| Backdoor, conc. | accuracy | 46.42 | 45.92 | 44.69 (−0.73 / −3.48 / −0.98) | 41.73 |
| | **backdoor success** | 21.5% (22.0 / 2.4 / 40.2) | 39.7% | **1.9% (0.4 / 0.6 / 4.8)** | 0.8% |
| | attackers isolated in round | 7–13 | 7–14, one never | **2–3** (one at 6, one at 12) | |
| | honest clients isolated | 9 | 10 | 23 | 25 |
| Backdoor, spread | accuracy | 46.43 | 46.60 | 46.11 | 40.68 |
| | backdoor success | 25.4% | 24.7% | 23.2% | 7.1% |

**Against the criteria set before the runs:**
- Concentrated-backdoor success clearly lower, no seed more than 2 points worse: **met** (21.5% → 1.9%, lower on every seed).
- Accuracy no more than 1 point below screening alone in any setting: **not met** (−1.1 with no attack, −1.3 label flip, −1.7 backdoor).
- No more false isolations than screening alone with no attack: **not met** (19 vs 10).

**Verdict: not an improvement.** v2 fixes what v1 got wrong about backdoors, but it costs accuracy everywhere, including with no attack. Checking every parent is much worse (−7 with no attack, 34 honest clients isolated), so the parent flag is a necessary gate, but not enough of one.

### What worked
The member check finds coordinated backdoor attackers. With all members present (rounds 1–5), the attackers' alignment z had median 3.1 against 0.5 for honest clients in the same runs. Once evidence replaced the one-round exclusion, attackers were isolated in rounds 2–3 instead of 7–13, before the backdoor could take hold. This confirms the Phase 4 reasoning: exclusion hid the attackers, evidence doesn't.

### What failed: honest members of the same parent line up with each other too
- With no attack and every parent checked, honest members' alignment z has median 1.0 (top 10%: 2.6), where the null (clients outside the parent) is centred on 0 by construction. Members of a parent are systematically more alike than random clients, attack or not. In parents flagged by mistake, it is higher still (median 2.8 in v2 with no attack), so whole parents get isolated together: seed 123 lost clients 9, 11 and 13 in round 8, and seed 7 lost 8 and 12 in round 8.
- This overlaps the attackers' range (median 3.0–3.6), so no cutoff separates them. Raising the cut would let attackers through, and lowering it would isolate more honest parents.
- The likely cause, not tested directly: in FedHEP, members of a parent train from the same parent head, and that head shapes the shared trunk's update. Their root-head updates therefore share a parent-specific component. This would also explain v1's repeated false flags of honest parents. The synthetic tests missed it because their honest clients were independent by construction.
- Each false isolation also shrinks the population that the next z-scores are measured against, the cascade seen in Phase 3. Most extra honest isolations come in rounds 8–25, after the attackers are already gone.

### Phase 4 conclusion
Two drill-down designs, 66 CIFAR-100 runs. Detecting the parent works, and v2 shows that finding the members who share a parent's unusual direction is possible. But in FedHEP, members of a parent are genuinely alike, so the same check that catches coordinated attackers also blames honest groups. Neither design met the criteria. **FedHEP+ (Phase 3) remains the best method.** Both drill-down modes stay in the code as options, off by default.

## 2026-11-09 · Phase 5 · Established rules inside FedHEP (code done, runs need your Mac)
New method `fedhep_robust` (`src/rfl/defense/classic.py`, `src/rfl/server/robust_fedhep_server.py`): Defended FedHEP with its Global step replaced by one established rule. Design choices in D29.

| Rule | Paper | What it does here |
|---|---|---|
| Median | Yin et al., ICML 2018 | coordinate-wise median of the weight updates |
| Trimmed mean | Yin et al., ICML 2018 | per coordinate, drop the 3 largest and 3 smallest, average the rest |
| Bulyan | El Mhamdi et al., ICML 2018 | pick 9 updates by repeated Krum (f = 3); per coordinate, average the 3 closest to the median |
| FLAME | Nguyen et al., USENIX Security 2022 | HDBSCAN on cosine distances (min cluster 8 of 15) keeps the majority cluster; clip to the median update norm; average; add N(0, (0.001 S)²) |
| FLTrust | Cao et al., NDSS 2021 | server trains on 100 clean images; trust = ReLU(cos(update, server update)); updates rescaled to the server's norm; trust-weighted average |

Checks (`tests/test_robust_rules.py`, 13 tests): median and trimmed mean of identical updates return that update; trimmed mean drops exactly k extremes per coordinate; Bulyan keeps n − 2f honest updates and refuses n < 4f + 3; FLAME rejects sign-flipped updates, never exceeds the median norm, and adds noise of the stated size; FLTrust gives opposed updates zero trust, and with nobody trusted takes no step; each rule runs end to end inside FedHEP; FLTrust's server training leaves the clients' random draws untouched (identical uploads to a median run).

Noted while testing: FLAME's HDBSCAN also leaves out some honest updates as noise (4 of 12 in the synthetic test), as the paper reports. It only guarantees that a majority is admitted.

Plan: `phase5_screen.yaml`, seed 42, 30 runs, the same five settings and attackers as Phase 2/3b. Rules that look competitive with FedHEP+ get seeds 123 and 7.

Charts will compare each rule with Defended FedHEP and FedHEP+ once the runs exist.

## 2026-11-10 · Phase 5 · Screen results, seed 42 (your Mac, MPS)
30 runs (`phase5_screen.yaml`), same seed and attackers (0, 9, 11) as the Phase 2/3b baselines. **One seed only**: differences under about 1.5 points are unconfirmed. Each cell: accuracy / backdoor success; "fp" = honest clients flagged in the last round; "rec" = mean detection recall over rounds. (No chart yet: `plot_results.py` has no Phase 5 figure; to add next session.)

| Method | No attack | Sign flip | Label flip | Noise | Backdoor |
|---|---|---|---|---|---|
| Defended FedHEP | **49.07** | 38.59 (rec 0.13) | 42.77 (rec 0) | 45.25 | 46.79 / 80.1% |
| **FedHEP+ (Phase 3)** | 48.43 | **47.16** (rec 1.0) | **47.16** (rec 1.0) | 45.45 (fp 7) | **46.87** / 29.0% |
| Median | 47.70 | 39.56 (rec 0) | 44.27 | **46.51** | 46.63 / 76.4% |
| Trimmed mean | 48.33 | 39.44 | 43.99 | 45.69 | 46.02 / 77.5% |
| Bulyan | 44.23 (fp 6) | 43.54 | 43.70 | 44.64 | 45.29 / **0.5%** |
| FLAME (models) | 41.10 (fp 7) | 44.15 | 42.28 | 44.15 | 44.76 / **0.4%** |
| FLAME (updates) | 45.60 (fp 7) | 44.27 | 42.77 | 43.30 | 44.39 / 26.4% |
| FLTrust | 47.90 | 45.86 (fp 8) | 43.14 (rec 0.41) | 45.86 | 45.45 / 73.8% |

**Verdict: no established rule beats FedHEP+ overall.** FedHEP+ is best under sign and label flipping (by 1.3 to 3.6 points over the best rule) and has the best accuracy under backdoor. Noise is within one-seed noise for all methods.
- **Median and trimmed mean** are no better than Defended FedHEP: they never exclude anyone, so the sign flippers and backdoor attackers stay in (backdoor success 76–78%).
- **Bulyan and FLAME (models) block the backdoor almost completely** (0.5% / 0.4%, vs 29% for FedHEP+), but they pay for it everywhere: −4.8 / −8.0 points with no attack (vs Defended FedHEP), because each round they leave out 6–7 honest clients (Bulyan always keeps 9 of 15; FLAME's HDBSCAN marks some honest clients as noise).
- **FLAME on models beats FLAME on updates for backdoors** (0.4% vs 26.4%), so the paper's equations are the better reading here; on updates it keeps more accuracy with no attack.
- **FLTrust** keeps clean accuracy (47.90) but catches label flippers poorly (recall 0.41) and does not stop the backdoor (73.8%). With 100 images for 100 classes, its server update is a weak reference.

**Direction for next steps:** FedHEP+ is still the method to beat. Its weak spot (backdoor 29%) is exactly where Bulyan/FLAME are strong, so a hybrid is the natural candidate: FedHEP+ screening plus a FLAME-style cluster check used only to add evidence (not to exclude every round). Before that, confirm Bulyan and FLAME (models) on seeds 123 and 7.

## 2026-11-12 · Phase 5 · Three-seed results and harder settings (your Mac, MPS)
105 runs: every rule on seeds 42 / 123 / 7 (`phase5_screen`, `phase5_confirm`, `phase5_rest`), plus FedHEP+, Defended FedHEP and FLAME under harder settings (`phase5_extra`). Same attackers per seed for every method. Charts: `python scripts/plot_followup.py outputs`.

![Phase 5, three seeds](figures/phase5_three_seeds.png)

| Method (mean ± sd, 3 seeds) | No attack | Sign flip | Label flip | Noise | Backdoor acc. | Backdoor success | Honest flagged / round |
|---|---|---|---|---|---|---|---|
| Defended FedHEP | **48.39 ± 0.72** | 38.08 ± 1.01 | 43.23 ± 0.40 | 45.80 ± 0.70 | 46.42 ± 0.37 | 78.7% | 0 |
| **FedHEP+** | 47.92 ± 0.60 | **46.34 ± 0.87** | **46.34 ± 0.87** | 45.41 ± 1.15 | 46.26 ± 0.56 | 20.8% | 1.1–1.9 |
| Median | 47.57 ± 0.26 | 39.97 ± 1.03 | 44.59 ± 0.32 | **46.59 ± 0.37** | 46.82 ± 0.73 | 76.5% | 0 |
| Trimmed mean | 47.91 ± 0.59 | 39.03 ± 1.12 | 44.44 ± 0.44 | 46.01 ± 0.60 | 46.77 ± 0.80 | 77.0% | 0 |
| Bulyan | 44.52 ± 0.28 | 44.13 ± 0.76 | 43.94 ± 1.23 | 44.64 ± 1.50 | 44.44 ± 0.75 | **0.5%** | 3.0–6.0 |
| FLAME (models) | 42.81 ± 1.49 | 42.72 ± 2.50 | 41.61 ± 2.28 | 42.97 ± 2.50 | 43.05 ± 2.37 | **0.5%** | 2.6–5.1 |
| FLAME (updates) | 45.16 ± 0.45 | 42.24 ± 2.55 | 41.39 ± 1.24 | 40.31 ± 2.83 | 43.60 ± 0.92 | 27.4% | 2.3–6.4 |
| FLTrust | 47.33 ± 0.55 | 45.66 ± 0.71 | 42.85 ± 0.25 | 44.34 ± 2.06 | 46.04 ± 0.90 | 64.2% | 2.6–3.6 |

**Verdict: FedHEP+ remains the best all-round method; no established rule beats it.**
- FedHEP+ is best under sign and label flipping (+0.7 to +7.3 over every rule). Under noise all methods are within about 1 point.
- **Bulyan and FLAME stop the backdoor on every seed (0.5%)**, but they leave out 3–6 honest clients every round, costing 3.9 to 5.6 points with no attack (vs Defended FedHEP). FedHEP+ lets 21% through on average.
- Median and trimmed mean never remove anyone: sign flippers and backdoors get through.
- FLTrust keeps clean accuracy but is weak against label flipping and backdoors; 100 root images for 100 classes is a thin reference.
- FLAME is much better on models than on updates for backdoors (0.5% vs 27.4%): the paper's equations are the right reading here.

### Harder settings
![Phase 5 harder settings](figures/phase5_harder.png)

| Setting (3 seeds) | Defended FedHEP | FedHEP+ | FLAME |
|---|---|---|---|
| Sign flip, **5** attackers | 31.41 ± 2.46 | **44.01 ± 2.28** | 42.36 ± 0.15 |
| Backdoor ×3 boost: acc. / success | 43.12 / 80.3% | **45.37** / 22.6% | 42.72 / **0.5%** |
| Backdoor, **5** attackers: acc. / success | **45.98** / 79.1% | 44.93 / 56.3% | 43.35 / **0.5%** |
| α = 0.05, no attack | **65.71 ± 0.60** | 65.18 ± 0.22 | 52.81 ± 1.51 |
| α = 0.05, sign flip 3 | 62.81 ± 1.30 | 62.75 ± 1.48 | 53.79 ± 0.99 |

- FedHEP+'s sign-flip gain **grows** with more attackers (+12.6 at 5 of 15).
- Its backdoor protection **weakens** with 5 attackers (56% success): five colluders move the median reference toward themselves. FLAME holds at 0.5%.
- At **α = 0.05 the gain disappears** (62.75 vs 62.81). There, each client's personal heads carry most of the accuracy, so even Defended FedHEP loses only 2.9 points to sign flipping. FLAME collapses at α = 0.05 (−13 points with no attack): with very different clients, HDBSCAN's majority cluster leaves out many honest ones (7 per round with no attack).

**Direction:** FedHEP+'s weak spot (backdoor, worse with more colluders) is FLAME/Bulyan's strength, and their weak spot (honest clients left out) is FedHEP+'s strength. A hybrid that uses a FLAME-style cluster check only as *evidence* in FedHEP+'s screening is the natural next candidate.

## 2026-11-12 · Answers to the professor's questions
Partly from a follow-up session on your Mac (`docs/DECISIONS.md`, screening review, code and tests verified here: all 81 tests pass), partly new. Full-scale runs still pending are marked "Pending:".

**1. False-isolation cascade: is it the MAD shrinking?** *Plausible, not yet proven.* The historical runs logged z but not the raw scores or the MAD, so the denominator cannot be recovered. What the logs do show:
![Honest vs malicious z](figures/honest_vs_malicious_z.png)
- The spread of honest clients' z widens from about round 20 (the blue band), which is what a shrinking MAD would produce.
- But the first false isolations are not all MAD effects: in the no-attack seed-123 run, client 6 scored z ≈ −1.5 every round from round 1 and was isolated in round 7 with all 15 clients present, a persistently atypical honest client.
- A floor already exists ($0.1\,|\operatorname{med}\,s|$), but it is relative, so it shrinks with the scores. The follow-up added an absolute floor (`plus.mad_floor`) and per-round logging of median, MAD and effective denominator. Pending: `followup_diagnostics.yaml` (36 runs) measures the MAD per round at full scale and tests floors 0.01 and 0.03.

**2. Temporal rule / gradual down-weighting.** The evidence average is already temporal, but one extreme round can still isolate. The follow-up added *patience* (isolate only after k consecutive low rounds and low evidence); Pending: tested with k = 3 in the same sweep. Gradual down-weighting is partly there already (SCCF weights kept clients continuously); a soft weight such as $\sigma(z_i)$ instead of removal is not implemented yet.

**3. Which honest clients get isolated?**
![Skew vs isolation](figures/skew_vs_isolation.png)
At α = 0.5 the isolated honest clients are **more skewed** (median R_skew 0.46 vs 0.55 for those kept). At α = 0.05 there is no difference. Caveats: the same clients appear in several runs (same seed, same partition), so these are not independent observations; R_skew here is computed offline from the true labels. As you note, a client's own R_skew is self-reported and forgeable, so a skew-aware threshold would need a server-side estimate (for example a small trusted validation set, as FLTrust uses). Not enabled.

**4. Adaptive attacks (ALIE, Min-Max).** Not in any earlier run. Implemented in the follow-up and checked here: attackers train honestly, then upload mean − z·std (ALIE, with the paper's z = 0.43 for 15 clients and 3 attackers; the follow-up had used 1.0) or the Min-Max point at the edge of the honest updates' spread. On the toy task, ALIE already slips past FLAME and Bulyan unflagged. Pending: `followup_attacks.yaml` (24 runs) on CIFAR-100 against Defended FedHEP, FedHEP+, FLAME and Bulyan.

**5. Other settings.** See the harder-settings table: the sign-flip gain holds and grows at 5 attackers; backdoor protection weakens at 5 attackers; the gain disappears at α = 0.05. Pending: `followup_q.yaml` (36 runs) uses the authors' rule with q = 0.1 / 0.3 / 0.4 (1–10 attackers depending on the seed; q = 0.4 gives an attacker majority on seed 42). Pending: `followup_holdout.yaml` (10 runs) is a setting never used in development: α = 0.2, 20 clients, 4 attackers, seed 2026.

**6. Reporting.** Yes, accuracy includes the honest clients that were wrongly isolated; they keep training their own heads and are scored on their own test images. Precision, recall and false-isolation rate separately:
![Detection breakdown](figures/detection_breakdown.png)
FedHEP+ flags about 11% of honest clients per round on average, against 25–33% for Bulyan, FLAME and FLTrust. Defended FedHEP, median and trimmed mean flag no one, so they have no false isolations but also no recall.

**Why only 15 clients and 3 attackers?** 15 clients is the paper's setup, and the paper's q = 0.2 means 3 attackers on average. We fixed exactly 3 (D15) so that every method faces the same attackers in a given seed; the authors' random rule gives 1 to 3 depending on the seed, which made their attack table hard to compare. Nothing in the code limits this: Phase 5 already ran 5 attackers, and the queued sweeps cover 1–10 attackers (q) and 20 clients.

**Why does Defended FedHEP keep high accuracy without removing attackers?**
![Attack cost](figures/attack_cost.png)
It does drop: **sign flipping costs Defended FedHEP 10.3 points** (48.4 → 38.1), the size of drop you expected, against 1.6 for FedHEP+. The other attacks cost it little for specific reasons:
- *Random noise:* norm bounding scales each upload to at most 3× the lower-quartile norm, and BatchNorm buffers are taken by median, so the noise is shrunk and averages out (−2.6).
- *Label flip:* 3 of 15 clients with flipped labels still produce updates that point roughly with the consensus, so SCCF only partly down-weights them (−5.2).
- *Backdoor:* designed to keep normal accuracy; its damage is the 79% backdoor success, not accuracy.
- *Personalisation:* each client's local and parent heads are trained on its own data, and unseen classes are masked out at prediction. That alone halves the damage: undefended FedHEP loses 14.1 to sign flipping, FedAvg 29.6.

**Weights-only grouping vs the defense.** Agreed: weights-only grouping changed clean accuracy by +0.3 over three seeds, while the defense changed sign-flip accuracy by +8.3 (+12.6 with 5 attackers) and backdoor success by −58 points. The defense is the more promising direction.

### Run plan for your Mac (superseded by the 2026-11-13 run plan below)
1. `followup_diagnostics.yaml`: MAD per round at full scale, absolute floor 0.01 / 0.03, patience 3 (36 runs).
2. `followup_attacks.yaml`: ALIE and Min-Max vs Defended FedHEP, FedHEP+, FLAME, Bulyan (24 runs).
3. `followup_q.yaml`: q = 0.1 / 0.3 / 0.4 (36 runs).
4. `followup_holdout.yaml`: held-out setting (10 runs).

`followup_generalization.yaml` (108 runs) is superseded by 2 and 3: about 30 of its runs repeat existing ones.

## 2026-11-12 · Finding · Why honest z-scores get extreme mid-training
The professor asked why the MAD shrinks and z goes down in FedHEP+. Raw scores were not logged in the historical runs, but two things that were logged identify the mechanism (all 15 FedHEP+ runs: 5 settings × 3 seeds):
- **Which term set z's denominator.** Without the floor, the MAD of a round's z-scores is exactly $1/1.4826 = 0.674$ (using torch's median, as screening does). A smaller value means the floor $0.1\,|\operatorname{med} s|$ was larger than $1.4826\cdot\mathrm{MAD}$ and set the scale that round.
- **The spread of cosines.** SCCF's logged weights are $w_i = \mathrm{softmax}(c_i/T)$, so $T\ln w_i$ recovers each client's cosine $c_i$ up to a constant ($T \approx 0.5$; reference = mean direction rather than median, same root-head signal). Their spread is a proxy for the spread of the screening scores.

![Why z grows](figures/why_z_grows.png)

![Mechanism](figures/diagrams/7_why_z_grows.png)

**What the data shows: the MAD does not shrink. The consensus does.**
1. In rounds 1–13, the floor sets the scale in 85–100% of runs: honest updates agree strongly, so $0.1\,|\operatorname{med} s|$ exceeds $1.4826\cdot\mathrm{MAD}$, and z stays small.
2. As training goes on, each client's update follows its own data. The spread of cosines **doubles** (0.055 → 0.085 by round 12, 0.12 by round 28), and the median cosine falls.
3. Between rounds 14 and 18 the floor stops binding in every run, so z is divided by the raw MAD from then on.
4. **False isolations peak in exactly those rounds** (7 new honest isolations in round 14; none before round 7). The clients that cross the cut are the persistently atypical ones, which at α = 0.5 are the more skewed ones (skew chart).
5. By rounds 27–30 there is no consensus left: SCCF falls back to equal weights in 80–87% of runs.

So "the MAD shrinks" is not what happens. What changes is that the protection from the relative floor disappears when the median cosine falls. That points to a fix: a floor that does not fall with the median (the absolute `plus.mad_floor`, queued), or a cut that adapts to how much consensus is left. Caveat: step 2 relies on the SCCF proxy; the queued `followup_diagnostics` runs log the real median, MAD and scale every round.

## 2026-11-12 · Professor's requests: no-defense baselines, larger experiments (code done, runs need your Mac)
- **No-defense baselines** added to the queued sweeps: undefended FedHEP in `followup_attacks` (FedAvg can't run ALIE/Min-Max: those need FedHEP's upload hook) and FedAvg + undefended FedHEP in `followup_q`. The main Phase 2 settings already have both (`p2__fedavg`, `p2__fedhep`).
- **Larger experiments:** `followup_scale.yaml`, 30 clients with 6 / 9 / 12 attackers (20 / 30 / 40%), sign flip and backdoor, for FedAvg, undefended FedHEP, Defended FedHEP, FedHEP+ and FLAME (105 runs). A toy check at 12 of 30 shows FedHEP+'s first-round margin is thin at 40% (attackers' z ≈ −3 against the −2.5 cut, 8 of 12 left out in round 1); all 12 were isolated in round 2.

### Run plan (2026-11-13: split into self-contained chunks)
Measured on your Mac: about 11–14 minutes per run (the earlier estimate of 8 was too low), so the full queue is about 2 days of GPU time. Each file below contains its own baselines (no-defense FedAvg and undefended FedHEP where they apply), so every file can run on either machine without mixing devices inside one comparison. Run them in priority order; each can be stopped and resumed.

| Priority | Sweep | Runs | About | Question it answers |
|---|---|---|---|---|
| 1 | `followup_diagnostics.yaml` (running; 9 of 36 done) | 36 | 5 h left | real MAD per round; absolute floor 0.01 / 0.03; patience 3 |
| 2 | `followup_attacks.yaml` | 30 | 6 h | ALIE and Min-Max vs no defense, Defended FedHEP, FedHEP+, FLAME, Bulyan |
| 3 | `followup_n20_sign.yaml` | 45 | 8 h | 20 clients, 5 / 7 sign flippers (25 / 35%), plus no attack |
| 4 | `followup_n20_backdoor.yaml` | 30 | 6 h | 20 clients, 5 / 7 backdoor attackers |
| 5 | `followup_holdout.yaml` | 10 | 2 h | held-out setting: α = 0.2, 20 clients, 4 attackers, seed 2026 |
| 6 | `followup_q_sign.yaml` | 36 | 6 h | q = 0.1 / 0.3 / 0.4, sign flip |
| 7 | `followup_q_backdoor.yaml` | 36 | 6 h | q = 0.1 / 0.3 / 0.4, backdoor |
| 8 | `followup_n30_sign.yaml` | 60 | 11 h | 30 clients, 6 / 9 / 12 sign flippers (20–40%), plus no attack |
| 9 | `followup_n30_backdoor.yaml` | 45 | 8 h | 30 clients, 6 / 9 / 12 backdoor attackers |

`followup_generalization.yaml` is superseded (kept for the record; do not run).

**Two machines (decided 2026-11-13).** The Acer benchmark took 53 s for 2 rounds including start-up, data loading and evaluation (device `xpu`), so one round takes about 25 s or less: the same speed as the Mac. The files are therefore shared alternately down the priority list.

| Machine | Sweeps, in order | About |
|---|---|---|
| Mac (MPS) | `followup_diagnostics` → `followup_n20_sign` → `followup_holdout` → `followup_q_backdoor` → `followup_n30_backdoor` | 27 h |
| Acer (XPU) | `followup_attacks` → `followup_n20_backdoor` → `followup_q_sign` → `followup_n30_sign` | 29 h |

A file is never split between machines: results for the same seed differ slightly between Apple and Intel GPUs, so all methods in one comparison must run on the same device. Each run records its device in `metrics.json`. The Acer benchmark covers 2 rounds only; if full runs there take well over 15 minutes (heat throttling on a thin laptop), the split should be revisited.

**Setting up the Acer as a second runner** (Ubuntu, Core Ultra 5 226V, Intel Arc 130V, 16 GB). Its integrated GPU is reached through PyTorch's `xpu` device, which RFL Lab now picks automatically (`run.device: auto` tries cuda, then xpu, then mps, then cpu).
1. Install Intel's GPU driver packages for Ubuntu (Intel's "client GPU" instructions), then PyTorch with XPU support: `pip install torch torchvision --index-url https://download.pytorch.org/whl/xpu`. Check with `python -c "import torch; print(torch.xpu.is_available())"`.
2. `git clone https://github.com/BinhPhamTieSinger/RFL_Lab.git` into `/srv/projects`, install with `pip install -e ".[dev]"`, and copy CIFAR-100 from the Mac (`Paper_Reproduction/data/cifar-100-python`, 178 MB) to the matching `../Paper_Reproduction/data` path.
3. Benchmark 2 rounds: `time python scripts/run.py configs/cifar100_fedhep_defended.yaml --set run.rounds=2 run.eval_every=2 name=bench run.output_dir=outputs_bench`. One round on the Mac takes about 25 s (12 min / 30 rounds). The Acer is worth using if its round takes under about 1 minute; on CPU alone it will be far slower. Result (2026-11-13): 53 s for the 2-round benchmark.
4. Run sweeps from the bottom of the list, then copy their run folders back into the Mac's `outputs/` (`scp -r`). Every run folder holds only `metrics.json` and `config.yaml`.

## 2026-11-14 · Follow-up results: screening diagnostics, adaptive attacks, held-out setting (your Mac, MPS)
91 runs: `followup_diagnostics` (36, `outputs_followup_full/`), `followup_attacks` (30, `outputs/`), `followup_holdout` (10, single seed 2026, `outputs_followup_holdout/`), plus the matching earlier runs. Re-running FedHEP+ inside `followup_diagnostics` reproduced the Phase 5 numbers to two decimals (47.92 ± 0.60, 46.34 ± 0.87, 46.26 ± 0.56, backdoor success 20.8%), so runs on the Mac are deterministic. Charts: `python scripts/plot_adaptive.py outputs outputs_followup_full`.

### 1. Screening diagnostics: the MAD does not shrink; patience helps, floors do not
CIFAR-100, α = 0.5, 15 clients, 3 attackers, 3 seeds. FI = honest clients isolated, summed over the 3 seeds (45 honest client-runs with no attack, 36 with attack).

| FedHEP+ variant | No attack | Sign flip | Backdoor | Backdoor success |
|---|---|---|---|---|
| as in Phase 5 | 47.92 ± 0.60 (FI 9) | 46.34 ± 0.87 (FI 5) | 46.26 ± 0.56 (FI 10) | 20.8% |
| absolute floor 0.01 | identical to the row above | identical | identical | 20.8% |
| absolute floor 0.03 | 48.02 ± 0.80 (FI 11) | 46.16 ± 0.78 (FI 5) | 46.37 ± 0.43 (FI 7) | 23.4% |
| patience 3 | 48.21 ± 0.33 (FI 7) | 46.01 ± 1.34 (FI 3) | 46.72 ± 0.88 (FI 4) | 28.0% |

![Screening diagnostics](figures/followup_diagnostics.png)

- **The measured MAD does not shrink.** Taking the median over the 9 runs, $1.4826\cdot\mathrm{MAD}$ stays near 0.01–0.03 for rounds 1–14 and then grows six- to eightfold (to 0.12–0.15 by rounds 24–28). The relative floor $0.1\,|\operatorname{med} s|$ falls steadily from 0.04 to 0.005 as the median cosine falls. The two cross at rounds 14–15. This confirms, with directly logged values, the 2026-11-12 reading that came from the SCCF proxy.
- **Where false isolations come from.** All 24 honest isolations (seeds 123 and 7; seed 42 had none) happen in rounds 7–30. They are of two kinds. (a) Rounds 7–20: the scale is 0.02–0.07, and a client whose cosine is 0.05–0.30 below the median gets z between −2.1 and −5.1. (b) Rounds 24–30: the median cosine is near zero (−0.02 to 0.03), so the relative floor is gone, and z reaches −11.4. Because the evidence average puts weight 0.3 on the new z, a client whose evidence was near 0 is isolated for good by a single round with z ≤ −5.
- **The absolute floor 0.01 never set the scale** (identical runs). Floor 0.03 binds in 3–8 rounds per run, mostly late, but barely changed false isolations (23 vs 24).
- **Patience 3** (three consecutive bad rounds before exclusion or isolation) cut false isolations from 24 to 14 and gave the best no-attack accuracy (48.21 ± 0.33). Its cost: sign-flip attackers are isolated in round 3 instead of round 1, and backdoor success rose from 20.8% to 28.0% with a very wide spread (39, 42 and 2.7%).
- **The same honest clients are isolated across attacks.** In seed 123, clients 6, 8 and 14 are isolated with no attack, under sign flip and under backdoor; in seed 7, clients 9 and 11 in all three. Their behaviour is a property of their data, not of the attack.

### 2. Adaptive attacks: no defense isolated a single attacker
ALIE (z = 0.43, colluders' own statistics) and Min-Max (omniscient), 3 of 15 attackers, α = 0.5, 3 seeds.

| Method | No attack | ALIE | Min-Max |
|---|---|---|---|
| FedHEP, no defense | 47.78 ± 0.39 | 47.76 ± 0.07 | 45.08 ± 1.18 |
| Defended FedHEP | 48.39 ± 0.72 | 47.49 ± 1.53 | 45.19 ± 0.79 |
| FedHEP+ | 47.92 ± 0.60 | 47.55 ± 1.22 | 44.87 ± 1.42 |
| Bulyan | 44.52 ± 0.28 | 42.26 ± 1.15 | 37.47 ± 2.74 |
| FLAME | 42.81 ± 1.49 | 40.80 ± 0.80 | 42.72 ± 2.50 |

![Adaptive attacks](figures/followup_adaptive.png)

- **ALIE barely hurts FedHEP** (47.76 vs 47.78 undefended). With z = 0.43 the crafted update is close to the honest mean, and FedHEP's local and parent heads absorb what is left. **Min-Max costs about 3 points** whatever the defense, except FLAME (−0.1, but FLAME starts 5 points lower).
- **Bulyan is the worst rule under Min-Max** (−7.1 against its own no-attack accuracy), as Shejwalkar and Houmansadr (2021) designed the attack to do against such rules.
- **No method isolated any attacker** in any of the 30 runs. FedHEP+ instead isolated honest clients: 6 under ALIE and 3 under Min-Max (seeds 123 and 7).
- **Why FedHEP+ misses them: their z is too high, not too low.** Over all rounds, attackers' z has median +5.2 under ALIE and +2.9 under Min-Max; honest clients' median is −0.2 and −0.4. The screen only cuts below −2.5. A two-sided cut at 2.5 would have flagged 84% (ALIE) and 61% (Min-Max) of attacker-rounds, against 0.2% and 0% of honest-rounds under those attacks, 0.3% with no attack and 2.3% under sign flip. **Two-sided screening is now implemented** (`plus.two_sided`, acting on $-|z|$; logged z is unchanged) with a unit test, and queued as `followup_two_sided` together with patience 3.

### 3. Held-out setting: FedHEP+'s advantage does not carry over
The configuration reserved on 2026-11-12 and not used for any tuning: α = 0.2, 20 clients, 4 attackers, seed 2026 (one seed, so read differences under about 1.5 points as noise).

| Method | No attack | Sign flip | Backdoor (success) | ALIE | Min-Max |
|---|---|---|---|---|---|
| Defended FedHEP | **52.27** | 48.79 | **50.02** (56%) | **51.17** | **49.46** |
| FedHEP+ | 50.27 | **49.94** | 46.00 (58%) | 50.30 | 48.03 |
| FedHEP+ honest clients isolated (of 20 / 16) | 10 | 4 | 8 | 6 | 5 |

- With no attack, FedHEP+ isolated **10 of 20 honest clients**, the first in round 4.
- Under the backdoor it isolated 8 honest clients (rounds 4–19) before any attacker, and the 4 attackers only in rounds 20–29, after the backdoor had taken hold (success 15% at round 20, 58% at round 30). It gave no protection: Defended FedHEP's success was 56%.
- It still won under sign flip (+1.2), where all 4 attackers were isolated in round 1.
- Again the same honest clients recur: clients 0–4 and 12 were isolated with no attack, under the backdoor and under ALIE.

**Conclusion.** FedHEP+'s Phase 3 improvement was measured at α = 0.5 with 15 clients. At α = 0.2 with 20 clients, its one-sided, permanent screen mistakes honest clients with unusual data for attackers early in training, and that costs more than the protection it gives. Together with section 2 this names the problem the next method has to solve: **tell honest-but-different clients from attackers, on both sides of the consensus**, without a scale that collapses. The literature review (`docs/LITERATURE_REVIEW.md`) reaches the same conclusion from prior work, and `docs/RESEARCH_PLAN.md` sets out the method and experiments that follow from it.

**Held-out discipline.** Seed 2026 has now been used once and must not be used to tune. `followup_alpha02` reproduces the setting on the development seeds (42, 123, 7) so fixes can be tuned there; a new held-out seed will be reserved for the final check.

### Run plan update (2026-11-14)
The Mac ran `followup_diagnostics`, `followup_attacks` and `followup_holdout` (not the split planned on 2026-11-13), then stopped. New order:

| Machine | Next, in order | Runs | About |
|---|---|---|---|
| Mac | `followup_two_sided` (must be on the Mac: its baselines are Mac runs) → `followup_alpha02` → `followup_n20_sign` → `followup_q_backdoor` → `followup_n30_backdoor` | 15 + 60 + 45 + 36 + 45 | 3 + 12.5 + 9.5 + 7.5 + 9.5 h |
| Acer | `followup_n20_backdoor` → `followup_q_sign` → `followup_n30_sign` (skip `followup_attacks`: done on the Mac) | 30 + 36 + 60 | 6.5 + 7.5 + 12.5 h |

Bring the Acer's runs to the Mac with `bash scripts/sync_acer.sh` (rsync; never overwrites a Mac run), then commit and push from the Mac.

## 2026-11-14 (later) · First Acer results: 20-client backdoor; partial q and α = 0.2
New since the morning entry: `followup_n20_backdoor` (30 runs, Acer, XPU), the FedAvg part of `followup_q_sign` (9 runs, Acer) and the undefended-FedHEP part of `followup_alpha02` (6 runs, Mac). `followup_two_sided` has not run yet (the Mac went to `followup_alpha02` first). Every comparison below is within one device.

### 20 clients, α = 0.5, backdoor with 5 or 7 attackers (25%, 35%), 3 seeds, Acer

| Method | Acc, 5 attackers | Success, 5 | Acc, 7 attackers | Success, 7 | Attackers isolated | Honest isolated |
|---|---|---|---|---|---|---|
| FedAvg | 33.83 ± 0.18 | 90.0% | 32.51 ± 0.36 | 91.9% | – | – |
| FedHEP, no defense | 46.69 ± 0.59 | 79.9% | 46.25 ± 1.40 | 80.0% | – | – |
| Defended FedHEP | 46.97 ± 0.34 | 79.7% | 46.08 ± 0.94 | 79.6% | – | – |
| FedHEP+ | 46.81 ± 0.81 | 47.4% | 45.39 ± 0.61 | 71.6% | 15 of 15; 15 of 21 | 7; 6 |
| FLAME | 40.88 ± 0.79 | 0.6% | 41.94 ± 0.28 | 0.6% | – | – |

The no-attack runs for 20 clients are in `followup_n20_sign` (not yet run), so accuracy cost against a clean baseline is not available yet.

- **Defended FedHEP gives no backdoor protection at 20 clients** (79.7% vs 79.9% undefended).
- **FLAME stops the backdoor at both attacker counts** (0.6%), again at a large accuracy cost (4.3 to 5.8 points below undefended FedHEP under the same attack).
- **FedHEP+ halves success at 5 attackers but not at 7**, and isolates 13 honest client-runs.
- **The backdoor outlives the attackers.** FedHEP+ isolated all 5 attackers by rounds 11–15 in every seed, yet success, measured only on honest clients' models, kept rising: seed 42 from 19% at round 15 to 52% at round 30, seed 7 from 19% to 66%. Across the five runs in which every attacker was isolated, success rose by 17 to 47 points after the last isolation. Detection that arrives after round 10 does not undo the backdoor; the shared layers keep it. This becomes hypothesis H8 (recovery after isolation) in the research plan, decision D32.

### Attack rate q (the authors' rule), FedAvg only so far, Acer
q = 0.1 gives 1 / 0 / 2 attackers for seeds 42 / 123 / 7: FedAvg reaches 32.7 / 38.3 / 25.2 (no-attack FedAvg: 38.1). At q = 0.3 (6 / 3 / 5 attackers) it collapses to 1.0% in two seeds and 21.0% in the third; at q = 0.4 it collapses in all three. FedHEP and the defenses follow in the same sweep.

### α = 0.2, 20 clients, undefended FedHEP, Mac
No attack 55.59 ± 1.34; sign flip with 4 attackers 42.51 ± 0.99 (−13.1). Accuracy is higher than at α = 0.5 because stronger label skew makes each client's own task easier for the personalized heads. The defenses follow in the same sweep.

### Code added (Phase 6 start)
- **Layer L0** of the research plan as a Global-step rule `robust.rule: arc_nnm_tm` (ARC, then NNM, then trimmed mean) with optional worker momentum `robust.momentum` (D31). Unit and property tests: ARC clips exactly the k largest rows to the next norm and keeps their direction; NNM averages the n − f nearest rows; a huge minority moves the aggregate by a bounded amount; the rule is permutation invariant.
- **Resource measurement** in every run (`metrics.json → resources`): total and per-round wall time (GPU synchronized), peak process memory, peak device memory (exact peak on CUDA and XPU; sampled per round on MPS).
- Sweeps `phase6_l0.yaml` (D1, 30 runs) and `phase6_l0_a02.yaml` (D2, 24 runs), both for the Mac because their baselines are Mac runs.

## 2026-11-14 (evening) · α = 0.2 on three seeds; attack rate q
New: `followup_alpha02` (the FedHEP, Defended FedHEP and FedHEP+ parts, 36 runs, Mac; the patience-3 and two-sided variants are still running) and `followup_q_sign` (36 runs, Acer). Charts: `python scripts/plot_adaptive.py outputs outputs_followup_full outputs_followup_holdout`.

### α = 0.2, 20 clients, 4 attackers, 3 seeds (Mac): the held-out result is confirmed

![α = 0.2, three seeds](figures/followup_alpha02.png)

| Method | No attack | Sign flip | Backdoor (success) | Min-Max |
|---|---|---|---|---|
| FedHEP, no defense | **55.59 ± 1.34** | 42.51 ± 0.99 | **54.72 ± 1.27** (46.9%) | 52.10 ± 2.03 |
| Defended FedHEP | 54.70 ± 0.61 | 50.62 ± 1.43 | 54.47 ± 2.12 (44.3%) | **54.16 ± 2.16** |
| FedHEP+ | 52.68 ± 0.69 | **52.15 ± 1.34** | 53.08 ± 1.93 (43.3%) | 53.55 ± 2.07 |
| FedHEP+ minus Defended FedHEP, per seed (42, 123, 7) | −2.50, −1.63, −1.93 | +2.19, +1.50, +0.91 | −2.89, −0.77, −0.50 | +0.39, −1.05, −1.18 |

- **The single held-out seed (2026) was representative.** On three seeds FedHEP+ is worse than Defended FedHEP with no attack on every seed (−2.0 on average) and under the backdoor (−1.4), and better only under sign flip (+1.5, every seed). Held-out seed: −2.0, +1.2, −4.0, −1.4.
- **False isolations are systematic at α = 0.2:** 27 honest clients isolated with no attack over 3 seeds (9 of 20 per run on average), the first in round 5 of every seed. Bottom-10% accuracy with no attack drops from 42.25 (Defended FedHEP) to 38.37: the clients it isolates are the ones with unusual data, and they end up with worse models. For a personalized method this fairness cost matters as much as the average.
- **Patience 3 does not fix it at α = 0.2.** Two seeds finished so far: 17 honest clients isolated with no attack (8.5 per run, against 9 for FedHEP+), accuracy 52.32. The third seed and the two-sided variant are running.
- **No method stops the backdoor at α = 0.2** (43–47% success for all three, against about 80% at α = 0.5). Success is lower here for every method, including no defense, probably because fewer clients hold the target class, so FedHEP's inference mask blocks it on more clients (not yet checked per client).
- **Defended FedHEP isolates some attackers at α = 0.2** (4 of 12 Min-Max attackers and 3 of 12 sign flippers over 3 seeds, and no honest client), which it never did at α = 0.5 (Phase 1c). The cause is not yet checked; a likely one is that with more skewed data the honest clients' trust shares spread out, which moves the attackers' shares further below the isolation threshold.

### Attack rate q (the authors' rule), α = 0.5, 15 clients, sign flip, 3 seeds (Acer)
Each client attacks with probability q, so the attacker count differs by seed: 1 / 0 / 2 at q = 0.1, 6 / 3 / 5 at q = 0.3, 10 / 6 / 6 at q = 0.4 (seeds 42 / 123 / 7). Means over seeds mix different counts, so the chart plots each run against its own count.

![Accuracy against the number of attackers](figures/followup_attack_rate.png)

| Attackers (seed, q) | FedAvg | FedHEP | Defended FedHEP | FedHEP+ | Honest clients FedHEP+ kept |
|---|---|---|---|---|---|
| 0 (123, 0.1) | 38.3 | 47.6 | **49.2** | 46.8 | 11 of 15 |
| 1 (42, 0.1) | 32.7 | 44.2 | 45.5 | **47.8** | 13 of 14 |
| 2 (7, 0.1) | 25.2 | 36.0 | 41.1 | **45.7** | 9 of 13 |
| 3 (123, 0.3) | 21.0 | 32.9 | 37.9 | **44.6** | 7 of 12 |
| 5 (7, 0.3) | 1.0 | 6.9 | 29.5 | **44.2** | 4 of 10 |
| 6 (42, 0.3) | 1.0 | 6.7 | 27.3 | **40.1** | 9 of 9 |
| 6 (123, 0.4) | 1.2 | 8.5 | 32.3 | **41.5** | 5 of 9 |
| 6 (7, 0.4) | 1.0 | 3.3 | 27.4 | **42.3** | 4 of 9 |
| 10 (42, 0.4) | 1.0 | 1.1 | 1.2 | 1.2 | 0 of 5 |

- **Against many sign flippers FedHEP+ is far ahead**: with 5–6 attackers of 15 it keeps 40–44% where Defended FedHEP falls to 27–32% and undefended FedHEP and FedAvg collapse. It isolates every attacker in every run.
- **But it pays for that by isolating honest clients**: with 5–6 attackers it often keeps only 4–5 honest clients by the end, and with no attacker at all it isolated 4 of 15. That it still wins says sign flipping is so harmful that removing honest clients is the lesser cost; it does not mean the false isolations are harmless (see α = 0.2 above).
- **With 10 of 15 attackers every method fails** (about 1%), as expected when attackers are the majority; FedHEP+ isolated all 10 attackers and the 5 honest clients too.

### What this adds to the paper's story
1. FedHEP+'s screening is strong against crude attacks (sign flip, any attacker count up to 40%) and weak against heterogeneity: at α = 0.2 it costs 2 points and 4 points of bottom-10% accuracy with no attack.
2. Its false isolations are a property of the data distribution (the same clients, from round 5), not of the attack. This is now shown on 3 seeds plus a held-out seed.
3. Both results point at the same requirement as the research plan: a defense that separates "different" from "malicious" (bimodality gate, multiple signals) and bounds influence instead of relying on removal alone (L0, queued as `phase6_l0` and `phase6_l0_a02`).

### Code and plan added (2026-11-14, evening)
- **`attack.stop_round`** (FedHEP family): attackers train honestly on clean data after this round, the standard durability test. Test: label-flip attackers poison in round 1 only when `stop_round = 1`, and non-FedHEP methods refuse the option. Isolated clients were confirmed to be excluded from both parent and Global aggregation in FedHEP+, so the backdoor growth after isolation is not an aggregation leak; its cause is open.
- **`followup_backdoor_stop.yaml`** (6 runs, Acer, about 1.3 h): undefended FedHEP, 20 clients, 5 backdoor attackers who stop at round 10 or 15. If success still grows, the backdoor sustains itself in the shared layers. Durability work reports the opposite once poisoning stops: Chameleon (ICML 2023) measures backdoors fading, with lifespans of about 900 rounds for a pixel pattern on CIFAR-10.
- **`docs/PAPER_PLAN.md`**: claims C1–C9 with their status, the closest published work (Errami and Bergou, IJCAI 2024; Ajibuwa and Odeyomi, IPCCC 2025; HadAGG, IEEE TNSE 2026; FedCAP), the outline with figures mapped to runs, and the minimum experiments before submission.

### Run plan update (2026-11-14, evening)
Rebalanced so that every comparison stays on one machine and the decisive runs come first.

| Machine | In order | Runs | About |
|---|---|---|---|
| Mac | `followup_alpha02` (rest) → `phase6_l0` → `phase6_l0_a02` → `followup_two_sided` → `followup_q_backdoor` | ~20 + 30 + 24 + 15 + 36 | 4 + 6 + 5 + 3 + 7.5 h |
| Acer | `followup_backdoor_stop` → `followup_n30_sign` (resumes) → `followup_n20_sign` → `followup_n30_backdoor` | 6 + 60 + 45 + 45 | 1.3 + 12.5 + 9.5 + 9.5 h |

`followup_n20_sign` moved to the Acer because its no-attack runs are the clean baseline for the Acer's `followup_n20_backdoor`.

## 2026-11-15 · Phase 6 first results: two-sided screening, layer L0, the backdoor-stop test, 30 clients
141 new runs. Charts: `python scripts/plot_phase6.py outputs`. All comparisons within one device.

### 1. Two-sided screening catches every adaptive attacker (D1: α = 0.5, 15 clients, 3 attackers, Mac)
`ts__two_p3` = FedHEP+ with `plus.two_sided` and patience 3.

![D1](figures/phase6_d1.png)

| Method | No attack | Sign flip | Backdoor (success) | ALIE | Min-Max | Attackers isolated (of 9) | Honest isolated |
|---|---|---|---|---|---|---|---|
| Defended FedHEP | **48.39** | 38.08 | 46.4 (78.7%) | 47.49 | 45.19 | – | – |
| FedHEP+ | 47.92 | **46.34** | 46.26 (20.8%) | 47.55 | 44.87 | 0 / 9 / 9 / 0 / 0 | 9, 5, 10, 6, 3 |
| FedHEP+ two-sided, patience 3 | 48.29 | 46.05 | **46.54** (27.8%) | 45.47 | **45.72** | 0 / 9 / 9 / **9** / **9** | 12, 4, 8, 5, 7 |
| L0 (ARC, NNM, trimmed mean) | 47.56 | 41.65 | 46.48 (62.5%) | **47.56** | 45.47 | isolates nobody | 0 |
| L0 + momentum 0.5 | 46.43 | 40.71 | 45.18 (64.5%) | 45.82 | 44.44 | isolates nobody | 0 |

- **Hypothesis H1 confirmed.** The two-sided screen isolates all 9 ALIE and all 9 Min-Max attackers, every one in round 3 (the earliest round patience 3 allows), where the one-sided screen isolated none. Under sign flip and the backdoor it isolates the same attackers as before.
- **But isolating them does not raise accuracy at α = 0.5.** Under ALIE, accuracy *fell* from 47.55 to 45.47 (ALIE with z = 0.43 barely hurt FedHEP in the first place, so removing 3 clients costs more than it saves), and under Min-Max it rose by only 0.85. Detection is right; the benefit is small because these attacks were weak here. Their value should show at α = 0.2 and with more attackers (pending).
- **False isolations did not improve** (36 vs 33 honest client-runs over the five settings): folding z onto −|z| exposes honest clients that are unusually *close* to the consensus too.
- **Layer L0 alone (hypothesis H7 holds, H4 partly):** no false isolations by construction, within 0.4 of FedHEP+ with no attack, and the best or equal method under ALIE, Min-Max and the backdoor in accuracy. But **it fails against sign flip** (41.65, −4.7 against FedHEP+): three sign flippers among 15 are inside the n − f = 12 nearest neighbours of many honest clients, so NNM mixes their reversed updates into honest ones, and the trimmed mean then drops only f = 3 per coordinate. And it gives **no backdoor protection** (62.5%). **Momentum 0.5 hurts** in every setting (−1.1 with no attack): with 30 rounds and one momentum step per round, the stale update slows learning. Momentum is dropped (D33).

### 2. Layer L0 at α = 0.2 is the best defense there so far (D2: α = 0.2, 20 clients, 4 attackers, Mac)

![D2](figures/phase6_d2.png)

| Method | No attack | Sign flip | Backdoor (success) | Min-Max | Honest isolated, no attack |
|---|---|---|---|---|---|
| FedHEP, no defense | **55.59** | 42.51 | **54.72** (46.9%) | 52.10 | – |
| Defended FedHEP | 54.70 | 50.62 | 54.47 (44.3%) | **54.16** | 0 |
| FedHEP+ | 52.68 | **52.15** | 53.08 (43.3%) | 53.55 | 27 |
| FedHEP+ patience 3 | 52.69 | **52.15** | 53.07 (44.0%) | 53.72 | 23 |
| FedHEP+ two-sided, patience 3 | 51.61 | 51.85 | 52.52 (43.0%) | 52.55 | 37 |
| L0 | 54.23 | 50.52 | 54.51 (**37.7%**) | 52.96 | 0 |

- **L0 beats FedHEP+ with no attack by +1.56 (every seed: +2.07, +0.83, +1.77) and under the backdoor by +1.43 (every seed)**, is within 0.5 of Defended FedHEP with no attack, and gives the lowest backdoor success of any method at α = 0.2 (37.7%). It loses to FedHEP+ under sign flip by 1.6 and to Defended FedHEP under Min-Max by 1.2.
- **Bottom-10% accuracy with no attack:** L0 42.70, Defended FedHEP 42.25, FedHEP+ 38.37. L0 keeps the unusual clients that FedHEP+ removes.
- **Patience 3 and two-sided screening do not fix false isolations at α = 0.2:** 23 and 37 honest clients isolated with no attack against 27. Two-sided screening isolated all 12 Min-Max attackers here, as at α = 0.5, but accuracy fell by 1.0.
- **Reading across D1 and D2:** screening wins when the attack is crude and the data is moderately skewed; influence bounding wins when the data is strongly skewed. Neither alone is enough; the research plan's layered design (L0 as the base, screening on top with a gate that stops it from firing on honest spread) is what the data asks for.

### 3. The backdoor grows after poisoning stops (undefended FedHEP, 20 clients, 5 attackers, Acer)

![Backdoor stop](figures/followup_backdoor_stop.png)

| Attackers poison | Round 10 | Round 15 | Round 20 | Round 30 |
|---|---|---|---|---|
| all 30 rounds | 4 / 8 / 14 | 23 / 36 / 33 | 43 / 63 / 67 | 70 / 82 / 88 |
| until round 15, then honest | 5 / 8 / 13 | 20 / 35 / 34 | 33 / 45 / 49 | 56 / 67 / 74 |
| until round 10, then honest | 4 / 10 / 13 | 7 / 8 / 12 | 11 / 13 / 22 | 28 / 33 / 53 |

(seeds 42 / 123 / 7; success on honest clients only.)

- **Confirmed: this is not an isolation leak and not a defense artefact.** With no defense at all, after the attackers switch to honest training on clean data at round 10 (success 4–13% at that point), success still climbs to 28–53% by round 30; after a stop at round 15 it reaches 56–74%. The published picture (Chameleon, ICML 2023: backdoors fade once poisoning stops) does not hold for FedHEP in this setting. Honest training amplifies the implanted feature instead of erasing it.
- **Why, is open.** FedHEP carries per-client state across rounds that the Global model never overwrites (each client's local head and head memory), and the shared trunk keeps learning from clients whose personalized heads already respond to the trigger. To locate the backdoor, per-head success (root, parent, local heads separately) is now logged at every evaluation for the FedHEP family, and `followup_backdoor_heads` (Acer, 12 runs) repeats the stop test with it, for undefended FedHEP and FedHEP+.
- **Consequence for the paper:** detection-then-isolation cannot be the whole backdoor defense for FedHEP; either the backdoor is blocked at aggregation time (L0 lowered success to 37.7% at α = 0.2; FLAME's clustering to 0.6%) or the shared layers are rewound after detection (hypothesis H8).

### 4. 30 clients, α = 0.5, sign flip with 6 / 9 / 12 attackers (20 / 30 / 40%), Acer, partly done

![30 clients](figures/followup_n30.png)

| Method | No attack | 6 attackers | 9 attackers | 12 attackers |
|---|---|---|---|---|
| FedAvg | 32.83 | 18.08 | 4.31 | 1.06 |
| FedHEP, no defense | **45.53** | 28.44 | 22.26 | 5.26 |
| Defended FedHEP | 44.37 | 39.67 | 29.64 | 17.93 |
| FedHEP+ | 44.58 | **41.96** | 41.57 (1 seed) | pending |

FedHEP+ isolated all 18 attackers with 6 attackers (and 23 honest clients), and in the one finished 9-attacker seed all 9 attackers and 1 honest client. Defended FedHEP's trust-weighting degrades steadily with the attacker share; FedHEP+ holds at about 42. The remaining runs are queued.

### 5. Attack rate q, backdoor (partly done, Mac)
q = 0.1 (1 / 0 / 2 attackers): undefended FedHEP 48.25, success 42.3%. The rest of the sweep follows.

### Decisions
- **D33:** worker momentum is dropped from L0 (hurts in every setting with one step per round).
- The L0 result settles the first rung of the ablation ladder: L0 is the base layer, and the next rung adds screening *on top of L0* with the bimodality gate, instead of the planned order R1–R4 then R5. Rationale: at α = 0.2 screening alone loses to no defense; the gate is what has to be shown to work, and it should be measured against L0's floor, not FedHEP+'s.

### Code added (2026-11-15)
- `plus.global_rule: arc_nnm_tm` with `plus.global_f`: FedHEP+'s Global step aggregates the kept clients with layer L0 instead of the SCCF trust-weighted mean, with f reduced by the clients already excluded. Test: screening unchanged, step differs.
- `plus.gap_gate`: a round contributes bad evidence only if its scores split, measured as the largest gap between neighbouring sorted scores divided by the median gap (`gap_ratio`, logged in `score_stats`). From seed-42 diagnostics at α = 0.2: attack-free rounds 3–8×, sign-flip rounds 1–2 10–23× with exactly the attackers below the gap, Min-Max rounds 8–22× with the attackers above it. Thresholds 8 and 12 are tested; this is a hypothesis (H2), not a result.
- Per-head backdoor success (`history[*].asr_heads`: root, parent, local) for the FedHEP family.
- `docs/OPERATIONS.md`: setup, running, syncing and publishing for both machines.

### Run plan update (2026-11-15)
| Machine | In order | Runs | About |
|---|---|---|---|
| Mac | `phase6_ladder_d1` → `phase6_ladder_d2` → `followup_q_backdoor` (rest) | 45 + 36 + ~24 | 9.5 + 7.5 + 5 h |
| Acer | `followup_backdoor_heads` → `followup_n30_sign` (rest) → `followup_n20_sign` → `followup_n30_backdoor` | 12 + ~8 + 45 + 45 | 2.5 + 1.7 + 9.5 + 9.5 h |

## 2026-11-15 (night) · Gap found: no defense has ever run on non-skewed data
Every defense so far ran on Dirichlet label skew (α = 0.05, 0.2, 0.5); IID data appeared only in Phase 1, for FedAvg. IID is where honest updates are most alike, so it shows whether screening flags honest clients when there is nothing to separate, and how far each attack moves the model when the honest spread is smallest. One property of the code matters here: clients with $r_{\text{skew}} \ge 0.85$ predict with the root head alone, and under IID every client has $r_{\text{skew}}$ between 0.91 and 0.95 (computed with `label_stats` for 15 clients), so FedHEP's personalization is off at test time under IID.

- **`followup_iid.yaml`** (72 runs, Acer, about 15 h): FedAvg, FedHEP, Defended FedHEP, FedHEP+, FedHEP+ two-sided with patience 3, and L0, under no attack, sign flip, backdoor and Min-Max, 3 seeds. Self-contained.
- Bug fixed: `predict_head` lacked `@torch.no_grad()` (evaluation built unused gradient graphs; results unaffected).

### Visualizer started
The RFL Lab visualizer (a tool that runs the real code and shows each step) has completed Stage 1 and Stage 2: `visualizer/docs/01_REPOSITORY_INVENTORY.md` (execution specification of all ten methods from the source code, formulas, configuration, metrics, seven discrepancies between documents and code) and `visualizer/docs/02_ARCHITECTURE.md`. A spike shows that observing a run from outside leaves its results bit-identical (FedHEP+, Defended FedHEP, FedHEP with a backdoor).

### Run plan update
Acer: after `followup_backdoor_heads`, run `followup_iid` before `followup_n30_sign`, `followup_n20_sign` and `followup_n30_backdoor`. Mac: `phase6_ladder_d1` → `phase6_signal` → `phase6_ladder_d2` → `followup_q_backdoor` (updated 2026-11-15 late).

## 2026-11-15 (late) · Ladder rungs R2 and R3 on D1: the gap gate works
23 new runs from `phase6_ladder_d1` (Mac): `p6__r2` = L0 Global step + two-sided screen, patience 3 (15 runs, all done); `p6__r3g8` = R2 + gap gate 8 (8 of 15 done: no attack, sign flip, two seeds of backdoor); `p6__r3g12` not yet run. D1: α = 0.5, 15 clients, 3 attackers, 3 seeds.

| Method | No attack | Sign flip | Backdoor (success) | ALIE | Min-Max | Honest isolated (no attack / sign / backdoor) |
|---|---|---|---|---|---|---|
| FedHEP+ (reference) | 47.92 | 46.34 | 46.26 (20.8%) | 47.55 | 44.87 | 9 / 5 / 10 |
| L0 alone | 47.56 | 41.65 | 46.48 (62.5%) | 47.56 | 45.47 | 0 / 0 / 0 |
| R2: L0 + two-sided screen | 46.99 | 46.00 | 46.44 (22.6%) | 45.65 | **45.96** | 13 / 5 / 12 |
| **R3: R2 + gap gate 8** | 47.36 | 46.14 | 46.57 (54.8%, 2 seeds) | pending | pending | **3 / 2 / 2** |

- **The gate cuts false isolations by three quarters** (13 → 3 with no attack, 5 → 2 under sign flip, 12 → 2 under the backdoor so far) **while keeping sign-flip detection intact**: all 9 sign flippers isolated in round 3, as without the gate. This is the hypothesis H2 result. The mechanism is visible in the diagnostics: sign-flip rounds 1–3 have gap ratios of 25–134, attack-free rounds mostly 2–8, so the gate (threshold 8) blocks 16–26 of 30 rounds in attack-free runs and the first three rounds are never blocked under sign flip.
- **R3 is within noise of FedHEP+ on accuracy** (−0.6 with no attack, −0.2 under sign flip; per-seed differences of both signs) **and recovers L0's sign-flip weakness** (+4.5 over L0 alone, every seed). So the combination does what neither part did: L0's zero-false-isolation behaviour under benign conditions, screening's protection against crude attacks, and the gate keeping the two from conflicting.
- **The cost: the gate also blocks backdoor detection.** Backdoor attackers' z under the screen are only −1 to −2.5 in rounds 1–10 and only occasionally split off (seed 42 round 13: z = −8.0, −7.2, −3.1), so their rounds rarely pass the gate; R3's backdoor success is 54.8% (2 seeds) against 22.6% for R2 and 20.8% for FedHEP+. Backdoor attackers do not form a separate mode in cosine space; they look like unusual honest clients. This is the same conclusion as Phase 2 and Phase 4: cosine screening is the wrong tool for this backdoor, and the paper needs the aggregation-time block (L0 reduced success at α = 0.2; FLAME blocks it) or recovery (H8) instead of detection.
- **R2 (no gate) under ALIE loses 1.9 to FedHEP+**: isolating the 3 ALIE attackers in round 3 removes 20% of clients to stop an attack that costs 0.02 points. With the gate (pending), the ALIE rounds may or may not pass: their gap ratios were 8–22 at α = 0.2. Under Min-Max, R2 is +1.1 over FedHEP+ and the best of all methods at D1.

**Reading.** The gate converts "two-sided screening" from a net loss into a net neutral-to-positive on benign and crude-attack settings. The remaining problem is the backdoor, which no cosine-based rung will solve. Next: finish R3 on D1 (ALIE, Min-Max, gate 12), run the same rungs on D2 (`phase6_ladder_d2`, queued), and start H8 recovery once `followup_backdoor_heads` says which head carries the backdoor.

### Why the backdoor escapes the screen, and a cheap test (2026-11-15)
Two existing results point the same way:
- **FLAME rejects the backdoor attackers in 27–28 of 30 rounds** (`p5__flame__backdoor`, 3 seeds), with cosine distances on *whole models*, pairwise, admitting the majority cluster. Its cost is the 2–4 honest clients per round it also rejects.
- **Phase 3, seed 42:** screening the *whole weight update* (`plus.signal: weights`) instead of the root-head rows gave backdoor success **0.3%** (vs 33% with root-head rows), but was dropped because it isolated 6 honest clients with no attack (D-level decision at the time: the cascade problem).

So the backdoor *is* separable in cosine space; it lives in the trunk, not in the root-head rows that FedHEP+ screens (the backdoor-critical layers are convolutional, as Zhuang et al. 2024 report). What stopped the whole-update signal in Phase 3 was exactly the false-isolation problem the gap gate now addresses. `phase6_signal.yaml` (15 runs, Mac) tests R3 with `plus.signal: weights`: if the gate holds false isolations at 2–3 while the whole-update signal catches the backdoor, the ladder's backdoor gap closes without any new mechanism. Per-head success (`followup_backdoor_heads`, Acer) will confirm independently where the backdoor sits.

## 2026-11-16 · New signals and the depth-exit guard (code, no results yet)
Research and ideas in [`IDEAS.md`](IDEAS.md). Implemented and tested, waiting for the A1000:
- **Screening signals** (`plus.signal`): `critical` (score on the k most disputed shared layers, after FedSurrogate), `sign_align` (AlignIns' masked principal sign alignment), `probe_logits` and `head_gap` (outputs of each uploaded model on 200 probe images). Unit tests: an attack hidden in one small layer stands out under `critical` (z < −2.5) while the whole-update cosine stays above −2.5; sign flippers rank lowest under `sign_align`, and scaling an update leaves it unchanged; all four rank sign flippers lowest from round 1 on the 6-client toy and isolate them by round 2 (`critical` in round 1, `probe_logits` by round 3).
- **Depth-exit guard** (`fedhep.exit_guard`, after Orion, IJCAI 2023): per honest client, three linear classifiers on pooled trunk features after `res1`, `layer2`, `layer3`, fitted on the client's own data; predictions the exits do not support are re-decided by the exits; threshold = 95th percentile on the client's held-out 20%. Evaluation-only: a test shows every main metric is identical with the guard on; the guarded accuracy, bottom-10%, backdoor success and clean flag rate are recorded next to them.
- **`a1000_d1_signals.yaml`**: 150 runs on the A1000 with fresh CUDA baselines (FedHEP, Defended FedHEP, FedHEP+, L0, R3) and R3 with each of the six signals, guard on everywhere.
- **Toy check of the guard** (synthetic data, 8 clients, 2 backdoor attackers, 10 rounds, CPU; a mechanical test, not evidence for CIFAR-100, where shallow exits are much weaker): backdoor success 93.6% → 6.4% with the guard, accuracy 100.0 → 99.6, 9% of clean test images re-decided by the exits.
- Housekeeping: half-finished `probe.py` from the previous session repaired (its docstring broke the module), and its placeholder test replaced by a real one.

## 2026-11-16 · R3 ladder on D1 complete (gates 8 and 12); visualizer history verified
All 15 runs of each of `p6__r3g8` and `p6__r3g12` are done (Mac, MPS). D1: α = 0.5, 15 clients, 3 attackers, mean of 3 seeds. Honest isolated = honest clients isolated by round 30 (mean per run); attackers isolated out of 3.

| Rung | No attack | Sign flip | ALIE | Min-Max | Backdoor (success) | Honest isolated (no attack / sign / ALIE / Min-Max / backdoor) | Attackers isolated (sign / ALIE / Min-Max / backdoor) |
|---|---|---|---|---|---|---|---|
| L0 alone | **47.56** | 41.65 | **47.56** | 45.47 | 46.48 (62.5%) | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
| R2: L0 + two-sided screen | 46.99 | 46.00 | 45.65 | 45.96 | 46.44 (**22.6%**) | 4.3 / 1.7 / 3.0 / 3.7 / 4.0 | 3 / 3 / 3 / 3 |
| R3, gate 8 | 47.36 | 46.14 | 45.74 | 46.02 | 46.84 (51.4%) | 1.0 / 0.7 / 0.7 / 0.7 / 0.7 | 3 / 3 / 3 / 2 |
| R3, gate 12 | 47.31 | **46.20** | 45.87 | **46.07** | **47.03** (61.6%) | **0 / 0.7 / 0 / 0.3 / 1.0** | 3 / 3 / 3 / 2 |

- **Gate 12 nearly removes false isolation at D1** (none with no attack or under ALIE) while still isolating every sign-flip, ALIE and Min-Max attacker. Gate 8 and gate 12 differ by at most 0.2 points on accuracy; the higher gate costs only in the backdoor rate (51% → 62%), which is already the failure case for both.
- **Unexpected: isolating ALIE attackers lowers accuracy.** L0 alone, which isolates nobody, beats both R3 gates under ALIE on every seed (by 1.0, 1.8 and 2.3 points with gate 12). All three attackers are caught in round 3, so this is the cost of removing them, not of missing them. Under Min-Max, isolation helps on two seeds of three (+1.5, +0.7, −0.4). Not yet explained. Candidates to test: (a) isolation triggers regrouping, which reshuffles parents mid-training; (b) ALIE's updates sit near the honest mean, so removing them removes useful averaging without removing harm. A run of R3 with `plus.regroup: false` under ALIE separates the two.
- **Backdoor stays the open problem**: only R2 (no gate) keeps success near FedHEP+'s 21%, at the price of 4 honest isolations per run. Next steps unchanged: the whole-update and layer-level signals (`phase6_signal`, `a1000_d1_signals`) and recovery (H8).

**Visualizer history check.** Every built history file was compared with its `metrics.json`: 794 entries, all completed, none differing. Fixed on the way: one run (`p2__fedhep__q40_sign_s42`, NaN in an undefined diagnostic) showed as unreadable on Netlify and returned an error locally; the local archive was empty for 15 minutes after a reboot; 23 finished Phase 6 runs were uncommitted and absent; 7 non-research entries (smoke tests, benchmark harness, a CPU timing test, two placeholders) were listed; and backdoor success was not charted on a run's page. Details in the commits of 2026-11-16.

## 2026-11-16 · Where the backdoor lives: per-head success, and predictions for the GPU campaign
The nine backdoor runs of R2, R3 gate 8 and R3 gate 12 (D1, Mac) record success per prediction head. In every run the shared root head carries the backdoor most, the parent head less, and the client's local head least:

![Backdoor success per head](figures/phase6_backdoor_heads.png)

| Rung | Root | Parent | Local | Ensemble |
|---|---|---|---|---|
| R2 (no gate) | 29 | 15 | 8 | 23 |
| R3, gate 8 | 61 | 37 | 17 | 51 |
| R3, gate 12 | 71 | 45 | 22 | 62 |

Qin et al. (KDD 2023) report the same mechanism in FedRep: the shared trunk learns the trigger features, but a classifier trained only on clean local data never maps them to the target label. Two consequences, both now written as predictions in `PREDICTIONS.md` before the GPU runs: (1) a zero-cost prediction-time defense, letting the personal heads overrule the root head when they disagree (idea 9 in `IDEAS.md`); (2) recovery (H8) should rewind the trunk and the root head, not the trunk alone. `PREDICTIONS.md` also states the expected outcome of every queued experiment, the ALIE accuracy puzzle's three candidate explanations with the run that separates them, the model we expect to publish, and a 2,700-run campaign plan ordered so that method decisions come before scale.

## 2026-11-16 · Run plan for the lab GPU server (campaign C1–C6, 351 runs)
Written into the code today, all tested (104 tests pass): head-agreement inference (`fedhep.head_agreement`, idea 9), the rewind on isolation (`plus.rewind`, H8 variant a), and `plus.global_f_fixed` for the ALIE puzzle. Sweeps, to be submitted in this order with `scripts/gpu_sweep.py` once the pilot has set `--procs`:

| Order | Sweep | Runs | Tests |
|---|---|---|---|
| 1 | `gpu_d1_signals` | 150 | P1–P7, P11: the six signals, the exit guard and head-agreement inference on fresh CUDA baselines |
| 2 | `gpu_c2_alie` | 24 | the ALIE puzzle: regrouping off, f held fixed, both, and gate 12 |
| 3 | `gpu_c4_d2` | 120 | the D2 ladder on CUDA with the whole-model signals |
| 4 | `gpu_c5_recovery` | 36 | P8–P10: rewind trunk / trunk + root head / all, with the backdoor on and stopped at round 10 |
| 5 | `gpu_c6_durability` | 21 | P13: 100 rounds, backdoor stopped at round 50; lifespan |

Every run also records the depth-exit guard and head-agreement metrics, so no separate runs are needed for them. Results are compared only with other CUDA runs. The predictions each sweep is checked against are in `PREDICTIONS.md`.

## 2026-11-17 · D2 ladder complete: the gate holds at α = 0.2; backdoor by attacker share
All 36 runs of `phase6_ladder_d2` are done (Mac, MPS). D2: α = 0.2, 20 clients, 4 attackers, mean of 3 seeds. Honest isolated is the sum over 3 seeds of honest clients isolated by round 30.

![D2 ladder](figures/phase6_d2.png)

| Method | No attack | Sign flip | Min-Max | Backdoor (success) | Honest isolated (no attack / sign / Min-Max / backdoor) |
|---|---|---|---|---|---|
| FedHEP (no defense) | **55.59** | 42.51 | 52.10 | 54.72 (46.9%) | 0 |
| Defended FedHEP | 54.70 | 50.62 | **54.16** | 54.47 (44.3%) | 0 |
| FedHEP+ | 52.68 | 52.15 | 53.55 | 53.08 (43.3%) | 27 / 21 / 6 / 18 |
| L0 alone | 54.23 | 50.52 | 52.96 | 54.51 (**37.7%**) | 0 |
| R2: L0 + two-sided | 52.13 | 51.86 | 52.62 | 52.49 (44.1%) | 38 / 29 / 29 / 33 |
| R3, gate 8 | 54.72 | **54.26** | 53.34 | 54.46 (45.3%) | 3 / 6 / 8 / 7 |
| R3, gate 12 | **54.73** | 54.19 | 52.51 | 54.49 (45.3%) | 2 / 1 / 0 / 6 |

- **The gate works at strong heterogeneity.** R3 with gate 12 is within 0.9 points of the undefended model with no attack and isolates 2 honest clients over 3 seeds, where FedHEP+ isolated 27 and lost 2.9 points. Under sign flip it is the best method by 2 points (54.2 vs FedHEP+ 52.2, Defended 50.6), catching all 4 attackers on every seed. This is the D2 result the Phase 5 follow-up was missing: FedHEP+'s advantage now carries over to α = 0.2.
- **Min-Max is the one attack where isolation costs:** gate 12 isolates the attackers in 1 of 3 seeds and scores 52.5, below Defended FedHEP (54.2) and L0 (53.0). The same pattern as ALIE at D1: when attackers sit near the mean, bounding beats isolating. The ALIE-puzzle runs (`mac_c2_alie`) test the explanation.
- **The backdoor is untouched by every rung at D2** (44–45% success; L0 alone 38%; no defense 47%). Per head: root 86%, parent 48–62%, local 12–15%, a wider gap than at D1 (root 29–71%, local 8–22%). The personal heads resist more at α = 0.2 because each sees fewer classes. Head-agreement inference (P11) should gain more here, and it is on in every new run.

**Backdoor by attacker share** (D1, 15 clients, 30 rounds; FedHEP+ = `zmr`):

| Attackers | FedAvg | FedHEP | Defended | FedHEP+ (honest / attackers isolated) |
|---|---|---|---|---|
| 10% (1–2) | 43.1% | 42.3% | 36.2% | **1.3%** (3.7 / 1.0) |
| 30% (4–5) | 90.9% | 83.9% | 83.8% | 50.2% (3.3 / 4.7) |
| 40% (6) | 93.4% | 87.3% | 86.5% | 74.9% (2.3 / 4.7) |

FedHEP+ stops the backdoor at 10% attackers and degrades with the share; FedHEP's hierarchy alone gives at most 7 points over FedAvg. Accuracy: FedHEP+ loses 2.7 points to Defended at 40% (42.7 vs 46.1).

**Sign-election pilots** (`frontier_pilot_*`, seed 42, synthetic data): a colleague's first pass at idea 10 in `IDEAS.md`, Part B; the rule is in the Mac working tree, not yet committed. On the synthetic problem sign election matches L0 with no attack (3.6 vs 3.7) and beats ARC+NNM under ALIE (3.5 vs 3.1). CIFAR-100 runs are on the Acer (`acer_frontier_first`).

**Run plan while the GPU server is unavailable** (each machine compares only with its own runs):

| Machine | Sweep | Runs | Hours | Tests |
|---|---|---|---|---|
| Mac | `mac_c2_alie` | 24 | 5 | the ALIE puzzle (a, b, c) against the Mac's own `p6__r3g8` and `p6__l0` |
| Mac | `mac_c5_recovery` | 42 | 9 | rewind trunk / trunk + root / all on the root-head and whole-update signals; backdoor on, and stopped at round 10 |
| Acer | `acer_c6_durability` | 21 | 16 | 100 rounds, backdoor stopped at round 50: lifespan under each defense and the rewind |

Every run records head-agreement inference and the exit guard, so P6 and P11 get their first CIFAR-100 answer from these runs. The GPU sweeps stay queued for the server; their runs are not duplicated here (different device, different names).

## 2026-11-17 · GPU server pilot: one run per GPU, and CUDA is not repeatable by default
Lab GPU server, NVIDIA RTX PRO 4500 Blackwell (32 GB), PyTorch 2.7.1 + CUDA 12.8 in the lab's container (`/scratch/containers/pytorch/pytorch-2.7.1-cu128.sif`), commit `802eb85`. Sweep `gpu_pilot`: rung R3 with the exit guard and head agreement on, 5 rounds, seeds 42, 123, 7, 2026, run with 1, 2 and 4 runs at a time on one GPU each (`outputs_pilot/p1`, `p2`, `p4`).

| Runs at once on one GPU | Seconds per round, per run | Runs finished per GPU-hour (relative) | Peak GPU memory per run |
|---|---|---|---|
| 1 | 3.1 | 1.0 | 2.1 GB |
| 2 | 5.6–6.2 | 1.0 | 2.1 GB |
| 4 | 11.3–12.5 | 1.0 | 2.1 GB |

- **One run already fills the GPU.** Running 2 or 4 at once makes each run 2 or 4 times slower, so throughput does not change. The campaign uses `--procs 1` on each of the 4 GPUs. A 30-round D1 run should take about 2 minutes (3.1 s per round plus evaluation), against about 13 minutes on the Mac: roughly 6 times faster per GPU, 24 times with all four. The second round is slow in every run (8 s alone): one-off start-up work, not a recurring cost.
- **The same run gives different numbers on CUDA.** Same seed, same configuration, same GPU model: final accuracy after 5 rounds differs by up to 0.67 points between the three jobs (seed 7: 30.93, 31.27, 31.60). The cause is cuDNN and atomic GPU additions, which sum in an order that changes from run to run. Runs on the server now use deterministic kernels (`run.deterministic: true`, added to every `gpu_*` sweep and to `device_parity`), so a rerun reproduces its numbers exactly; the cost in speed is measured by the next pilot (`outputs_pilot/det_a` and `det_b`, two identical jobs).
- **Fixed:** the launcher read the commit with `git`, which the container lacks (all three first jobs stopped at start-up); it now reads `.git` directly. Jobs started in the same second also shared log files, because the container hides Slurm's job number; log names now include the process id.

## 2026-11-17 · ALIE puzzle (C2 on the Mac): regrouping is not the cause, holding f fixed makes it worse
`mac_c2_alie`, D1 (α = 0.5, 15 clients, 3 ALIE attackers, z = 0.43), 3 seeds, Mac (MPS); baselines `p6__l0` and `p6__r3g8` from the same machine. Every variant isolates all three ALIE attackers in round 3.

| Variant of R3 (gate 8) | No attack | ALIE | ALIE, per seed (123 / 42 / 7) | Honest isolated, ALIE |
|---|---|---|---|---|
| L0 alone (isolates nobody) | 47.56 | **47.56** | 48.47 / 47.64 / 46.57 | 0 |
| R3 as before | 47.36 | 45.74 | 46.30 / 46.63 / 44.28 | 0.7 |
| (a) no regrouping after isolation | 47.59 | 46.09 | 47.03 / 47.12 / 44.12 | 0.3 |
| (c) f held at 3 after isolation | 47.16 | 44.65 | 45.15 / 45.86 / 42.93 | 1.3 |
| (a) and (c) | 47.40 | 44.67 | 45.28 / 45.25 / 43.48 | 0 |

- **(a) Regrouping explains a little:** turning it off recovers 0.35 of the 1.8-point gap (2 of 3 seeds), as predicted (at most 0.5).
- **(c) was wrong in direction:** keeping f = 3 after the three attackers are gone makes the trimmed mean discard 3 honest clients per side every round, which costs another 1.1 points. The current rule (f falls with each isolation) is the right one.
- **(b) is what remains:** about 1.4 points that neither regrouping nor the trimmed mean explains. ALIE updates are honest updates shifted by 0.43 standard deviations, so they still carry three clients' data; L0 bounds the shift and keeps the data, isolation discards both. Not proven by these runs (no variant restores the attackers' data); the direct test is L0 with the three ALIE clients' data trained honestly, which is the no-attack L0 run with 15 clients against one with 12.
- **Consequence:** for attacks that stay near the mean, bounding beats isolating. This supports soft, reversible trust (H3) over permanent isolation for these attackers.

**Prediction-time defenses, first CIFAR-100 numbers** (19 runs above, no backdoor, so this is their cost only): head-agreement inference overrules 3.0% of inputs and costs 0.18 points of accuracy on average (worst run 0.61), 0.22 on the bottom 10%; the depth-exit guard flags 3.1% of clean inputs and costs 0.33 (worst 0.53). Both are inside the costs predicted (P6: 0.5–1.5; P11: below 0.5). Their effect on the backdoor comes from `mac_c5_recovery` and the GPU runs.

## 2026-11-17 · Durability, recovery, and 20–30 clients (Acer and Mac, 157 runs)
**Durability (Acer, `acer_c6_durability`, 100 rounds, backdoor by 3 attackers for rounds 1–50, D1).** Done so far: FedHEP and FedHEP+ (3 seeds), L0 (2 seeds); the R3 rungs are still running.

![Backdoor over 100 rounds](figures/phase6_durability.png)

| Method | Success at round 50 | at 100 | Rounds above 50% after the attack stops | Attackers isolated (first round) | With exit guard at 100 | Honest isolated |
|---|---|---|---|---|---|---|
| FedHEP (no defense) | 75% | 72% | all 50 | none | 39% | 0 |
| L0 alone | 65% | 67% | all 50 | none | 39% | 0 |
| FedHEP+ | 3% | **3%** | none | 3 of 3 (rounds 4, 9, 10) | 3% | **8 per run** |

- **A backdoor that is not caught never fades.** With no defense or with L0, success stays at 64–75% for all 50 rounds after the attackers stop training on poisoned data. The honest clients do not erase it.
- **Catching the attackers early keeps it out for good:** FedHEP+ isolates all three by round 10 and success stays at 2–5% for 100 rounds. The price is the one we know: 8 honest clients isolated per run over 100 rounds (more rounds, more chances for a false isolation).
- **The exit guard halves an undetected backdoor and keeps it halved:** 72% → 39% (FedHEP), 67% → 39% (L0), stable from round 50 to 100, at 0.3–0.7 points of accuracy.

**Recovery (Mac, `mac_c5_recovery`, R3 gate 8 on the root-head signal, D1, backdoor all 30 rounds).** Rewinds fire only when an attacker is isolated, so the effect depends on the seed:

| Seed | No rewind | Rewind trunk | Trunk + root head | All shared weights | All + exit guard | Rewinds (round → rewound to) |
|---|---|---|---|---|---|---|
| 123 (caught round 14) | 35.6% | 22.5% | 18.6% | 16.3% | **12.7%** | 14 → 9, then more after false isolations |
| 7 (caught round 12) | 44.6% | 30.0% | 28.7% | 26.9% | **17.6%** | 12 → 9 |
| 42 (never caught) | 73.9% | 73.9% | 73.9% | 73.9% | 35.4% | none |

- **When an attacker is caught, the rewind cuts backdoor success by 13–19 points**, more the more it rewinds (trunk < trunk + root < all). Accuracy: −1.3 points on seed 123, where false isolations triggered extra rewinds; ±0.5 elsewhere.
- **It cannot go below what was implanted before the first suspicious round:** the attackers poison from round 1, but their first suspicious round is 9, so rounds 1–8 stay in the model. That is why success stays at 16–30% instead of below 15 (prediction P8 not met).
- **On seed 42 nobody is caught and nothing is rewound.** Detection is the bottleneck: the gated root-head screen misses the backdoor on this seed, which is what the whole-update and layer signals (`gpu_d1_signals`, `m6__r3w_*` still running) are meant to fix.
- **Head agreement helps little against the backdoor** (73.9% → 65.2% on seed 42; 3–6 points on the others). The parent head carries the backdoor too (63% on seed 42), so the two personal heads rarely agree against the ensemble on a triggered input. The exit guard does far more.

**More clients (Acer).** 20 clients (`n20__`, α = 0.5, 5 or 7 sign flippers) and 30 clients (`n30__`, 6, 9 or 12 attackers), 3 seeds:

| | 20 clients: no attack | sign 5 | sign 7 | 30 clients: no attack | sign 6 | sign 9 | sign 12 | backdoor 6 / 9 / 12 (success) |
|---|---|---|---|---|---|---|---|---|
| FedAvg | 37.0 | 10.9 | 1.1 | 32.8 | 18.1 | 4.3 | 1.1 | 89 / 92 / 93% |
| FedHEP | 47.3 | 30.2 | 17.0 | **45.5** | 28.4 | 22.3 | 5.3 | 73 / 74 / 76% |
| Defended FedHEP | **47.5** | 36.2 | 29.2 | 44.4 | 39.7 | 29.6 | 17.9 | 72 / 74 / 75% |
| FLAME | 41.4 | 41.9 | 41.4 | 37.8 | 38.3 | 36.5 | 36.3 | **0.5 / 0.7 / 0.9%** |
| FedHEP+ | 47.4 | **46.4** | **45.3** | 44.6 | **42.0** | **40.9** | **39.8** | 60 / 68 / 73% |

- **FedHEP+ holds under sign flipping up to 40% attackers**: it isolates every sign flipper on every seed (5/5, 7/7, 6/6, 9/9, 12/12) and loses at most 1.1 points at 20 clients and 4.8 at 30 clients with 12 attackers, where Defended FedHEP falls to 17.9. Cost with no attack: 3 honest clients isolated at 20 clients, 3.7 at 30; accuracy within 0.2 of Defended.
- **FLAME is the only rule that stops the backdoor at scale** (under 1% at every attacker share) and pays 6.6–7.7 points with no attack. FedHEP+ reduces the backdoor only at 20% attackers (60% vs 72%).
- **Backdoor with stop (`n20h__`, 20 clients, 5 attackers):** FedHEP 80% (full) and 37% (stopped at round 10); FedHEP+ 45% and 32%.

**Sign-election pilot** (`acer_frontier__`, a colleague's implementation of idea 10, seed 42 only, Acer): sign election vs L0: no attack 47.83 vs 47.83; ALIE 47.77 vs 48.09; Min-Max 43.01 vs 44.27; sign flip **44.15 vs 42.00**. Better than L0 under sign flip, worse under Min-Max; one seed, so no conclusion yet.

## 2026-11-18 · GPU batch 1: six screening signals, fresh CUDA baselines, device comparison (186 runs)
Lab GPU server, 4 × RTX PRO 4500, PyTorch 2.7.1 + CUDA 12.8, deterministic kernels; `gpu_d1_signals` (150 runs), `gpu_c2_alie` (24), `device_parity` (12). D1: α = 0.5, 15 clients, 3 attackers, 30 rounds, seeds 42, 123, 7. Every run also records the exit guard and head-agreement inference.

![Screening signals](figures/phase6_signals.png)

**Accuracy (mean ± sd over 3 seeds) and backdoor success:**

| Method | No attack | Sign flip | ALIE | Min-Max | Backdoor (acc.) | Backdoor success per seed (123 / 42 / 7) | Honest isolated, no attack (sum of 3) |
|---|---|---|---|---|---|---|---|
| FedHEP | **49.19 ± 0.47** | 33.76 ± 2.71 | 47.58 ± 0.51 | 45.53 ± 0.88 | 46.99 | 75 / 80 / 83% | 0 |
| Defended FedHEP | 48.68 ± 0.98 | 38.78 ± 1.52 | 47.50 ± 0.24 | 45.25 ± 0.85 | 47.47 | 75 / 80 / 82% | 0 |
| FedHEP+ | 48.48 ± 1.21 | **46.28 ± 1.28** | **47.84 ± 0.65** | 44.67 ± 2.11 | 46.69 | **5 / 18 / 42%** | 8 |
| L0 alone | 48.21 ± 0.75 | 41.58 ± 1.39 | 47.29 ± 0.20 | 45.78 ± 0.86 | 46.95 | 60 / 64 / 69% | 0 |
| R3, root-head signal | 47.89 ± 0.55 | 46.12 ± 0.59 | 46.33 ± 0.51 | 46.22 ± 0.56 | 46.18 | 32 / 70 / 68% | 4 |
| R3, whole update | 47.36 ± 0.13 | 45.81 ± 0.67 | 45.41 ± 1.23 | 46.13 ± 1.35 | 44.76 | **0.6** / 71 / **0.6%** | 13 |
| R3, critical layers | 47.89 ± 0.50 | 46.12 ± 0.59 | 46.33 ± 0.51 | 46.03 ± 1.50 | 46.11 | 65 / **0.5** / 83% | 0 |
| R3, sign alignment | 47.89 ± 0.50 | 46.12 ± 0.59 | 46.33 ± 0.51 | **46.44 ± 0.93** | 46.02 | 74 / 71 / 83% | 0 |
| R3, probe logits | 47.91 ± 0.51 | 46.16 ± 0.45 | 47.30 ± 0.28 | 46.09 ± 1.04 | 45.83 | 74 / 71 / 83% | 1 |
| R3, head gap | 47.44 ± 0.39 | 46.16 ± 0.45 | 47.32 ± 0.31 | 45.79 ± 0.80 | 46.17 | 10 / **0.7** / 83% | 9 |

Attackers isolated (of 3, mean over seeds): every R3 signal isolates all sign flippers except probe logits and head gap (0); all R3 signals isolate all Min-Max attackers; root head, whole update, critical layers and sign alignment isolate all ALIE attackers, probe logits and head gap almost none (and score 1 point higher under ALIE for it: the ALIE lesson again). Backdoor attackers: root head 2.7, whole update 2.0, critical layers 1.7, head gap 2.3, sign alignment and probe logits 0.

- **No signal catches the backdoor on every seed, but they fail on different seeds.** Whole update catches seeds 123 and 7, critical layers catches 42, head gap catches 123 and 42. A screen that acts on the most suspicious of the whole-update and critical-layer signals would have caught all three. On the Mac the whole-update signal caught all three seeds (0.5–0.9%, below), so the seed it misses is not fixed; detection is close to a threshold in both cases.
- **Seeing the backdoor costs honest clients.** The two signals that catch it (whole update, head gap) isolate 13 and 9 honest clients over 3 no-attack runs and lose 0.5 points against the root-head signal; the three that never isolate anyone also never see the backdoor (except critical layers on one seed). This is the screening dilemma of the whole project in one table.
- **Identical rows are expected, not a bug:** runs are deterministic, and when two signals make the same isolation decisions (nobody with no attack, the three sign flippers in round 3) the runs are bit-identical.
- **FedHEP+ (no gate, one-sided) remains the best overall** on CUDA: best under sign flip and ALIE, and the lowest backdoor success, at 8 honest isolations with no attack.
- **Prediction-time defenses:** the exit guard cuts every undetected backdoor by about half (FedHEP 79 → 42%, Defended 79 → 42%, L0 64 → 35%, R3 57 → 32%) and costs 0.3 points with no attack (3% of clean inputs flagged). Head-agreement inference costs 0.1–0.4 points and removes 0.5–19 points of backdoor success.
- **ALIE puzzle on CUDA (`c2__`) reproduces the Mac result:** no regrouping 46.53 (+0.20 over R3), f held fixed 45.09 (−1.24), both 45.36; with no attack all within 0.3.

**The same experiments on two devices.** 105 runs have identical configuration and seed on the Mac (MPS) and the GPU server (CUDA):

![Mac vs CUDA](figures/phase6_devices.png)

Mean |difference| 0.72 points (CUDA higher by 0.30 on average, largest 2.75); the seed-to-seed standard deviation of one configuration on the Mac is 0.79. A device change moves a run about as much as a seed change. Method rankings with gaps of a point or more survive (sign flip: identical order), rankings within half a point can swap (no attack, ALIE, Min-Max). The device rule stands: one device per comparison table. Pairs: `docs/results/device_pairs.json`. Four Mac/Acer pairs (seed 42) differ by 0.46 on average.

**Whole-update signal with rewind (Mac, `mac_c5_recovery`, D1 backdoor):**

| Variant | Backdoor success (123 / 42 / 7) | Attackers caught (round) | Honest isolated | Accuracy |
|---|---|---|---|---|
| R3, root head, no rewind (`p6__r3g8`) | 36 / 74 / 45% | 3, 0, 3 (12–14) | 0.7 | 46.84 |
| R3, whole update, no rewind | 0.5 / 0.5 / 0.9% | 3, 3, 3 (3–6) | 0, 2, 5 | 46.10 |
| … rewind trunk | 0.5 / 0.5 / 0.3% | same | 3, 0, 5 | 45.74 |
| … rewind trunk + root head | 0.2 / 0.4 / 0.3% | same | 2, 0, 5 | 45.83 |
| … rewind all shared weights | 0.3 / 0.5 / 0.3% | same | 3, 0, 3 | 45.24 |

Detected by round 6, the backdoor never takes hold, so the rewind has nothing left to remove; each rewind triggered by a false isolation costs accuracy instead (rewinding everything: −0.9). Runs with the attack stopped at round 10 are identical to the full runs because every attacker was already isolated.

**100 rounds, attackers stop at round 50 (Acer, `acer_c6_durability`, now 17 of 21 runs):**

| Method | Backdoor success at round 100 (123 / 42 / 7) | Attackers caught (first round) | Honest isolated | Accuracy |
|---|---|---|---|---|
| FedHEP | 69 / 74 / 75% | none | 0 | 43.55 |
| L0 | 64 / 70 / 71% | none | 0 | 44.38 |
| R3, root head | 23 / **71** / 21% | 3, 2 (round 40), 3 | 0, 0, 1 | 43.63 |
| R3, whole update | 1 / 17 / 1% | 3, 3, 3 (3–14) | 8, 6, 4 | 42.19 |
| R3, whole update + rewind (2 seeds) | 0 / 1% | 3, 3 | 4, 4 | 42.90 |
| FedHEP+ | 2 / 5 / 2% | 3, 3, 3 (4–10) | 8, 8, 8 | 43.68 |

Over 100 rounds the price of the whole-update signal shows: 4–8 honest clients isolated and 1.4–2.2 points of accuracy. The root-head screen does not climb past 80% as predicted (P13): where it catches the attackers by round 14 the backdoor stays near 20%.

## 2026-11-18 · Run plan: the large GPU grid (1,872 runs) and the union screen
The pilot and batch 1 settled the two open questions about the GPU server (one run per GPU, about 50 runs per hour on four; deterministic reruns), so the server now runs one large grid instead of small staged batches. A grid that covers every candidate component stays valid whatever the final method turns out to be, and it resumes if interrupted.

- **Grid** (`configs/sweeps/gpu_grid_n15.yaml`, `_n30`, `_n50`, written by `scripts/make_gpu_grid.py`): 15 / 30 / 50 clients × α 0.1 / 0.5 × (no attack + sign flip, ALIE, Min-Max, backdoor at about 10 / 20 / 30% attackers: 2/3/5, 3/6/9, 5/10/15) × 8 methods × seeds 42, 123, 7. Methods: FedHEP, Defended FedHEP, FedHEP+, L0, R3 (root head, gate 8), R3 whole update, R3 union screen, FLAME. 30 rounds, deterministic kernels, exit guard and head-agreement inference recorded in every run.
- **ALIE z** per (n, m) from Baruch et al.: s = ⌊n/2 + 1⌋ − m, z = Φ⁻¹((n − s)/n): 0.253 / 0.431 / 0.842 (n 15), 0.168 / 0.431 / 0.728 (n 30), 0.202 / 0.468 / 0.772 (n 50).
- **Assumption:** the robust rules are told the true attacker count (f = m), as in every earlier table; with no attack they assume the middle share. A mis-specified f is a separate, smaller follow-up.
- **Run order:** methods innermost, so the job finishes whole cells (8 methods × 3 seeds) one after another; a stopped job still leaves complete comparisons. The 15-client, α 0.5, 3-attacker cell repeats batch 1 under new names, which doubles as a determinism check across jobs and code versions.
- **New arm, the union screen** (`plus.signal: weights_critical`): each of the two signals is z-scored and gap-gated on its own, and a client's z is the lower of the two, so either signal can exclude or isolate it. Motivation: in batch 1 the whole update caught the backdoor on seeds 123 and 7 and the critical layers on seed 42. Test: `test_weights_critical_takes_the_lower_z_of_both_screens`. Predictions P17–P19.
- **Fix:** `gpu_c4_d2` ALIE used z = 0.43 (the 15-client value); corrected to 0.39 for 20 clients and 4 attackers before it ran.
- **Expected time:** about 40 hours on four GPUs at the pilot's speed; 30- and 50-client runs may be slower (more clients per round of screening and evaluation). The job then continues with `gpu_c4_d2`, `gpu_c2_alie`, `gpu_c5_recovery` and `gpu_c6_durability`.

## 2026-11-18 · Run plan: Mac and Acer while the GPU grid runs
The GPU server works through the large grid (about 40 hours on two GPUs). The Mac and the Acer take two questions the grid leaves out. Each study runs its own baselines on its own device, so no table mixes devices.

- **Mac, `mac_c7_stealth` (84 runs, about 16 hours), adaptive attack.** New attack `stealth_backdoor` (`rfl.attacks.adaptive.StealthBackdoorAttack`): BadNets training, then each attacker's update is pulled toward the honest mean, m + λ(u − m), with the largest λ in [0, 1] that keeps it within Min-Max's bound (no farther from any honest update than the farthest honest pair). It sees the honest updates (omniscient) but not the screen's own statistic. 7 methods (FedHEP, Defended FedHEP, FedHEP+, L0, R3 whole update, R3 union screen, FLAME) × {plain backdoor, stealth backdoor} × {3, 5 attackers} × 3 seeds, D1. Tests: `test_stealth_blend_keeps_an_inside_update_and_pulls_a_far_one_to_the_bound`, `test_stealth_backdoor_changes_only_attackers_parameters`, `test_stealth_backdoor_runs_end_to_end_and_reports_success`. Prediction P20.
- **Acer, `acer_c8_fmis` (72 runs, about 19 hours), mis-specified f.** Every table so far told the robust rules the true attacker count. Here f = 1, 3 or 6 with 3 attackers (or none): L0 and R3 with the union screen × no attack, sign flip, ALIE, backdoor × 3 seeds, D1. Prediction P21.
- **Then on both:** `device_parity` (12 runs) into `outputs_parity/mps` and `outputs_parity/xpu`, which measures how far each device moves from the GPU server's numbers and from itself.
- **Earlier queues finished:** Mac `mac_c5_recovery` (66 runs), Acer `acer_c6_durability`; their analysis follows once the Acer's last runs are synced.

## 2026-11-18 · Rewind over 100 rounds, recovery with the whole-update signal, and the first Mac and Acer baselines
The Acer finished the 100-round durability queue (`acer_c6_durability`, 21 runs) and the Mac the recovery queue (`mac_c5_recovery`, 66 runs). D1 (15 clients, α 0.5, 3 backdoor attackers), seeds 123 / 42 / 7. Figures: `docs/figures/phase6_rewind.png` (new, per seed) and `docs/figures/phase6_durability.png` (updated with the whole-update arm).

**Durability, Acer: attackers plant the backdoor for 50 rounds, then train honestly to round 100.** Backdoor success at round 100:

| Method | Seeds 123 / 42 / 7 | Mean | With exit guard | Accuracy | Honest isolated (3 seeds) |
|---|---|---|---|---|---|
| FedHEP (no defense) | 69 / 74 / 75 | 72.4 | 38.6 | 43.55 | 0 |
| L0 | 64 / 70 / 71 | 68.3 | 37.6 | 44.38 | 0 |
| FedHEP+ | 2 / 5 / 2 | 3.1 | 2.8 | 43.68 | 24 |
| R3, root head, gate 8 | 23 / 71 / 21 | 38.4 | 22.9 | 43.63 | 1 |
| R3, root head + rewind | 8 / 28 / 15 | 17.1 | 11.2 | 42.54 | 2 |
| R3, whole update | 1 / 17 / 1 | 6.2 | 4.5 | 42.19 | 18 |
| **R3, whole update + rewind** | **0 / 1 / 0** | **0.6** | 0.6 | 41.81 | 12 |

- **The rewind matters when the catch is late.** On seed 42 the whole-update screen isolated all three attackers, but only after part of the backdoor had reached the shared trunk. It kept growing: 7% at round 20, 13% when the attackers stopped, 17% at round 100. With the trunk-and-root rewind the same seed stayed at 1%. On the other two seeds the catch was early and the rewind changed nothing that matters (1% → 0%).
- **With the root-head signal the rewind halves the backdoor but does not remove it** (38 → 17% on average, at 1.1 points of accuracy). The screen catches the attackers late (seed 42: after the backdoor reached 13%), and what remains still grows after the attack ends (seed 42: 21% → 28%).
- **Cost:** the rewind costs 0.4 points with the whole-update signal and 1.1 with the root head. Over 100 rounds the whole-update screen isolates 4–6 honest clients per run, more than over 30 rounds (2–4). FedHEP+ isolates 8 per run.
- **A backdoor nobody catches stays at 64–75% for 50 rounds after the attack ends**, as before. The exit guard roughly halves whatever gets through.

**Recovery, Mac: attackers plant the backdoor in rounds 1–10, then train honestly to round 30.** Backdoor success at round 30:

| Variant | Seeds 123 / 42 / 7 | Attackers caught (of 9) | Accuracy |
|---|---|---|---|
| R3, root head | 19 / 3 / 47 (trunk-only rewind, trunk-and-root, all: within 2 points of each other) | 1 | 46.7–48.1 |
| R3, whole update, no rewind | 0.5 / 0.5 / 0.9 | 9 | 46.10 |
| R3, whole update + trunk rewind | 0.5 / 0.5 / 0.3 | 9 | 45.74 |
| R3, whole update + trunk-and-root rewind | 0.2 / 0.4 / 0.3 | 9 | 45.83 |
| R3, whole update + rewind all | 0.3 / 0.5 / 0.3 | 9 | 45.27 |

Within 30 rounds the whole-update screen catches every attacker by rounds 3–6, so there is little backdoor to rewind; rewinding everything costs about 0.8 points for nothing. With the root-head signal two of three seeds catch nobody, and a rewind only fires on a catch.

**Taken together:** the strongest configuration so far is R3 with the whole-update signal plus the trunk-and-root rewind (0–1% backdoor success for 100 rounds on all three seeds, about 1.8 points below undefended FedHEP). The union screen should behave the same or better and is the arm to pair with the rewind on the GPU next.

**First results of the new queues (interim, same device only):**
- Mac `mac_c7_stealth`, plain backdoor with 3 attackers (21 of 84 runs): FedHEP 74–84%, Defended FedHEP 74–82%, L0 54–68%, FedHEP+ 5–29%, **R3 whole update 0.5–0.9% and R3 union screen 0.5–1.4%** (all attackers caught on every seed, 6–7 honest isolations over 3 runs), FLAME 0.4–0.6% at 3 points of accuracy. On CUDA the whole-update screen missed seed 123 (71%); on the Mac it catches it, so that seed sits close to the screen's threshold. The stealth-backdoor runs come next.
- Acer `acer_c8_fmis`, matched f = 3 (14 of 72 runs): no attack, L0 47.43 and R3 union 46.82 (11 honest isolations over 3 runs); sign flip, **L0 40.73 (−6.7) and R3 union 45.28 (−1.5)** with all 9 attackers isolated. L0's trimmed mean alone does not hold sign flip at D1; the screen does. The f = 6 and f = 1 arms follow.

## 2026-11-19 · Stealth backdoor (Mac) and mis-specified f (Acer)
D1 (15 clients, α 0.5), seeds 123 / 42 / 7, 30 rounds, each study on one device. Figures: `docs/figures/phase6_stealth.png`, `docs/figures/phase6_fmis.png`. From today the Mac runs no sweeps; it analyses and writes code, and the Acer and the GPU server run everything.

**Stealth backdoor, Mac (`mac_c7_stealth`, 69 of 84 runs).** The stealth attacker trains the backdoor as usual, then pulls its update toward the honest mean until it sits inside Min-Max's distance bound. Backdoor success at round 30 (%):

| Method | Plain, 3 attackers | Stealth, 3 attackers | Stealth, 5 attackers | Accuracy, stealth 3 | Honest isolated, stealth 3 |
|---|---|---|---|---|---|
| FedHEP | 74 / 80 / 84 | 71 / 77 / 83 | 73 / 81 / 84 | 46.43 | 0 |
| Defended FedHEP | 74 / 80 / 82 | 73 / 80 / 81 | 73 / 81 / 82 | 46.43 | 0 |
| L0 | 54 / 66 / 68 | 61 / 70 / 75 | 69 / 79 / 80 | 46.88 | 0 |
| FedHEP+ | 5 / 29 / 29 | 56 / 75 / 65 | 71 / 79 / 80 | 46.13 | 13 |
| R3, whole update | 0.5 / 0.5 / 0.9 | 0.2 / **61** / 0.9 | 2.9 / 9.5 / 3.0 | 45.77 | 9 |
| **R3, union screen** | 0.5 / 0.5 / 1.4 | **0.2 / 0.5 / 0.4** | 2.9 / 9.5 / 1.7 | 45.20 | 14 |
| FLAME | 0.6 / 0.4 / 0.5 | 1.5 / 0.4 / 0.4 | 1.7 / 3.0 / 1.8 | 43.59 | — |

- **Hiding costs the attacker almost nothing.** Without a defense the stealth backdoor reaches 71–83%, the same as the plain one (74–84%). The blend toward the honest mean shrinks the update but keeps its direction.
- **It defeats the screens that rely on one view of the update.** FedHEP+ goes from 5–29% to 56–75%. The whole-update screen misses one seed (61%).
- **The union screen catches every stealth attacker on every seed** (9 of 9; 0.2–0.5%). On the seed the whole-update screen misses, the critical-layer screen flags the attackers, which is the case the union was built for. It costs more honest isolations (14 over 3 runs, against 9 for the whole-update screen) and 1.2 points against undefended FedHEP.
- **With 5 attackers (33%)** both R3 screens catch all 15, and success stays at 2–10%. FedHEP+ catches 12 of 15 but too late (71–80%). FLAME holds (2–3%) at about 3 points of accuracy.
- **Not finished:** the plain backdoor with 5 attackers has only FedHEP and Defended FedHEP (73–84%). The Mac stopped running sweeps, and the other 15 runs cannot move to another device without mixing devices. `gpu_c7_stealth` repeats the comparison on the GPU server, at 15 and 30 clients and α 0.1 and 0.5.

**Mis-specified f, Acer (`acer_c8_fmis`, 72 runs, complete).** The defender assumes f = 1, 3 or 6 while 3 attack (or none). Accuracy, and backdoor success:

| Attack | L0, f = 1 / 3 / 6 | R3 union, f = 1 / 3 / 6 | R3 union, honest isolated (3 runs each) |
|---|---|---|---|
| None | 48.10 / 47.43 / 47.56 | 46.07 / 46.82 / 45.64 | 18 / 11 / 16 |
| Sign flip | **35.73** / 40.73 / 41.89 | 44.35 / 45.28 / 43.77 | 10 / 10 / 16 |
| ALIE (z 0.43) | 47.75 / 47.53 / 46.19 | 44.50 / 44.09 / 44.93 | 12 / 14 / 14 |
| Backdoor (success) | 70–78% / 60–69% / 58–62% | 0.5–0.6% / 0.4–0.5% / 0.4–1.5% | 16 / 15 / 17 |

- **The screen makes R3 indifferent to f.** It isolates all 9 attackers under every attack and every f, and its accuracy moves within 1.5 points.
- **L0 depends on f under sign flip:** told 1 attacker it loses 12.4 points against no attack; told the right number, 6.7. Over-estimating f costs L0 nothing with no attack (47.56 against 47.43).
- **The union screen's cost is honest isolations.** It isolates 4–6 honest clients per run with no attack, so it scores 0.6–2.0 points below L0 when nobody attacks. Under ALIE it is 1.3–3.4 points below L0, because ALIE with 3 attackers barely hurts L0 while the screen still removes honest clients. Cutting these isolations is the main open problem for the candidate method.

**Predictions:** P20 refuted in its premise (the stealth backdoor carries as much backdoor as the plain one) and confirmed in its effect on single screens (FedHEP+, and the whole-update screen on one seed); the union screen holds. P21 half refuted: over-estimating f costs L0 nothing with no attack, while R3 loses 1.2 points; under-estimating lets sign flip through L0 (−5 points against matched f), as predicted.

**Next:** Acer `acer_c9_final_durability` (18 runs of 100 rounds): the union screen with and without the rewind against both backdoors. GPU server after the grid: `gpu_c7_stealth` (168 runs).


## 2026-11-20 · Documentation rebuilt as a report; canonical benchmark planned
The organized account now lives in `docs/report/` (chapters 0–8: federated learning and attacks, FedHEP, Defended FedHEP, FedHEP+, ideas that did not work, FedHEP-Guard, the canonical benchmark, the configuration reference). Each model is described with its formulas, a legend of every symbol, a diagram coloured by what it changes against the previous model, and its results by machine. This log, the decisions and the predictions stay as the dated lab notebook.

- **FedHEP-Guard is fixed as:** R3 (L0 + two-sided screen + patience 3 + gap gate 8) with the union screen (`plus.signal: weights_critical`) and the trunk-and-root rewind; the depth-exit guard is an optional prediction-time add-on.
- **Canonical benchmark** (`configs/sweeps/bench_fedhep_family.yaml`, 546 runs; `bench_fedavg_family.yaml`, 48 runs; GPU server only): 15 models (FedAvg, Multi-Krum, FedHEP, Defended FedHEP, FedHEP+, drill-down v2, Median, Trimmed mean, Bulyan, FLAME, FLTrust, L0, R2, R3, FedHEP-Guard) × 7 attacks (none, sign flip, label flip, ALIE, Min-Max, backdoor, stealth backdoor) × D1 and D2 × 3 seeds, 30 rounds, deterministic kernels. It is the first table with every model on one machine. `scripts/plot_benchmark.py` draws its figures and writes its tables into chapter 7. Every model/attack combination was smoke-tested on synthetic data at D2 before submission.
- **New figure scripts:** `scripts/plot_report_figures.py` (where each mechanism acts in the model); diagram sources in `docs/report/diagrams/`.

## 2026-11-20 · Stealth study complete (Mac, 84 of 84): the plain backdoor with 5 attackers
The Mac's last runs fill the plain-backdoor, 5-attacker column (seeds 123 / 42 / 7): FedHEP 75 / 82 / 84%, Defended FedHEP 74 / 81 / 82%, L0 69 / 77 / 79%, FedHEP+ 40 / 64 / 65%, R3 whole update 20 / 4.4 / 3.8%, R3 union screen 20 / 4.0 / 0.7%, FLAME 0.4 / 0.6 / 0.4%. Both R3 screens isolate all 15 attackers, but on seed 123 the plain backdoor gets in before the catch. With a third of the clients attacking, FLAME is the only model under 1% on every seed (at about 3 points of accuracy). Report chapter 6.10 and `docs/figures/phase6_stealth.png` are updated. This was the Mac's last sweep: from now on it designs and analyses, and the Acer and the GPU server run.

## 2026-11-21 · GPU grid at 15 and 30 clients (1,239 runs): strong against poisoning, honest isolations grow with n

The GPU server's `gpu_grid_n15` and `gpu_grid_n30` parts are in: 8 models at α 0.5 and 0.1, 10/20/30% attackers, 3 seeds, 30 rounds (prefixes `gg15_*`, `gg30_*`). The 50-client part is still to run. Its FedHEP-Guard column (`r3wc`) is the union screen without the rewind.

- **Model poisoning:** the union screen has the best worst-case accuracy over sign flip, ALIE and Min-Max in 3 of 4 settings (43.3, 57.8, 40.2, 54.4) and stays within 1–4 points of its no-attack accuracy. R3 with the root-head signal collapses under sign flip at α 0.1 (29.9 at 15 clients, 40.3 at 30).
- **Backdoor:** at α 0.5 the union screen holds 0.4 / 0.6 / 12% (15 clients) and 0.5 / 0.9 / 1.2% (30 clients) at 10/20/30% attackers. At α 0.1 it lets through up to 31%. FLAME holds every backdoor (0.4–3.5%) but costs 6–11 points with no attack.
- **P17 held exactly:** 0.6 / 0.5 / 0.6% on the three seeds where the whole-update screen alone gave 0.6 / 71.4 / 0.6%, with 13 honest isolations over 3 runs. The 15-client, α 0.5 cell repeats GPU batch 1 and gives the same whole-update numbers, so the server reproduces itself across jobs. P18 half refuted (see PREDICTIONS).
- **Honest isolations grow with n:** 4.3 per run at 15 clients, 14.7 at 30 (α 0.5, no attack). Diagnosis: the fixed gap gate (ratio ≥ 8) opens by chance more often with more scores: 18% at 15, 51% at 30, 81% at 50 for normal scores with no attacker. Logged gate-open rates in the no-attack runs agree (whole update 32% → 44%, critical layers 14% → 43%, from 15 to 30 clients). Proposed next experiment: a size-calibrated gate γ(n) at the 95th percentile of the null gap ratio (about 12, 19 and 28 at 15, 30 and 50 clients), calibrated on real honest rounds.

New charts: `docs/figures/phase6_isolation_rounds_n15.png` and `_n30.png` (cumulative honest isolations per round, `scripts/plot_phase6.py`). Report chapters 6.12 and 6.13 are updated.

## 2026-11-21 · Analysis: why raising the gap gate is not the fix; team code review; run plan for Phase 7

**The gap gate (GPU grid logs, no new runs).** For every round of the 15- and 30-client grid, the gap ratio of both union-screen signals was set against what the largest gap separated (`fig_gap_gate_tradeoff` in `scripts/plot_phase6.py`):

| Rounds | 15 clients: median / 95th percentile | 30 clients: median / 95th percentile |
|---|---|---|
| no attack (honest rounds, R3 with every signal) | 5.3 / 13.7 | 6.2 / 20.8 |
| backdoor, largest gap separates exactly the attackers (r3wc) | 8.6 / 24.5 | 14.1 / 33.1 |
| sign flip, ALIE, Min-Max, same | 62 / 571 | 129 / 500 |

![Gap ratios of honest rounds and of the rounds that split off the attackers](figures/phase6_gap_gate_tradeoff.png)

A gate at the honest 95th percentile (14 and 21) would remove most chance openings, and also about three quarters of the backdoor catches. Model poisoning is far above either threshold. The size-calibrated gate proposed in the previous entry is therefore expected to trade backdoor protection for fewer honest isolations, and is not run first. Report 6.12 is corrected.

**Team code (Topology-aware-FDL).**
- The attached "Updated FedHEP" changelog describes `topo_v4`: E = 3, cached Stage-2 local head, a Newton simplex for the head blend, root-head clustering with Hungarian ID alignment and a leave-one-out parent gate.
  - It is not on GitHub (latest commit 2026-11-12), so it cannot be run here yet.
  - Its own notes say the defended engine still runs the old round loop, and falsely isolated 14–15 of 15 clients at q = 0.4 (seed 42).
  - Its ablation finds K = 1 within 0.1–1 point of K = 3 at every α, as our 2.5 (parents always copy Global) predicts.
- The `oreh` package (2026-11-11/12) adds IPM (an ε-cosine variant of Xie et al.), an "adaptive cosine" attack and a delayed-onset attack against Defended FedHEP. Its K sweep (1–15 groups) moves accuracy by at most 1 point.
  - Their adaptive-cosine update reduces to $(1-2w)\mu$, a scaled reversed mean, since $\operatorname{sign}(\mu)\lvert\mu\rvert = \mu$.
  - IPM and delayed onset are not in RFL_Lab yet. They are candidates for the GPU after the benchmark.

**Literature read for this step:**
- BoBa (arXiv 2407.09658): compare clients only within groups of similar inferred data, because under non-IID honest outliers look like attackers.
- FedMAST (arXiv 2609.27760): seven structural evidence axes. Its benign false-positive rate is 24–29% under non-IID, the same weakness as ours.
- FedSurrogate (arXiv 2605.11122): already the source of our critical-layer signal. It rescues suspects with time-accumulated scores.

**Run plan: Phase 7, the peer reference (Acer, `configs/sweeps/acer_c10_peer.yaml`, prefix `x10_`, 24 runs, about 7–8 hours).**
- Each client is scored against the coordinate median of the third of clients whose class masks are most similar (Jaccard), instead of the global median (`plus.reference: peer`, report 6.15).
- Every run also logs the other reference's scores without acting (`plus.shadow_reference`), so the two are compared on identical updates.
- Setting: union screen without rewind, 15 clients, α 0.1 and 0.5, no attack and 3 backdoor attackers, seeds 42 / 123 / 7.
- Predictions P22–P25 were written before the runs.
- Charts: `python scripts/plot_phase7.py outputs` writes `docs/figures/phase7_peer_paired.png` and `phase7_peer_outcomes.png`.
- Tests: `tests/test_peer_reference.py`, 9 tests covering peer choice, the colluder limit, critical layers, and shadow runs being identical to plain runs.

## 2026-11-23 · Acer: FedHEP-Guard's first runs (x9, 100 rounds), Phase 7 refuted (x10), and why honest clients are isolated in whole groups

All 42 runs synced from the Acer (XPU): `acer_c9_final_durability` (18 runs, 100 rounds) and `acer_c10_peer` (24 runs, 30 rounds). Seeds 42, 123, 7.

**FedHEP-Guard over 100 rounds (x9).** D1, 3 attackers until round 50. These are the first runs of the full model: union screen + trunk-and-root rewind (`r3wc_tr`). Backdoor success at round 100, seeds 123 / 42 / 7:

| Model | Plain backdoor | Stealth backdoor | Accuracy, plain / stealth | Honest isolated, plain / stealth (3 runs) |
|---|---|---|---|---|
| FedHEP (no defense) | 67 / 75 / 77% | 67 / 73 / 77% | 43.06 / 43.51 | 0 / 0 |
| Union screen, no rewind | 0.3 / 0.4 / 0.6% | 0.5 / 1.6 / 0.4% | 43.47 / 42.30 | 8 / 16 |
| **FedHEP-Guard** | **0.3 / 0.3 / 0.3%** | 0.4 / 0.4 / **33.8%** | 41.66 / 43.96 | 18 / 10 |

![FedHEP-Guard over 100 rounds](figures/phase6_guard_durability.png)

- **The plain backdoor is held on every seed,** including seed 42, which defeated the root-head and whole-update screens (x6). The union screen isolates seed 42's attackers in rounds 3–4.
- **Stealth seed 7 got through FedHEP-Guard.** The attackers were isolated late, in rounds 15–18, and the rewinds reached back only to rounds 15–16. The poisoning from rounds 1–14 stayed in and grew to 33.8% after the attack ended (17.9% with the exit guard).
  - In the run without rewind, the same seed's attackers were caught in round 6. XPU runs are not bit-for-bit repeatable, so the two runs part ways early.
  - In the FedHEP-Guard run, an honest pair was isolated in round 7 and the model rewound to round 5. Whether that rewind delayed the catch cannot be told from one run.
  - One seed is not enough to say whether this is systematic. The Phase 8 durability runs repeat it.

**Phase 7: the peer reference is refuted (x10).** Charts: `figures/phase7_peer_paired.png`, `figures/phase7_peer_outcomes.png`.
- **On identical updates it separates worse** at α 0.1: AUROC 0.60–0.65 against 0.66–0.69 for the global median.
- **Acting on it:**
  - honest isolations rose: 4.0 → 7.0 per run at α 0.5, 0.3 → 0.7 at α 0.1;
  - backdoor success rose: 11.3 → 26.9% at α 0.1, and one α 0.5 seed reached 43.8%.
- **Likely reasons:**
  - A per-client reference is the median of only 5 peers. It is much noisier than the median of 15, so it adds more noise than the heterogeneity it removes.
  - At α 0.5 nearly every client holds nearly every class, so Jaccard similarities are almost tied and the peers are close to arbitrary.
- P22–P25 outcomes are in `PREDICTIONS.md`. The peer reference is dropped (report 5.4, 6.15).

**Why honest clients are isolated: whole parent groups.**
- At α = 0.5, about half of the union screen's honest isolations are a whole parent group isolated in one round. A "group" event means at least 3 honest members of one group in the same round.

  | Screen (GPU grid, α = 0.5) | Share of honest isolations in group events, 15 clients | 30 clients |
  |---|---|---|
  | union screen | 51% | 56% |
  | whole update alone | 53% | 73% |
  | FedHEP+ | 2–3% | 2–3% |
  | root head | 0% | 0% |

- On the Acer, x9's three mass isolations (rounds 13, 14 and 16) were exactly group 2, mostly group 2, and exactly group 1.
- **The cause:** the whole-update signal includes the personal heads (`fc2_parent`, `fc2_local`; the critical-layer signal leaves them out). Members of one parent train the same parent head, so as training goes on a group's updates drift away together.
  - The whole-update gap ratio grows from about 3 to about 20 over rounds 9–13.
  - The group's z-scores fall together until they all pass the cut.
- It also explains why mild skew is worse. At α = 0.5 the clients' own data differ little, so the group direction dominates.

![Whole-group isolations](figures/phase6_group_isolations.png)

**Run plan: Phase 8, the shared signal (Acer).** A new signal, `plus.signal: shared`, is the whole update without the personal heads; `shared_critical` is its union with the critical layers (report 6.16, diagram 18). Tests are in `tests/test_shared_signal.py`. Predictions P26–P29 were written before the runs.

| Sweep | Runs | Prefix | Approx. time | Purpose |
|---|---|---|---|---|
| `acer_c11_shared.yaml` | 21 | `x11_` | 7 h | no attack, sign flip, ALIE, Min-Max and backdoor at α 0.5; no attack and backdoor at α 0.1 |
| `acer_c11_control.yaml` | 3 | — | 1 h | the union screen under Min-Max, the one missing Acer control |
| `acer_c12_shared_durability.yaml` | 6 | `x12_` | 6 h | FedHEP-Guard with the shared signal, 100 rounds, both backdoors |

Controls already on the Acer: `x10_*__r3wc_shp`, `x8_f3__*__r3wc` and `x9__*__r3wc_tr`.

## 2026-11-23 · GPU server: D2 ladder, recovery and 100-round durability on CUDA; the 30-client grid complete; first 50-client runs

**Runs.** Merged from branch `pc`: `gpu_c4_d2` (`g2__`, 120 runs), `gpu_c5_recovery` (`c5__`, 36), `gpu_c6_durability` (`c6__`, 21, 100 rounds), the last 8 cells of `gg30_a05` (complete: 312) and 60 finished runs of `gg50_a01` (no attack and 5 sign flippers complete, ALIE partial). Large grid: 1,308 of 1,872 runs. The job was resubmitted on 2026-11-23 for the rest of the 50-client part. All CUDA, deterministic, 3 seeds.

**D2 on CUDA (report 7.2).**
- Honest isolations with no attack: FedHEP+ 8.7 per run; R3 gate 8 1.7, gate 12 1.0; whole update 1.7; critical layers 2.3. Matches the Mac's D2 (FedHEP+ 9.0, R3 1.0).
- ALIE and Min-Max: whole update and critical layers catch 12 of 12 each; R3 root head 9 and 12; FedHEP+ 0 and 0.
- Backdoor: 35–48% for every model; the whole update stops it on one seed (4.7%). The union screen was not in this batch.

![D2 ladder, GPU](figures/phase6_gpu_d2.png)

**Recovery on CUDA (report 7.3).** 30 rounds, backdoor every round, seeds 123 / 42 / 7:
- Root head: 32 / 70 / 68% without rewind (`g1__r3`), 18 / 63 / 47% with trunk-and-root rewind. Attackers caught in rounds 12–21. P8 not met again.
- Whole update: 0.6 / 71 / 0.6% without rewind, the same with any rewind. It catches by rounds 3–4 or not at all, so there is nothing for the rewind to undo.

**100 rounds on CUDA (report 7.3).** Backdoor until round 50, success at round 100, seeds 123 / 42 / 7:

| Model | Success | Mean | Accuracy | Honest isolated (3 runs) |
|---|---|---|---|---|
| FedHEP | 68 / 72 / 78 | 72.9 | 43.93 | 0 |
| L0 | 64 / 64 / 75 | 67.7 | 44.55 | 0 |
| FedHEP+ | 1.6 / 11 / 29 | 13.9 | 44.63 | 25 |
| R3 root head | 7 / 71 / 49 | 42.3 | 43.33 | 1 |
| R3 root head + rewind | 4 / 70 / 34 | 36.1 | 43.54 | 0 |
| R3 whole update | 0.5 / 52 / 0.7 | 17.8 | 42.87 | 15 |
| R3 whole update + rewind | 0.6 / 6.5 / 0.5 | 2.5 | 42.19 | 11 |

![100 rounds, GPU](figures/phase6_gpu_durability.png)

![Rewind per seed, GPU](figures/phase6_gpu_rewind.png)

- Same ranking as the Acer. Seed 42's whole-update runs are identical until the first rewind (triggered by an honest isolation) and then part ways; the rewind run caught all attackers in round 20, the other caught one in round 42.

**Grid updates (report 7.6).**
- 30 clients, α = 0.5, 9 backdoor attackers, union screen: 1.2 / 11.3 / 3.5% (mean 5.3%), not the 1.2% reported from one seed on 2026-11-21. All 9 attackers caught by rounds 3–8.
- 50 clients, α = 0.1, no attack: honest clients isolated per run, FedHEP+ 1.0, R3 root head 6.0 (all on seed 42), whole update 16.7, **union screen 22.0** (25 / 21 / 20 by seed, first isolations in rounds 3–6). 44% of the union screen's are whole parent groups. Accuracy: union 49.08, FedHEP+ 49.68, FedHEP 50.64, FLAME 39.92.

![Honest isolations by setting](figures/phase6_honest_isolation_summary.png)

**Correction.** The scorecard of 2026-11-23 (report 7.1) said FedHEP-Guard fixes honest isolations "under strong skew". That rested on the 15-client, α = 0.1 setting only. At 30 clients (α = 0.1) the union screen isolates 7.0 per run against FedHEP+'s 2.3, and at 50 clients 22.0 against 1.0. The scorecard, index and chapter 8 now say failure 1 is not fixed. At α = 0.1 the union screen's honest isolations at 15 and 30 clients are single clients, not groups, so cause 1 (the gap gate opening by chance, 81% of rounds at 50 clients) needs a fix of its own; the shared signal (Phase 8) only addresses cause 2.

With the 30-client grid complete, the report 8.2 figures were redrawn: the backdoor catches' median gap ratio at 30 clients is 16.1 (was 14.1 on 2026-11-21), and the whole update's share of whole-group honest isolations 74% (was 73%).

Predictions P2, P3 (at D2), P8, P9, P13 (on CUDA) and P18 (at 30 and 50 clients) have outcomes in `PREDICTIONS.md`.

## 2026-11-23 · Report reorganized (models, then results); the benchmark widened to every model and setting

**Report.** Chapters 2–5 now describe the models only: FedHEP, Defended FedHEP, FedHEP+ and FedHEP-Guard, each with what it adds, changes and removes, its diagram, formulas, the reason for each part, and its variants. Every result moved to chapter 6, which opens with the benchmark (6.1); the diagnostic results follow model by model (6.2–6.14). Ideas that did not work are chapter 7 and now include FedHEP+'s rejected variants (readmission, the cap, the full-population yardstick, 7.1). Open problems are chapter 8, the configuration reference chapter 9. The old-to-new section map is at the end of the index.

**Benchmark design** (`scripts/make_benchmark.py`, `configs/sweeps/bench_0…9_*.yaml`, GPU server only):
- 52 models: FedAvg, Multi-Krum, FedHEP, Defended FedHEP, FedHEP+, FedHEP-Guard and every variant ever run (taken from the configurations of every run in `outputs*/`), plus Median, Trimmed mean, Bulyan, FLAME, FLAME on updates and FLTrust. Left out: `sign_election`, a 4-run pilot that never reached the report.
- 8 conditions: no attack, sign flip, label flip, random noise, ALIE, Min-Max, backdoor, stealth backdoor; 20% attackers, robust rules told the true count. FedAvg and Multi-Krum cannot run ALIE, Min-Max or the stealth backdoor.
- 9 settings, every one ever tested: D1, D2, 30 clients α 0.5, 15 and 30 clients α 0.1, 50 clients α 0.1 and 0.5, 20 clients α 0.5, 15 clients α 0.05.
- 11,070 runs; runs are named like the large grid's, so its 20%-attacker runs (about 600) are skipped, not rerun (`tests/test_benchmark_spec.py` checks that those runs are the same experiments). About 9 days on four GPUs, in priority order: FedAvg family, D1, D2, then the rest.
- The old `bench_fedhep_family.yaml` and `bench_fedavg_family.yaml` (13 models, D1 and D2, never run) are replaced.

**Charts** (`scripts/plot_benchmark.py`): one overview per setting (every model × every condition: accuracy, backdoor success, detection F1, honest clients isolated) and one detail chart per setting and condition (adds attackers isolated, and in which round attackers and honest clients are isolated). A GPU run fills a cell when its configuration is the cell's, whatever its name. Already filled: D1 67 of 410 cells, D2 32, 30 clients α 0.5 40, 15 clients α 0.1 40, 30 clients α 0.1 40, 50 clients α 0.1 8; the rest are empty until the benchmark runs.

![Benchmark overview, D1 (partly filled)](figures/bench/overview_gg15_a05.png)

## 2026-11-24 · Acer: Phase 8 (the shared signal) refuted as a replacement; it cuts honest isolations but loses the backdoor on seed 7

**Runs** (Acer, XPU, 3 seeds): `acer_c11_shared.yaml` (21), `acer_c11_control.yaml` (3), `acer_c12_shared_durability.yaml` (6, 100 rounds). Shared union screen (`r3sc`: whole update without the personal heads, united with the critical layers) against the union screen (`r3wc`); controls `x10_*__r3wc_shp`, `x8_f3__*__r3wc`, `x9__*__r3wc_tr`, all on the Acer. Chart script: `scripts/plot_phase8.py`.

**Results.**
- α 0.5, honest isolations per run: no attack 2.3 against 3.8; sign flip 0 against 3.3; ALIE 0 against 4.7; Min-Max 1.0 against 2.0; backdoor 1.0 against 3.2. Overall 0.9 against 3.4. Whole-group events: one of 3 clients in 15 runs, against 1.2 isolated clients per run in such events.
- α 0.5, attackers: every sign-flip, ALIE and Min-Max attacker caught in round 3. Backdoor 0.5 / 0.3 / 78% (seeds 123 / 42 / 7); the union screen 0.4 / 0.2 / 0.5%.
- α 0.1: honest isolations 1.3 against 0.3; backdoor 35 / 23 / 25% against 0.3 / 11.5 / 22%.
- FedHEP-Guard over 100 rounds: plain backdoor 0.4 / 0.5 / 80% against 0.3 / 0.3 / 0.3%, honest isolations 2.0 against 6.0 per run, accuracy 44.18 against 41.66. Stealth 1.1 / 0.5 / 62% against 0.4 / 0.4 / 34%.

![Phase 8](figures/phase8_shared.png)

**Seed 7.** Without the personal heads the backdoor attackers scored z −2.1 to −2.6 in round 2 instead of −2.8 to −3.8, and the gap ratio was 7.6 instead of 10, so the gate (8) stayed shut. When it opened in rounds 5–6 their z was already inside the cut. The critical-layer half flagged them only in rounds 2–3. They were caught in round 25. The risk named before the runs (report 8.3, now 7.6) came true: the personal heads carry part of the backdoor signature as well as the group signature.

![Seed 7](figures/phase8_seed7.png)

**Decision.** The shared signal is not adopted; FedHEP-Guard keeps the whole-update signal. Its write-up moved to report 7.6. It stays in the benchmark (`shared`, `guard_shared`) and in the scale test `acer_c13_shared_scale.yaml` (P30–P32), which measures how much of the 30- and 50-client honest-isolation problem is whole-group (cause 2). P26, P27 and P29 refuted, P28 held (`PREDICTIONS.md`). Next candidate (report 8.4): keep the whole-update signal but require a client to stand out on the shared signal too, at a lower bar; evaluate such rules offline by logging both signals' scores on the same updates.

## 2026-11-24 · Acer: Phase 8 at 30 clients (P30, P32 refuted); 50-client runs stopped by an out-of-memory error, fixed

**Runs** (`acer_c13_shared_scale.yaml`, Acer, 30 clients, α 0.5, 3 seeds): union screen (`r3wc`) against the shared union screen (`r3sc`).

| Condition | Honest isolated per run: union | shared | In whole-group events: union | shared | Backdoor, seeds 123 / 42 / 7: union | shared |
|---|---|---|---|---|---|---|
| No attack | 6.0 | 7.3 | 1.0 | 1.3 | — | — |
| 6 backdoor attackers | 11.7 | 3.7 | 5.3 | 1.3 | 0.6 / 1.0 / 1.7% | 0.9 / 63 / 73% |

- No attack: the shared signal did not help; only 3 of the union screen's 18 honest isolations were whole groups, so on the Acer at 30 clients cause 1 (single clients, the gate opening by chance) dominates. On the GPU the same setting gave 14.7 per run, about half in groups.
- Backdoor: honest isolations fell by two thirds, but two seeds let the backdoor in (attackers caught in rounds 26–27). Same mechanism as seed 7 at 15 clients (report 7.6).
- P30 and P32 refuted; P31 pending.

**Crash.** The first 50-client run (`x13_n50a01__clean__r3wc_s42`) stopped in L0's nearest-neighbour mixing: `stack[near]` builds an (n, n − f, d) tensor, 50 × 40 × 1.7 M floats = 12.8 GB, more than the Acer's 13.4 GB GPU holds with the model loaded. The GPU server (32 GB) ran the same step for the large grid's 50-client runs. Fix in `src/rfl/defense/classic.py`: when the tensor would exceed half the accelerator's memory, it is built in blocks of rows; each row's mean is computed exactly as before (`tests/test_nnm_memory.py` checks bit-for-bit equality). On the GPU server nothing changes for any setting tested (12.8 GB < 16 GB), and on the CPU and the Mac there is no limit, as before.

## 2026-11-25 · Benchmark, first results (GPU server, interim)

**Progress.** Merged from `pc` (1,381 new runs). Benchmark: 1,758 of 11,070 runs (FedAvg family complete; D1 750 of 1,200; D2 274 of 1,200; the others only the large grid's reused runs). Large grid, 50 clients: 260 of 624. The job runs on 3 GPUs (GPU 0 is held by another user's job); D1, D2 and the grid advance together, so many cells have only 1–2 seeds so far. Charts redrawn (`python scripts/plot_benchmark.py outputs`).

**First readings (D1, cells with 3 seeds only).**
- Full FedHEP-Guard, no attack: 47.1%, 4.3 honest clients isolated per run (screen alone: 47.4%, 4.3). No rewind fired.
- Full FedHEP-Guard, sign flip: 44.6% against 45.8% for the screen (−1.4, −1.7, −0.5 by seed). Both caught every attacker in round 3 and isolated the same honest clients; the difference is the rewind after the round-3 catch. To be confirmed on label flip, noise and ALIE when they have 3 seeds.
- FedAvg: no attack 38.4%, sign flip 15.9%, noise 1.3%, backdoor 87.9%. Multi-Krum: 24.2% with no attack, 0.4% backdoor.

![Benchmark overview, D1 (interim)](figures/bench/overview_gg15_a05.png)

## 2026-11-25 · Acer: Phase 8 at 50 clients (5 of 6 runs)

`acer_c13_shared_scale.yaml`, 50 clients, α 0.1, no attack, Acer (with the blocked nearest-neighbour step). Union screen: 24 / 21 / 22 honest clients isolated (seeds 123 / 42 / 7), 27 of 67 in whole-group events, first isolations in round 3; accuracy 48.4% on average. Shared signal: 17 and 11 on seeds 123 and 42 (24 and 21 for the union screen on the same seeds), accuracy 49.2%. About 40% fewer: P31 (less than 60% removed) holds so far. The last run (shared, seed 7) did not complete: on the Acer the sweep and even its tmux session kept disappearing. The Acer's Intel GPU has no memory of its own and shares the machine's 14 GB, so the nearest-neighbour blocks sized at half of the GPU's reported 13.4 GB starved the whole machine. The block budget on XPU is now an eighth (`classic._gather_budget`); results are unchanged, since each row is computed the same way in any block size (`tests/test_nnm_memory.py`). CUDA keeps half of its own memory.

## 2026-11-25 · Acer: Phase 8 at scale complete (P31 held)

Last run (`x13_n50a01__clean__r3sc_s7`): 17 honest clients isolated, 49.68% over the three seeds. Union screen 22.3 per run (27 of 67 in whole-group events, 40 single), shared union screen 15.0 per run (13 of 45 grouped, 32 single). The shared signal removed a third of the honest isolations, half of the grouped and a fifth of the single ones. Conclusion of Phase 8 at scale: whole-group isolations (cause 2) are a minority at 30 and 50 clients; the gap gate opening on honest outliers (cause 1) is the main cause, so the next fix targets the gate (report 8.3, 8.4). P30 and P32 refuted, P31 held.

## 2026-11-25 · Offline replay of the union screen on 196 GPU runs; the high-side gate; literature addendum

**Replay.** `scripts/replay_screen.py` rebuilds FedHEP-Guard's screen decisions from the logged scores of every GPU union-screen run (`gg*__r3wc_s*`, 196 runs); it reproduces the real isolations in 195 (one differs in round 29).

- Who is isolated: sign-flip, ALIE and Min-Max attackers by both signals in 88% of cases, in round 3, at gap ratios around 130; backdoor attackers mostly low on both signals (75%), round 6, gap ratio 11; honest clients by one signal in 80–85%, with mixed signs in about half, rounds 8–12, gap ratio 11–14.
- The gap gate opens as often in backdoor rounds as in attack-free rounds (15 clients 15–28% against 17–19%; 30 clients about 40% against 30–35%; 50 clients 43–55% against 40–49%), and in 93–100% of model-poisoning rounds.
- Per-round AUROC of backdoor attackers against honest clients, whole update: two-sided 0.82 / 0.81 / 0.65 at 15 / 30 / 50 clients; low side only 0.93 / 0.84 / 0.73; low side smoothed over rounds 0.96 / 0.85 / 0.81.
- Replayed rules: high side only at gap ratio 20 gives honest isolations 2.3 / 8.8 / 10.6 per run (now 3.0 / 10.8 / 23.6) and backdoor catches of at least 68 / 72 / 43% (now 70 / 80 / 57%), ALIE 97%. Every rule tried trades honest isolations against backdoor catches.

![Separability](figures/replay_separability.png)

![Replayed rules](figures/replay_rules.png)

**New option and sweeps.** `plus.high_gate` (default 0 keeps the previous screen; `tests/test_high_gate.py`). `acer_c14_high_gate.yaml` (21 runs) and `acer_c14_control.yaml` (6 runs), checked against the Acer controls' configurations (same settings except `high_gate`; ALIE z 0.43 and Min-Max with colluder knowledge, as in `x8_f3`/`x11`). Predictions P33–P36.

**Literature.** `LITERATURE_REVIEW.md` addendum: temporal accumulation before deciding (FLDetector, FLTracer), distribution-aware voting (BoBa), learned separation (FLBuff), server-side synthetic data (SafeFL, related to SD-CSFL).

## 2026-11-26 · GPU benchmark: D2 complete; why seed 42 escapes at D2; the rewind fires on honest isolations; replay of a lower low-side gate

**Branch incident.** `runner_sync.sh pc` was run on the Mac: it renamed the Mac's `main` to `pc` and force-pushed the Mac's history over GitHub's `pc`, replacing the GPU server's commit `b167386d` (1,515 new runs). The commit was still on the Mac as the old `origin/pc`; the Mac's branch was renamed back to `main` and `b167386d` merged (only `outputs/` changed). `runner_sync.sh` now refuses to run on a `main` checkout (OPERATIONS.md, section 4). The GPU server's next `runner_sync.sh pc` restores `pc` on GitHub.

**Benchmark: 3,287 of 11,502 runs** (GPU server, 30 rounds, seeds 42 / 123 / 7). D2: all 410 cells of the first 52 models with 3 seeds. D1: 990 of 1,230 runs. 30 clients α 0.5: every cell, mostly one seed (preliminary).

- D2 accuracy: every screened FedHEP-server model 51–55% under every attack, except random noise against R3 gate 8 / 12 (41.6 / 41.2%) and R3 with a rewind (49.6%). FedHEP: ALIE 55.0%, Min-Max 52.4%, sign flip 43.0%, noise 11.2%. FLAME 46.0% with no attack; Multi-Krum 17.6%; FedAvg noise 0.7%.
- D2 backdoor, seeds 42 / 123 / 7: FedHEP-Guard plain 39 / 1 / 1%, stealth 41 / 1 / 0%; its screen 40 / 1 / 47%, 41 / 1 / 1%; FedHEP+ whole update, no regroup (`plus_w`) 0 / 18 / 0%, 0 / 19 / 0%; FLAME 0 / 1 / 0%, 1 / 3 / 0%; Bulyan 0 / 12 / 0%, 1 / 31 / 0%; FedHEP+ 38 / 46 / 44%.
- Seed 42 at D2 (`gg20_a02__{backdoor4,stealth4}__guard_s42`): the four attackers have the four lowest whole-update z in rounds 2, 5 and 6 (−2 to −7; lowest honest −1.9), but the gap ratio is 3.5–7.5 in every round but round 2, so the gate (8) stays shut; plain: one attacker isolated in round 9; stealth: none. `plus_w` (no gate) isolates them in rounds 3–4.
- The rewind fires after every isolation, honest or not: 1–4 times per run with no attack at D2, 0 / 4 / 2 at D1 (seeds 7 / 42 / 123; this corrects the 2026-11-25 note "no rewind fired"), 8 at 30 clients (seed 123). FedHEP-Guard against its screen at D2: −1.6 (no attack), −1.4, −1.8, −1.4, −0.8, −1.8, −1.8, −1.1 points (sign, label, noise, ALIE, Min-Max, backdoor, stealth). At 30 clients, seed 123, no attack: 36.8% against 43.3%.
- D1: FedHEP-Guard plain backdoor 0.0 / 0.0% (2 seeds); stealth 1% (seed 42) and 81% (seed 7: no attacker isolated by it or its screen). `plus_w`: 0 / 0%, 0 / 1%.
- Honest isolations per run, no attack: D2 FedHEP-Guard 5.0, screen 3.7, FedHEP+ 8.7, `plus_w` 3.0, R3 1.7; D1 4.3, 4.3, 2.7, 5.0, 1.3; 30 clients (preliminary) 18.0 (1 seed), 14.7, 4.3, 8.3, 0.7.
- The four benchmark predictions of 6.1: 1 half refuted, 2 half held, 3 held so far, 4 answered (report 6.1, "Outcomes so far").

![Benchmark overview, D2](figures/bench/overview_gg20_a02.png)

**Replay on 220 runs** (the 196 grid runs plus the benchmark's D1 and D2 union-screen runs; 218 reproduced exactly, two differ by one isolation each). Per-round AUROC of backdoor attackers against honest clients at D2: two-sided 0.94, low side 0.98, low side smoothed 0.99. A grid of 24 replayed rules (low-side gate 0 / 4 / 6 / 8, cut 1.5 / 2.0 / 2.5, high side at 8 or 20): low-side gate 6 with the high side at 20 gives honest 3.2 / 3.0 / 10.2 / 15.4 per run (15 / 20 / 30 / 50 clients; now 3.0 / 3.7 / 10.8 / 23.6) and backdoor catches of 83 / 96 / 79 / 52% (now 68 / 54 / 81 / 57%); ALIE 87% at 15 clients, 100% elsewhere; Min-Max 100%. It catches the attackers of D1 stealth seed 7 (round 4) and D2 seed 42 (round 3). Chosen on the same runs: live test needed.

![Replayed rules](figures/replay_rules.png)

**New benchmark models and sweep.** `r3wc_g6h20` and `guard_g6h20` (`plus.gap_gate: 6`, `plus.high_gate: 20`, without and with the rewind) added to `scripts/make_benchmark.py` (54 models, 11,502 runs); `gpu_c8_gates.yaml` runs them in D1 and D2 first (96 runs, same names as the benchmark; `tests/test_benchmark_spec.py`). Predictions P37–P40.

## 2026-11-26 (afternoon) · Acer c14, the high-side gate: P33, P34, P36 held, P35 refuted; benchmark Best rows and ranking

**Acer c14** (`acer_c14_high_gate.yaml`, XPU, 30 rounds, 18 of 21 runs; the 50-client backdoor runs are still running). Union screen with `plus.high_gate: 20` (`x14_*__r3wc_hg20`) against the Acer union-screen controls (`x8_f3__*__r3wc`, `x10_a05__*__r3wc_shp`, `x11_a05__minmax3__r3wc`, `x13_n50a01__clean__r3wc`). Seeds 42 / 123 / 7.
- 50 clients, α 0.1, no attack: 19 / 6 / 12 honest isolated (mean 12.3) against 22.3; accuracy 50.4% against 48.4%. **P33 held.**
- 15 clients, no attack: 1 / 0 / 6 (2.3) against 3.8. **P36 held.**
- ALIE and Min-Max: 9 of 9 each, rounds 3 (Min-Max seed 7: round 7). **P34 held.** Honest isolations 5.3 and 3.3 (union screen 4.7 and 2.0).
- Plain backdoor: 0.4 / 0.5 / 1.7%, attackers caught in rounds 4 / 3 / 6. **P35 refuted** (seed 7 at 1.7%).
- Stealth backdoor: 0.4 / **71.1 / 57.4%**; seed 123: two of three attackers caught in rounds 18 and 23; seed 7: all three in round 13. Union-screen control not run yet (`acer_c14_control.yaml`).
- Why the stealth backdoor got through: the attackers are on the low side (whole-update z −1.5 to −5.3 from round 2); the gap ratio drops below 8 every second or third round (4–7.4), resetting the 3-round streak. Replaying the union screen's own rule on these logs gives the same isolations, so the high-side gate did not cause it. Replaying the low-side gate of 6 (high side 20) isolates every attacker in round 3 (seed 123) and 6 (seed 7): a first out-of-sample check of the rule chosen on the GPU runs, still offline.

![Acer c14](figures/acer_c14_high_gate.png)

**Next on the Acer:** finish c14 and `acer_c14_control.yaml`, then `acer_c15_low_gate.yaml` (the same 6 conditions at 15 and 50 clients with `plus.gap_gate: 6`, 18 runs, paired with c14 by seed; P41–P43).

**Benchmark charts.** Each overview chart ends with a Best row naming the best model of each column (accuracy and F1 highest; backdoor success and honest isolations lowest, the latter among models that isolate at least half of the attackers), with the best cells outlined. A ranking chart closes report 6.1 (`docs/figures/bench/ranking.png`): every model complete in a setting is scored by how many percentage points it is behind that setting's best model on worst accuracy under attack, highest backdoor success and honest clients left out per round with no attack, averaged with equal weights over the three metrics and the settings (D1, D2, 30 clients α 0.5 so far; a setting counts once half of the models are complete). Top so far: FedHEP+ with the whole update and no regrouping 11.7, R3 head gap 12.7, shared union screen 13.3, union screen 14.1, FedHEP-Guard with shared signal 14.4, FedHEP-Guard 15.1, FLAME 15.6. The order of the top seven is within 4 points and not settled.

![Benchmark ranking](figures/bench/ranking.png)

## 2026-11-26 (evening) · Acer c14 complete: the union screen caught the stealth backdoor on every seed; honest isolations are persistent offsets; new attacks, readmission and four new sweeps

**Acer c14 complete** (`acer_c14_high_gate.yaml` 21 runs, `acer_c14_control.yaml` 6 runs; XPU, 30 rounds, seeds 42 / 123 / 7).
- Stealth backdoor, 15 clients: union screen (control) 0.5 / 0.7 / 1.0%, every attacker isolated in rounds 4 / 3 / 6; high-side gate 0.4 / 71.1 / 57.4%. **Correction to this afternoon's entry:** the high-side gate's rule is not what differs. Replaying the union screen's rule on the high-gate logs gives the same late isolations (rounds 13–23), and replaying the high-gate rule on the control's logs gives the control's (rounds 3–6). The runs diverge from round 2 because the high-side gate changes which honest clients are left out each round; on one path the low-side gap gate (8) opens in time, on the other it does not. The cause is the gate's fragility, as on the GPU (union screen, D1 stealth seed 7: 81%).
- 50 clients, α 0.1, backdoor: union screen 28.7 / 30.8 / 19.3%, high-side gate 30.6 / 30.8 / 15.8%; 16 of 30 attackers caught by both; honest isolated 16.3 against 11.7 per run.

![Acer c14](figures/acer_c14_high_gate.png)

**Experiment 1 of the literature review (offline, `scripts/diag_honest_null.py`, 20 GPU union-screen runs with no attack):**
- Lag-1 autocorrelation of an honest client's whole-update z: median 0.80–0.87 in every setting (critical layers 0.27–0.45).
- The screen's rule replayed with each round's scores dealt to the clients at random (20 shuffles) isolates 0.3–4.3 per run against 1.7–26.0 on the real logs (50 clients α 0.1: 3.3 against 22.0). Honest isolations come from persistent offsets, not multiple testing.
- Isolated honest clients' mean rank within their run: label entropy 0.35–0.66, data size 0.16–0.63 (0.5 = average): not the most skewed or the smallest.

![Persistent offsets](figures/honest_null.png)

**Self-referenced z (offline replay, 220 GPU runs; scratch analysis, not a script):** each client's z minus its own median so far, capped at 1 / 1.5 / 2. No attack, honest per run at 15 / 20 / 30 / 50 clients: 1.5 / 2.3 / 5.7 / 11.2 (cap 1) against 3.0 / 3.7 / 10.8 / 23.6. Backdoor attackers caught: 41 / 42 / 45 / 18% (cap 1) against 68 / 54 / 81 / 57% (lower bounds). Poisoning attackers caught: 92–100%, unchanged. Combined with the gate of 6 / 20: honest 1.3 / 1.3 / 6.5 / 11.8, backdoor 53 / 58 / 44 / 15%. Report 8.2.

**New code** (tests: `tests/test_attack_strength.py`, `tests/test_readmission.py`):
- Attacks: `attack.kind: ipm` with `attack.ipm_epsilon` (Xie et al.: −epsilon × the observed mean); Min-Max `attack.perturbation: std | unit | sign` (Shejwalkar & Houmansadr; default std, as before).
- Attack schedules for the FedHEP family: `attack.start_round` (sleeper) and `attack.on_rounds` / `attack.off_rounds` (on-off), beside the existing `stop_round`.
- Readmission by sentence: `plus.sentence` (rounds an isolated client stays out; evidence reset on return), `plus.max_strikes` (the isolation that reaches it is permanent), `plus.probation_patience` (patience for returned clients). Refused together with `plus.readmit` or a rewind.

**New sweeps** (predictions P44–P56):
- GPU `gpu_c9_attack_strength.yaml` (384 runs): D1 and D2; ALIE z 1 / 1.5 / 3, IPM epsilon 0.5 / 2 / n, Min-Max unit and sign; FedHEP, Defended, FedHEP+, union screen, FedHEP-Guard, FLAME, Bulyan, Median.
- GPU `gpu_c10_assumed_f.yaml` (81 runs): L0, union screen and FedHEP-Guard assuming no attackers; D1, D2, 30 clients; no attack, sign flip, backdoor.
- Acer `acer_c16_readmission.yaml` (60 runs) and `acer_c16b_readmission_n50.yaml` (6 runs): permanent isolation, Phase 3b readmission, a 5-round sentence with normal or 1-round probation patience; no attack, plain, sleeper (from round 10), on-off (4 on, 6 off) and on-off (2 on, 1 off: never 3 bad rounds in a row, so the patience rule can never fire; found by reading the code, P56) backdoor; and 50 clients α 0.1 with no attack.

## 2026-11-26 (night) · The rest of the attack suite; a presence test on smoothed scores fails offline; GPU queue estimate

**New attacks** (`rfl.attacks.adaptive`, tests in `tests/test_attack_strength.py`), from the literature review Part 3:
- `min_sum`: Min-Sum (NDSS21 official code's bound: the attacker's summed squared distance to the observed updates at most the smallest such sum among them), with the three perturbation directions.
- `fang_trim`: Fang et al.'s trimmed-mean attack written for update deltas, per attacker and coordinate, opposite to the honest direction; full knowledge (`omniscient`: just past the honest extreme, b = 2) or partial (`colluders`: mu ± [3, 4] sigma of the colluders' updates).
- `poisonedfl`: c |g| ⊙ s, g the last global update, s a random sign vector fixed for the run, c = 8. Simplifications, stated in the code: c is not lowered (the paper's test needs 50 rounds), and the attackers' own share of g is not removed.
- `xfed`: each attacker moves its own update by mu against its direction, mu = median + 4 MAD of the norms of the last 8 global updates (XFED's uv variant).
Round 1 has no history, so PoisonedFL and XFED attackers send clean updates then.

**Offline replay: a GMM presence test on smoothed scores** (220 GPU union-screen runs; scratch analysis). Per signal, EMA (0.7) of each client's z, a 2-component Gaussian mixture, open if the means are at least min (or max) of the two standard deviations apart and the smaller component holds 2 or more clients.

| Gate | Honest per run, no attack (15 / 20 / 30 / 50 clients) | Backdoor attackers caught | Poisoning attackers caught | Gate open in no-attack rounds |
|---|---|---|---|---|
| gap ratio ≥ 8 (now) | 3.0 / 3.7 / 10.8 / 23.6 | 68 / 54 / 81 / 57% | 100 / 93 / 100 / 100% | 33 / 31 / 56 / 69% |
| GMM, ≥ min sd | 6.8 / 6.7 / 16.5 / 31.8 | 98 / 96 / 83 / 70% | 100 / 95 / 99 / 100% | 98 / 100 / 100 / 100% |
| GMM, ≥ max sd | 6.7 / 6.7 / 16.2 / 30.4 | 98 / 96 / 74 / 63% | 100 / 95 / 99 / 100% | 98 / 100 / 100 / 100% |

Smoothing turns the persistent honest offsets into a second mode, so the mixture sees two groups in almost every round. Not built live. Report 8.2.

![Replayed rules](figures/replay_rules.png)

**New sweep:** GPU `gpu_c11_attack_suite.yaml` (384 runs, D1 and D2, the 8 models of `gpu_c9`): Min-Sum, Fang full and partial, PoisonedFL, XFED, sign flip in 2-round bursts, sign flip from round 10, backdoor in 2-round bursts. Predictions P57–P61.

**GPU queue** (OPERATIONS.md): 1,515 runs in the 24 hours to 2026-11-26 08:39; then 8,154 runs left in the running job (361 of the 50-client grid, 7,793 benchmark), about 7.5 days at that pace in client-runs, so done around 2026-12-03 or 04; then 1,281 more after the update (432 benchmark runs of the two new models, of which `gpu_c8` holds 96, and 849 in `gpu_c10`, `gpu_c9`, `gpu_c11`).

## 2026-11-27 · Acer c15 (low-side gate 6): the stealth backdoor is held on every seed, honest isolations are not reduced (P41, P43 held, P42 refuted); GPU benchmark at 5,106 runs, 30 clients α 0.5 complete

**Acer c15** (`acer_c15_low_gate.yaml`, 18 runs, XPU, 30 rounds, seeds 42 / 123 / 7): union screen with `plus.gap_gate: 6`, `plus.high_gate: 20` (`x15_*__r3wc_g6h20`), paired with c14 and the union-screen controls.

| Condition | Honest isolated per run: union screen / high-side gate (c14) / gate 6 + high side 20 (c15) | Backdoor success, seeds 42 / 123 / 7 (c15) | Attackers caught (c15) |
|---|---|---|---|
| 15 clients, no attack | 3.8 / 2.3 / **5.3** (5, 6, 5) | | |
| 15 clients, ALIE | 4.7 / 5.3 / 5.3 | | 9 of 9, round 3 |
| 15 clients, Min-Max | 2.0 / 3.3 / 2.0 | | 9 of 9, rounds 3, 3, 7 |
| 15 clients, backdoor | 3.2 / 4.3 / **0.3** | 0.4 / 0.5 / 0.5% | 9 of 9, rounds 3–6 |
| 15 clients, stealth backdoor | 4.7 / 5.0 / 3.3 | **0.4 / 0.5 / 0.3%** (c14: 0.4 / 71 / 57%) | 9 of 9, rounds 3–4 |
| 50 clients, α 0.1, no attack | 22.3 / 12.3 / **21.3** (21, 23, 20) | | |

P41 held, P43 held, P42 refuted (the replay on GPU logs had predicted 3.2 and 15.4 honest isolations). Accuracy within a point of the union screen. The low gate fixes the stealth escape; it does not reduce honest isolations, because the persistent honest offsets act in the extra rounds it opens. Report 8.2.

![Acer gates](figures/acer_gates.png)

**GPU benchmark: 5,106 of 11,502 runs** (GPU pushes of 2026-11-27 15:25; 1,827 new GPU runs). 30 clients α 0.5 complete (410 cells, 3 seeds); 15 clients α 0.1 every cell (156 with 3 seeds, 254 with 1); 30 clients α 0.1 211 cells; 50 clients 202 cells.
- 30 clients α 0.5: union screen backdoor 1 / 1 / 2%, stealth 1 / 1 / 1%; FedHEP-Guard 1 / 0 / 1%, 1 / 1 / 0%; both isolate every attacker of every attack. FLAME and Bulyan hold the backdoor (≤ 2%) at 38.3% and 41.0% with no attack. FedHEP+ whole update: stealth 43 / 53 / 1%. FedHEP+ and R3: 45–67%.
- The rewind with no attack at 30 clients: FedHEP-Guard 39.1% against 43.3% for its screen (3 seeds; replaces the one-seed −6.5); 1.9–5.1 points under every attack. Honest isolations 15.7 against 14.7.
- 15 clients α 0.1 (preliminary): FedHEP-Guard and its screen 60.1–60.2% with no attack (FedHEP 61.1%), 1.7 honest isolations per run, backdoor 35% (one seed); FedHEP+ whole update 0% (one seed); FLAME 0–2% at 49.8%.
- Ranking over D1, D2, 30 clients α 0.5 and 15 clients α 0.1: FedHEP+ whole update, no regroup 7.7; R3 head gap 13.8; FedHEP-Guard 13.8; union screen 13.9; peer reference 14.1; FLAME 16.2.

![Benchmark overview, 30 clients α 0.5](figures/bench/overview_gg30_a05.png)

![Benchmark ranking](figures/bench/ranking.png)

The offline replay was redrawn with 231 runs (the 15-client α 0.1 benchmark runs added; 227 reproduced exactly); no number in report 8.2 moves by more than 3 points.

## 2026-11-27 (evening) · Literature review Part 4; the global step becomes a plain mean at 50 clients; sweep gpu_c12

**Literature review Part 4** (`docs/LITERATURE_REVIEW.md`): group-level flags passed to clients, several attack types at once and defense-aware attacks, judging clients by the effect of their update, personalization as a defense. Its conclusion: every setting of the geometric screen tried so far (gates, self-reference, smoothing, shuffling) trades honest isolations against backdoor catches along one curve, because persistence is what catches backdoor attackers and what isolates honest outliers; a different kind of evidence is needed (per-class effect on a probe, alignment across unrelated clients, or personalization that makes a wrong flag cheap).

**Shuffle check** (offline, 231 GPU runs): dealing each round's scores to the clients at random drops attacker catches to 1–5% (backdoor 65 / 54 / 83 / 57% → 2 / 1 / 3 / 5% at 15 / 20 / 30 / 50 clients; poisoning 93–100% → 2–3%). The shuffle is a diagnostic of persistence, not a defense.

**The shrinking assumed attacker count** (code: `f = global_f − len(excluded)` in `fedhep_plus_server.py`; logs): union screen, 50 clients, α 0.1, backdoor.

| Run | f reaches 0 in round | attackers isolated by then | honest isolated by then | attackers isolated at the end | backdoor |
|---|---|---|---|---|---|
| GPU `gg50_a01__backdoor10__r3wc_s42` | 10 | 5 | 10 | 5 | 28.3% |
| GPU `gg50_a01__backdoor10__r3wc_s7` | 6 | 6 | 5 | 9 | 18.8% |
| Acer `x14_n50a01__backdoor10__r3wc_s123` | 12 | 3 | 8 | 4 | 30.8% |
| Acer `x14_n50a01__backdoor10__r3wc_s42` | 7 | 2 | 9 | 5 | 28.7% |
| Acer `x14_n50a01__backdoor10__r3wc_s7` | 6 | 6 | 5 | 7 | 19.3% |

From then on the global step is a plain mean with 4–8 attackers still in. **New sweep** `gpu_c12_fixed_f.yaml` (36 runs): union screen and FedHEP-Guard with `plus.global_f_fixed: true`, 50 clients α 0.1 and 0.5, no attack, backdoor, stealth backdoor. Predictions P62–P63.

## 2026-11-28 · Acer c16 readmission (interim, 37 of 60 runs): a sentence brings honest clients back (+1.6 to +2.3 points where they were isolated); only a 1-round probation keeps a returning backdoor out; sleepers beat readmission

**Runs:** `acer_c16_readmission.yaml`, XPU, 15 clients, α 0.5, 3 attackers, 30 rounds, seeds 42 / 123 / 7; done: no attack, plain backdoor and sleeper backdoor (from round 10) for the four models, except the 1-round-probation sleeper (1 of 3 running). Script `scripts/plot_c16.py`.

| Model | No attack: honest isolated at the end (per seed) | No attack: accuracy minus permanent isolation, same seed | Plain backdoor (seeds 42 / 123 / 7) | Sleeper backdoor |
|---|---|---|---|---|
| r3wc (permanent) | 8 / 0 / 5 | 45.2 / 47.6 / 45.0% (corrected 2026-11-28: first written in the wrong seed order as 47.6 / 45.1 / 45.0) | 0.5 / 0.5 / 1.3% | 0.3 / 5.5 / 69.1% |
| r3wc_ra (3b) | 5 / 1 / 6 | +3.2 / −1.1 / +1.6 | 1.7 / 9.5 / 54.0% | 53.3 / 69.2 / 76.1% |
| r3wc_s5 | 0 / 0 / 0 | +2.3 / −0.9 / +1.6 | 0.5 / 2.0 / 72.1% | 47.2 / 67.8 / 75.7% |
| r3wc_s5p1 | 5 / 0 / 5 | +0.9 / +0.3 / +1.9 | 0.5 / 1.4 / 0.6% | running |

- 5-round sentence, no attack: every honest client isolated (6 / 1 / 1) came back and was not isolated again.
- 5-round sentence, plain backdoor: the 3 attackers came back on every seed (isolated in rounds 3–4, back 5 rounds later); on seed 7 they got the backdoor in (72.1%).
- 1-round probation: every returning attacker isolated again on its first bad round; returned honest clients too: 10 of the 11 honest clients isolated on seeds 42 and 7 were isolated again, several in their first round back (seed 7, client 13: z −7.6 on return).
- Sleeper: permanent isolation caught the attackers in rounds 7–12 (seed 42; one before the attack began), 14–15 (seed 123) and 26 (seed 7).
- Predictions: P51 held, P53 refuted for the probation variant (held for the plain sentence), P55 held; P52, P54, P56 pending.

![Readmission](figures/acer_readmission.png)

## 2026-11-28 · Acer c16 readmission, complete (66 runs): no rule, permanent or readmitting, keeps out a 2-on-1-off or a sleeper backdoor; a sentence adds about 1 point with no attack

**Runs:** `acer_c16_readmission.yaml` (60) and `acer_c16b_readmission_n50.yaml` (6), XPU, 30 rounds, seeds 42 / 123 / 7. 15 clients, α 0.5, 3 attackers; 50 clients, α 0.1, no attack, against `x13_n50a01__clean__r3wc` (acer_c13). Script `scripts/plot_c16.py` (now with the on-off conditions and a 50-client panel); numbers in `docs/results/acer_c16.json`. Model behind every number: the union screen (`r3wc`) with the isolation rule named in the row.

Backdoor success, seeds 42 / 123 / 7 (attackers isolated at the end, per seed):

| Model | Plain | Sleeper (from round 10) | On-off, 4 on, 6 off | On-off, 2 on, 1 off |
|---|---|---|---|---|
| r3wc (permanent) | 0.5 / 0.5 / 1.3% (3, 3, 3) | 0.3 / 5.5 / 69.1% (3, 3, 3) | 0.4 / 0.5 / 33.4% (3, 3, 1) | 0.7 / 68.8 / 77.4% (3, 0, 0) |
| r3wc_ra (3b) | 1.7 / 9.5 / 54.0% (2, 2, 3) | 53.3 / 69.2 / 76.1% (0, 0, 3) | 2.8 / 0.4 / 17.0% (0, 1, 0) | 41.2 / 64.2 / 78.2% (0, 2, 0) |
| r3wc_s5 | 0.5 / 2.0 / 72.1% (3, 3, 3) | 47.2 / 67.8 / 75.7% (3, 1, 2) | 0.5 / 42.6 / 7.1% (3, 0, 2) | 61.4 / 69.1 / 77.5% (0, 0, 0) |
| r3wc_s5p1 | 0.5 / 1.4 / 0.6% (3, 3, 3) | 0.6 / 54.1 / 73.3% (3, 3, 3) | 0.5 / 2.6 / 59.6% (3, 3, 0) | 31.6 / 67.0 / 77.6% (1, 1, 0) |

No attack, accuracy per seed (honest clients isolated at the end):

| Model | 15 clients, α 0.5 | 50 clients, α 0.1 |
|---|---|---|
| r3wc (permanent) | 45.2 / 47.6 / 45.0%, mean 45.9 (8, 0, 5) | 48.5 / 47.9 / 48.9%, mean 48.4 (21, 24, 22) |
| r3wc_ra (3b) | 48.4 / 46.6 / 46.6%, mean 47.2 (5, 1, 6) | not run |
| r3wc_s5 | 47.5 / 46.7 / 46.6%, mean 47.0 (0, 0, 0) | 49.2 / 49.9 / 50.2%, mean 49.8 (19, 23, 18; ever 27, 26, 21) |
| r3wc_s5p1 | 46.1 / 48.0 / 47.0%, mean 47.0 (5, 0, 5) | 49.4 / 49.3 / 49.9%, mean 49.5 (29, 17, 24; ever 31, 21, 25) |

- **Timing beats the screen with or without readmission.** The 2-on-1-off backdoor isolated no attacker on seeds 123 and 7 under permanent isolation (68.8 / 77.4%), and every readmission rule did worse or the same. The sleeper got 69% on seed 7 under permanent isolation (caught in round 26).
- **The 2-on-1-off schedule (counted from round 0) clears in rounds 2, 5, 8, …** Under permanent isolation on seed 42, the attackers were isolated in rounds 6, 8 and 11 because their clean-round scores stayed below the cut: attacker 0's critical-layer z was −6.1 in clean round 5, attacker 9's whole-update z −1.6 in round 8, attacker 11's −3.5 in round 11. On seed 123 the clean-round scores were mostly above the cut (round 5: −0.7 / −1.1 / −2.2 whole, −1.3 / 0.7 / 0.4 critical). Cause of the difference not known; not tested.
- **50 clients, no attack: a sentence adds about 1 point** (+1.4 plain, +1.1 with probation; all three seeds higher with each) but ends with about as many honest clients isolated (20.0 and 23.3 against 22.3): most returned clients are isolated again and reach the 2-strike limit.
- **Caveats:** 3 seeds per arm; seed-to-seed spread about 1 point. The 50-client control is from an earlier Acer sweep with the same configuration and seeds, run before the readmission code was added.
- **Predictions:** P52 refuted, P54 held, P56 refuted (its "never isolated" clause failed on seed 42; its success clause held, 2 of 3 seeds at 20% or more).

![Readmission](figures/acer_readmission.png)

## 2026-11-28 · Fixes for every failure found so far, and the mixed-attack suite: code, offline replay, sweeps queued (no live result yet)

**Asked:** build every experiment that targets a failure found earlier. **No improvement has been established live yet**: the candidates so far each fixed one failure and opened another (high-side gate: fewer honest isolations, but the stealth backdoor through; low-side gate: stealth caught, honest isolations back; sentence: honest clients back, attackers too).

**New code** (all off by default; tests `tests/test_screen_fixes.py`, `tests/test_mixed_attack.py`):

| Failure (where found) | Fix | Key |
|---|---|---|
| A clean round resets the 3-round streak: 2-on-1-off backdoor never isolated on 2 of 3 seeds (Acer c16) | 3 bad rounds in any 5 | `plus.isolation_window: 5` |
| Every isolation, honest too, fires the rewind (−4.2 points at 30 clients, no attack) | rewind only for two-signal isolations (both signals' gated z < −1.5 in one of the last 5 rounds) | `plus.rewind_agree` |
| A sentence lets attackers back (Acer c16) | sentence only for single-signal isolations | `plus.sentence_single` |
| f reaches 0 at 50 clients by rounds 6–12 | f never below half its starting count | `plus.global_f_floor: 0.5` |
| Only one attack type per run so far | attacker subgroups with their own attack and first round | `attack.kind: mixed`, `attack.mix` |

**Offline replay** (`scripts/replay_fixes.py`; union-screen logs, 225 GPU and 15 Acer runs; real-run trajectory, so optimistic once before):
- 2-on-1-off backdoor (Acer, 9 attackers): screen now 3 caught, window 4, gate 6 / 20 4, both 8.
- D2 backdoor and stealth: 54% caught now, 96% with gate 6 / 20 (with or without the window).
- Honest isolations with no attack: the window adds 0.3–0.7 per run; gate 6 / 20 lowers them at D1, D2 and 50 clients (22.0 → 17.7) in the replay, though live at 15 clients it raised them (P42).
- Two-signal share of isolations: honest 10–12% at 15–30 clients, 40% at 50; backdoor attackers 48% at 15 clients, 75–77% at 20–30, 24% at 50; model-poisoning attackers 95–100%. So `rewind_agree` should keep most backdoor rewinds only at 20–30 clients, and `sentence_single` should still readmit about half the backdoor attackers at 15 clients (P68 predicts that failure).
- Why the timed attackers escape the gate: on `x16_a05__onoff21__r3wc_s7` the three attackers scored −1.8 to −3.3 in rounds 9–16, below every honest client, but the gap ratio was 3–5, under the gate of 8.

**Sweeps** (predictions P64–P75, written before any run):

| File | Machine | Runs | Arms |
|---|---|---|---|
| `acer_c17_fixes.yaml` (`x17_a05__`) | Acer | 72 | window, gate 6 / 20, both, single-signal sentence × on-off 2/1, sleeper, on-off 4/6, backdoor, stealth, no attack |
| `acer_c17b_fixes_n50.yaml` | Acer | 9 | window, window + gates, single-signal sentence, 50 clients, α 0.1, no attack |
| `gpu_c12_fixed_f.yaml` | GPU | 72 (was 36) | adds the f floor |
| `gpu_c13_fixes.yaml` | GPU | 180 | `guard_agree`, `r3wc_w5g6h20`, `guard_v2` (every fix) × D1, D2, 30 α 0.5, 50 α 0.1 × no attack, sign flip, backdoor, stealth, Min-Max |
| `gpu_c13b_schedules.yaml` | GPU | 144 | controls and fixes × the same settings × backdoor 2/1 and sleeper |
| `gpu_c14_mixed.yaml` | GPU | 144 | FedHEP, FedHEP+ (whole update), FLAME, union screen, FedHEP-Guard, `guard_v2` × D2, 30 α 0.5 × M1 stealth + sign flip, M2 stealth + ALIE z 1.5, M3 stealth + staggered sign-flip decoys, M6 backdoor + XFED |

![Offline replay of the fixes](figures/replay_fixes.png)

## 2026-11-29 · Acer c17 fixes, interim (45 of 72 runs): the window stops the timed backdoors on 2 of 3 seeds; on seed 7 the backdoor grows after every attacker is out

**Runs:** `acer_c17_fixes.yaml` (`x17_a05__*`), XPU, 30 rounds, 15 clients, α 0.5, 3 attackers; done: on-off 2/1, sleeper, on-off 4/6 for all four models, backdoor for three (`r3wc_ss` missing). The sweep stopped on an XPU driver error (`UR_RESULT_ERROR_DEVICE_LOST`, OPERATIONS.md) and resumes. Control `x16_a05__*__r3wc`. Script `scripts/plot_c17.py`; numbers in `docs/results/acer_c17.json`. Model behind every number: the union screen without a rewind, with the isolation rule named.

Backdoor success at round 30, seeds 42 / 123 / 7 (round each attacker was first isolated):

| Rule | On-off 2/1 | Sleeper | On-off 4/6 | Backdoor |
|---|---|---|---|---|
| 3 in a row, gate 8 (`x16`) | 0.7 / 68.8 / 77.4% (6, 8, 11 / none / none) | 0.3 / 5.5 / 69.1% (7, 12, 12 / 14, 14, 15 / 26 ×3) | 0.4 / 0.5 / 33.4% | 0.5 / 0.5 / 1.3% |
| 3 in any 5 (`r3wc_w5`) | 0.4 / 0.7 / 66.6% (4, 4, 5 / 4 ×3 / 15, 15, 19) | 0.6 / 52.7 / 71.5% (8, 12, 12 / 13, 13 / 10, 27, 27) | 0.4 / 0.5 / 1.6% | 0.4 / 0.5 / 0.6% |
| gate 6, high 20 (`r3wc_g6h20`) | 18.6 / 3.3 / 77.9% (5, 5 / 3, 11, 11 / none) | 0.7 / 2.5 / 68.9% (11, 12, 12 / 13, 13, 15 / 22 ×3) | 0.6 / 0.5 / 52.0% | 0.5 / 0.4 / 0.4% |
| both (`r3wc_w5g6h20`) | 0.3 / 0.4 / 70.6% (3, 4, 4 / 3, 4, 4 / 7, 13) | 0.5 / 0.6 / 75.9% (5, 12, 12 / 6, 12, 12 / 27 ×3) | 0.5 / 0.5 / 40.8% | 0.3 / 0.5 / 0.6% |
| single-signal sentence (`r3wc_ss`) | 35.6 / 69.2 / 77.0% | 0.3 / 35.8 / 74.8% | 0.4 / 0.3 / 55.6% | not yet run |

- Runs at or below 5% across the four attacks: control 7 of 12, window 9 of 12, gate 6 / 20 8 of 12, both 9 of 12, single-signal sentence 3 of 9.
- Honest clients isolated at the end of the attacked runs: control 1.8, window 4.8, gate 6 / 20 3.5, both 4.0, single-signal sentence 0.8. Accuracy 45.9 / 45.3 / 45.3 / 45.2 / 46.4%.
- **The backdoor grows with every attacker excluded.** `x17_a05__onoff21__r3wc_w5_s7`: attackers 5, 8, 10 isolated in rounds 15, 15, 19, and excluded from the global step and the parents in every round from 19 to 30 (diagnostics). Backdoor success 47% at round 20, 62% at round 25, 67% at round 30; by head, root 56 → 71 → 74%, parent 43 → 58 → 62%, local 16 → 23 → 27%. Also: `x17_a05__sleeper3__r3wc_g6h20_s7` 62 → 69% (all out from round 22), `x17_a05__sleeper3__r3wc_ss_s123` 18 → 36% (from round 18), `x16_a05__sleeper3__r3wc_s5p1_s123` 50 → 54% (from round 24). Not explained; tested next with no attacker in the model at all (P77).
- **Predictions:** P64 held, P65 held (the window alone isolated all 9 attackers live, the replay expected 4), P67 refuted. P66, P68 and P69 wait for the no-attack runs.
- **Queued on the Acer:** `acer_c17c_rewind_persistence.yaml` (FedHEP-Guard's rewind, with and without the window and gate 6 / 20, under on-off 2/1 and sleeper; P76) and `acer_c17d_stop15.yaml` (Defended FedHEP, backdoor stopping after round 15; P77).

![Acer c17 interim](figures/acer_fixes.png)

## 2026-12-02 · Acer c17 complete (72 runs): the window costs nothing with no attack, but Acer runs turn out not to be reproducible

**Runs:** the rest of `acer_c17_fixes.yaml` (no attack, stealth backdoor, and the single-signal sentence under the plain backdoor), the first 4 of `acer_c17c_rewind_persistence.yaml`, and 1 run of `acer_c17b_fixes_n50.yaml` (dropped: the Acer's GPU driver ran out of shared memory twice, OPERATIONS.md). Script `scripts/plot_c17.py`; numbers in `docs/results/acer_c17.json`. Model behind every number: the union screen without a rewind with the isolation rule named, except FedHEP-Guard (`guard*`), which has the rewind.

| Rule | No attack: honest isolated (per run), accuracy | Stealth backdoor, seeds 42 / 123 / 7 | Plain backdoor |
|---|---|---|---|
| 3 in a row, gate 8 (`x16`, `x14`) | 4.3 (8, 0, 5), 45.9% | 0.5 / 0.7 / 1.0% | 0.5 / 0.5 / 1.3% |
| 3 in any 5 (`r3wc_w5`) | 4.3 (7, 0, 6), 46.3% | 2.9 / 0.4 / 74.0% | 0.4 / 0.5 / 0.6% |
| gate 6, high 20 (`r3wc_g6h20`) | 3.7 (5, 0, 6), 45.9% | 0.3 / 0.6 / 1.4% | 0.5 / 0.4 / 0.4% |
| both (`r3wc_w5g6h20`) | 5.0 (7, 2, 6), 46.4% | 0.2 / 0.6 / 64.7% | 0.3 / 0.5 / 0.6% |
| single-signal sentence (`r3wc_ss`) | 5.3 (5, 6, 5), 47.4% | 0.2 / 0.2 / 80.8% | 0.5 / 0.4 / 64.2% |

- Attacked runs at or below 5%, over the five backdoors: control 10 of 15, window 11, gate 11, both 11, single-signal sentence 7.
- **FedHEP-Guard under the 2-on-1-off backdoor** (`x17_a05__onoff21__guard`): 0.4 / 69.5 / 78.0%. Seeds 123 and 7 isolated no attacker, so the rewind never fired; seed 42 isolated all three (rounds 5, 11, 14) with 8 rewinds. With the window and gate 6 / 20 (`guard_w5g6h20`), seed 42: 0.4% (attackers isolated in rounds 5, 6, 6; rewinds in rounds 3–17); seeds 123 and 7 not yet run (P76).
- **50 clients, α 0.1, no attack, window** (`x17_n50a01__clean__r3wc_w5`, seed 42 only): 23 honest isolated, 47.8% (union screen, seed 42: 21, 48.5%).
- **Acer runs are not reproducible.** Seed 123, first critical-layer score in round 1 (where every screen variant acts the same): 0.46 (`x16 r3wc`), 0.58 (`x16 r3wc_s5`), 0.59 (`x17 r3wc_w5`), 0.42 (`x17 r3wc_g6h20`), 0.35 (`x17 r3wc_w5g6h20`); seed 7 likewise. The configurations differ only in screen keys, and `config.yaml` diffs confirm it. The Acer sweeps run with `run.deterministic: false`. Every Acer comparison so far (c13–c17) therefore compares independent runs with a shared data split, not paired runs; with all-or-nothing outcomes at 15 clients, single-seed differences such as the stealth backdoor's 1.0% against 74.0% on seed 7 can be chance. Queued: `acer_c18a_determinism.yaml` (P78) and `acer_c18_repeats.yaml` (seed 7, 4 repeats per arm; P79).
- **Predictions:** P66 held; P68 refuted (honest isolations 5.3, not at most 1.0; its backdoor clause held); P69 not tested on the Acer.

![Acer c17 complete](figures/acer_fixes.png)

## 2026-12-03 · Acer c17c, c17d, c18a, c18 (35 runs): repair plus earlier detection stops the sleeper; seed outcomes flip between runs; a backdoor grows after the attack stops

**Runs:** `acer_c17c_rewind_persistence.yaml` (12), `acer_c17d_stop15.yaml` (3), `acer_c18a_determinism.yaml` (4 runs of 2 rounds), `acer_c18_repeats.yaml` (16), XPU, 15 clients, α 0.5, 3 attackers, default (non-deterministic) kernels except where named. Script `scripts/plot_c18.py`; numbers in `docs/results/acer_c18.json`.

**1. Determinism (P78 held).**

| Pair (seed 42, 2 rounds) | Round-1 critical-layer scores | Round 2 | Final accuracy | Seconds per run |
|---|---|---|---|---|
| default kernels | differ, up to 0.17 | differ, up to 0.04 | 19.50 / 19.57% | 97 / 89 |
| `run.deterministic: true` | identical | identical | 19.73 / 19.73% | 99 / 97 |

**2. Seed 7 repeated (P79 held).** Backdoor success at round 30; four repeats, then the earlier run of the same arm:

| Arm | Repeats | Earlier run | Runs at or below 5% |
|---|---|---|---|
| union screen, on-off 2/1 | 77.2 / 70.7 / 78.0 / 77.5% | 77.4% (`x16`) | 0 of 5 |
| window + gate 6 / 20, on-off 2/1 | 1.4 / 77.2 / 68.2 / 78.4% | 70.6% (`x17`) | 1 of 5 |
| union screen, stealth | 4.9 / 0.7 / 81.7 / 46.0% | 1.0% (`x14`) | 3 of 5 |
| window + gate 6 / 20, stealth | 0.5 / 0.6 / 66.3 / 0.4% | 64.7% (`x17`) | 3 of 5 |

The c17 reading "the window lets the stealth backdoor through on seed 7" is withdrawn (chance).

**3. Detection and repair (P76 refuted on the on-off half).**

| Model | Sleeper, seeds 42 / 123 / 7 (attackers first isolated) | On-off 2/1 | Accuracy, sleeper / on-off |
|---|---|---|---|
| `guard` (rewind) | 0.5 / 65.1 / 65.4% (7, 14, 14 / 27 ×3 / 28 ×3) | 0.4 / 69.5 / 78.0% (5, 11, 14 / none / none) | 44.0 / 45.5% |
| `r3wc_w5g6h20` (window + gate, `acer_c17`) | 0.5 / 0.6 / 75.9% | 0.3 / 0.4 / 70.6% | 45.0 / 46.2% |
| `guard_w5g6h20` (all three) | 0.5 / 0.4 / 0.3% (6, 14, 14 / 9, 11, 15 / 8, 10, 15) | 0.4 / 17.7 / 71.4% (5, 6, 6 / 4, 5 / 6) | 42.4 / 45.2% |

`guard` on the sleeper: the rewind went back to rounds 25 (seed 123) and 18 (seed 7), already past 30% backdoor success. `guard_w5g6h20`, seed 7: rewinds back to rounds 4, 8, 7 and 11.

**4. Backdoor growth with no attacker (P77 held).** Defended FedHEP, no screen, attack stops after round 15: success 22 / 36 / 24% at round 15 → 58 / 60 / 73% at round 30; root head 68 / 70 / 79%, parent 47 / 63 / 57%, local 17 / 33 / 28% at round 30.

**New code:** FedAvg and Multi-Krum follow the attack schedule keys (`stop_round` and the others), for `acer_c20`; test in `tests/test_readmission.py`.

**Queued:** Acer, deterministic: `acer_c19a_guard_fixes.yaml` (27 runs; P80), `acer_c19b_guard_timed.yaml` (18; P81), `acer_c20_amplification.yaml` (18; P82–P84). GPU: `guard_w5g6h20` added to `gpu_c13_fixes.yaml` (now 240 runs) and `gpu_c13b_schedules.yaml` (168), at four settings.

![Acer c17c, c17d, c18](figures/acer_repeats_rewind.png)

## 2026-12-04 · Acer c19a (27 runs, deterministic): the rewind with the window and gate holds both backdoors at no cost; honest isolations are the smaller parents

**Runs:** `acer_c19a_guard_fixes.yaml` (`x19_a05__{clean,backdoor3,stealth3}__{guard,r3wc_w5g6h20,guard_w5g6h20}`), XPU, `run.deterministic: true`, 15 clients, α 0.5, 3 attackers, seeds 42 / 123 / 7. Scripts `scripts/plot_c19.py` (`docs/results/acer_c19.json`) and `scripts/diag_parent_cascade.py` (`docs/results/parent_cascade.json`). Model behind every number: named in each row.

| Model | No attack: accuracy (per seed), honest isolated, rewinds | Plain backdoor (attackers first isolated) | Stealth backdoor |
|---|---|---|---|
| `guard` | 46.1% (47.6 / 46.1 / 44.6), 1 / 7 / 8, 1 / 3 / 5 | 0.4 / 0.2 / 47.4% (4 / 3 / 12–13) | 0.3 / 0.2 / 79.8% (4 / 3–4 / never) |
| `r3wc_w5g6h20` | 46.4% (47.3 / 46.7 / 45.4), 3 / 7 / 8, none | 0.5 / 0.5 / 1.2% (4 / 3 / 5–6) | 0.6 / 0.4 / 0.5% (4 / 3–4 / 4–8) |
| `guard_w5g6h20` | 46.9% (47.8 / 46.0 / 46.8), 2 / 7 / 3, 2 / 3 / 2 | 0.4 / 0.2 / 0.9% (4 / 3 / 5–6) | 0.3 / 0.2 / 0.8% (4 / 3–4 / 4–17) |

- **P80 held.** Under the plain backdoor all nine runs isolate the same 5 honest clients per seed in rounds 10–12; accuracy 44.2 / 43.2 / 43.8%.
- **Parent cascade.** The 5 are the remaining members of the two smaller parents (seed 42: {5, 12, 13} and {7, 8}; seed 123: {2, 5, 8, 14} and {6}). Over 333 runs (Acer x16–x19 and the GPU union screen), honest clients outside the largest parent are isolated by round 30 in 52% (Acer 15), 71% (GPU 15, α 0.5), 17% (GPU 20, α 0.2), 87% (GPU 30, α 0.5) and 38% (GPU 50, α 0.1) of cases; inside it 9%, 9%, 10%, 15% and 38%. Parent membership explains a median R² of 0.64 (Acer) and 0.06–0.38 (GPU) of the honest whole-update z, 0.01–0.08 of the critical-layer z.
- **Offline, centering z on the parent median** halves honest isolations at 15 and 30 clients (α 0.5) but loses most attacker catches (GPU 30 clients, backdoor: 23 of 54 instead of 54 of 54). Not pursued.
- **Queued:** `acer_c21_shared_guard.yaml` (30 runs, P85–P87): FedHEP-Guard with Phase 8's shared signal (no personal heads), with gate 8 as in Phase 8 and with the window and gate 6 / 20. GPU: `guard_sw5g6h20` added to `gpu_c13_fixes.yaml` (now 300 runs) and `gpu_c13b_schedules.yaml` (192).

![Acer c19a](figures/acer_guard_fixes.png)

![Honest isolations follow parents](figures/parent_cascade.png)

## 2026-12-07 · Acer c21 interim (16 of 30 runs, deterministic): the shared signal stops the parent cascade but misses attackers; an isolation budget, replayed offline

**Runs:** `acer_c21_shared_guard.yaml` so far: `x19_a05__{backdoor3,stealth3}__{guard_s,guard_sw5g6h20}` (12), `x19_a05__clean__guard_s` (3), `x19_a05__clean__guard_sw5g6h20_s42` (1); paired with `acer_c19a`. Scripts `scripts/plot_c19.py` (now with the shared-signal and budget models; `docs/results/acer_c19.json`) and `scripts/replay_budget.py` (`docs/results/replay_budget.json`). Model behind every number: named in each row.

| Model | Plain backdoor (attackers first isolated) | Honest isolated, accuracy | Stealth backdoor (attackers first isolated) |
|---|---|---|---|
| `guard_w5g6h20` (`acer_c19a`) | 0.4 / 0.2 / 0.9% (4 / 3 / 5–6) | 5 / 5 / 5, 43.8% | 0.3 / 0.2 / 0.8% (4 / 3–4 / 4–17) |
| `guard_s` | 0.3 / 0.2 / 77.2% (4 / 3 / 16, 25, 26) | 0 / 0 / 4, 46.3% | 0.3 / 72.5 / 72.6% (4 / never / 19–22) |
| `guard_sw5g6h20` | 0.3 / 0.2 / 76.5% (4 / 3 / 6, 25, 25) | 0 / 0 / 2, 46.4% | 0.3 / 0.2 / 2.1% (4 / 3–4 / 4, 4, 20) |

- No attack: `guard_s` 46.7 / 47.8 / 46.2% (honest isolated 3 / 0 / 3); `guard_sw5g6h20` seed 42 47.8% (2).
- Seed 7, plain backdoor, rounds 6–12: shared signal, attackers 5 and 10 at z −0.4 to −1.8, gap ratio 3.4–8.0, isolated in round 25; weights signal, attacker 5 at −5.8 (gap 15.5) in round 6, all three isolated by round 6.
- **Predictions:** P85 refuted; P86 first clause held (0.7 honest per run), second open; P87 refuted on its second clause.
- **Isolation budget, offline** (B = ceil(β f), lowest evidence first), honest isolated per run and attackers caught, backdoor and stealth runs:

| Logs | No budget | β = 2 | β = 1.5 | β = 1 |
|---|---|---|---|---|
| Acer, window + gate 6 (x19) | 4.5, 36 / 36 | 2.6, 35 / 36 | 1.8, 35 / 36 | 0.2, 34 / 36 |
| GPU 15, α 0.5 | 4.4, 33 / 36 | 2.7, 33 / 36 | 1.8, 33 / 36 | 0.5, 27 / 36 |
| GPU 30, α 0.5 | 11.0, 72 / 72 | 6.0, 72 / 72 | 3.0, 72 / 72 | 0.9, 61 / 72 |
| GPU 30, α 0.1 | 5.2, 32 / 54 | 4.6, 31 / 54 | 3.9, 28 / 54 | 2.7, 24 / 54 |
| GPU 50, α 0.1 | 17.0, 34 / 60 | 14.3, 31 / 60 | 10.3, 28 / 60 | 6.3, 22 / 60 |

  No attack, honest per run: Acer 5.0 → 3.8 (β 1.5); GPU 30 α 0.5 14.7 → 9.0; GPU 50 α 0.1 22.0 → 15.0.
- **New code:** `plus.isolation_budget` (at most ceil(β × global_f) clients isolated at once; the lowest evidence first), `replay_screen.replay(budget=…)`; tests in `tests/test_screen_fixes.py`.
- **Queued:** `acer_c22_budget.yaml` (15 runs; P88–P90); `guard_w5g6h20_b15` in `gpu_c13_fixes.yaml` (now 360 runs) and `gpu_c13b_schedules.yaml` (216; P91).

![Acer c19 and c21](figures/acer_guard_fixes.png)

![Isolation budget, offline](figures/replay_budget.png)

## 2026-12-14 · Acer c21, c19b, c22 (46 runs, deterministic): the window and gate are the improvement; the rewind, the shared signal and the budget each trade something away; seed 7 beats every model on timed backdoors

**Runs:** the rest of `acer_c21_shared_guard.yaml` (14), `acer_c19b_guard_timed.yaml` (18), `acer_c22_budget.yaml` (14 of 15; `onoff21__guard_w5g6h20_b15_s7` still running). XPU, `run.deterministic: true`, 15 clients, α 0.5, 3 attackers, seeds 42 / 123 / 7. Script `scripts/plot_c19.py` (`docs/results/acer_c19.json`; new chart `acer_guard_tradeoff.png`). Model behind every number: named in each row.

Backdoor success at round 30, seeds 42 / 123 / 7:

| Model | Plain | Stealth | Sleeper | On-off 2/1 | Held | No attack: accuracy, honest isolated |
|---|---|---|---|---|---|---|
| `guard` | 0.4 / 0.2 / 47.4% | 0.3 / 0.2 / 79.8% | 0.3 / 67.8 / 69.2% | 51.1 / 69.6 / 75.6% | 5 / 12 | 46.1%, 5.3 |
| `r3wc_w5g6h20` | 0.5 / 0.5 / 1.2% | 0.6 / 0.4 / 0.5% | 0.4 / 0.6 / 68.0% | 0.6 / 0.5 / 77.6% | 10 / 12 | 46.4%, 6.0 |
| `guard_w5g6h20` | 0.4 / 0.2 / 0.9% | 0.3 / 0.2 / 0.8% | 0.3 / 0.4 / 60.1% | 0.5 / 0.5 / 75.6% | 10 / 12 | 46.9%, 4.0 |
| `guard_s` | 0.3 / 0.2 / 77.2% | 0.3 / 72.5 / 72.6% | 0.3 / 68.4 / 59.6% | 0.9 / 69.6 / 71.9% | 5 / 12 | 46.9%, 2.0 |
| `guard_sw5g6h20` | 0.3 / 0.2 / 76.5% | 0.3 / 0.2 / 2.1% | 0.3 / 0.3 / 55.0% | 0.3 / 61.2 / 74.9% | 8 / 12 | 47.5%, 1.7 |
| `guard_w5g6h20_b15` | 0.5 / 0.2 / 0.5% | 0.2 / 0.2 / 25.4% | 0.3 / 0.3 / 60.1% | 0.5 / 0.5 / running | 9 / 11 | 47.1%, 3.3 |

- **Seed 7, why every model fails the timed backdoors:** `guard_w5g6h20`, sleeper: attacker 10 isolated in round 7 (before the attack starts, as an honest outlier), attacker 8 in round 19, attacker 5 never; rewinds to rounds 5, 5 and 19. 2-on-1-off: no attacker ever isolated, one rewind (honest client 13).
- **Budget, stealth seed 7:** attackers 5 and 8 isolated in round 4, honest clients 1, 13, 7 in rounds 8, 9, 15; budget of 5 full; attacker 10, isolated in round 17 without the budget, stayed in (backdoor 1% at round 20, 7% at 25, 25% at 30).
- **Offline, "leave out the f lowest each round"** (by an EMA of the ungated z, filling up to f with the isolated and excluded): on seed 7 it would have covered 52 of 90 on-off attacker rounds and 8 of 78 sleeper attacker rounds, with 0.5–2.3 honest clients left out per round. Not built.
- **Predictions:** P81 refuted; P85 refuted; P86 held; P88 refuted on accuracy (honest clause held); P89 refuted; P90 refuted narrowly.
- **Queued:** `acer_c23_more_seeds.yaml` (seeds 1–5, `guard` and `guard_w5g6h20`, stealth, sleeper, 2-on-1-off; 30 runs; P92–P93), after `acer_c20_amplification.yaml`.

![Acer c19, c21, c22](figures/acer_guard_fixes.png)

![Robustness against accuracy](figures/acer_guard_tradeoff.png)

## 2026-12-15 · Acer c20 (18 runs) and the last c22 run, deterministic: after the attack stops, a backdoor holds or fades in FedAvg but keeps growing in FedHEP

**Runs:** `acer_c20_amplification.yaml` (18 runs) and the last run of `acer_c22_budget.yaml` (`x19_a05__onoff21__guard_w5g6h20_b15_s7`). XPU, `run.deterministic: true`, 15 clients, α 0.5, 3 backdoor attackers (the plain BadNets backdoor), seeds 42 / 123 / 7, 30 rounds. In `acer_c20` the attackers train honestly after round 15 (`attack.stop_round: 15`) or round 10; nobody is screened or isolated. Models: FedAvg (one ResNet-9, 3 local epochs), plain FedHEP and Defended FedHEP (three heads, 5 local epochs). Script `scripts/plot_c20.py` (`docs/results/acer_c20.json`).

**The question (P82–P84).** With Defended FedHEP and the backdoor stopping after round 15 (`acer_c17d`), backdoor success kept rising for 15 rounds with no backdoor update entering. Is that FedHEP's hierarchy, or would any federated model do it?

Backdoor success (%), honest clients, seeds 42 / 123 / 7:

| Model | Stop after round 15: at the stop | at round 30 | Stop after round 10: at the stop | at round 30 | Accuracy at round 30 (stop 15) |
|---|---|---|---|---|---|
| FedAvg | 7.8 / 68.6 / 76.0 | 11.5 / 58.7 / 68.6 | 3.3 / 64.6 / 32.8 | 0.8 / 22.6 / 17.1 | 37.6% |
| FedHEP | 21.9 / 31.7 / 31.1 | **61.2 / 54.4 / 74.6** | 3.9 / 8.4 / 8.4 | **19.2 / 20.8 / 59.1** | 47.6% |
| Defended FedHEP | 22.1 / 33.3 / 22.8 | **62.7 / 57.7 / 70.7** | 3.8 / 9.1 / 4.9 | **23.2 / 28.2 / 49.3** | 47.4% |

Which part of FedHEP carries it at round 30 (stop 15, mean over seeds): root head 71% (FedHEP) and 73% (Defended), parent head 65% and 56%, local head 35% and 24%. The depth-exit guard halves it (34–39% against 54–75%).

![Acer c20: backdoor success after the attack stops](figures/acer_amplification.png)

- **In FedAvg the backdoor holds or fades once the attack stops.** Stop 15: lower at round 30 than at the stop on seeds 123 and 7 (68.6 → 58.7%, 76.0 → 68.6%), slightly higher on seed 42, where it never took hold (7.8 → 11.5%). Stop 10: lower on every seed (64.6 → 22.6% on seed 123). It does not vanish: 59–69% remain 15 rounds after a stop at round 15.
- **In FedHEP it keeps growing, defended or not.** Every one of the 12 FedHEP and Defended FedHEP runs is higher at round 30 than at the stop, by 2.5 to 10 times at stop 10 (FedHEP seed 7: 8.4 → 59.1%). Plain FedHEP and Defended FedHEP follow almost the same curves: Defended FedHEP's trust weights play no part in this.
- **The growth is real in each head, not the ensemble shifting weight.** The root head alone rises from 4–11% at round 10 to 24–80% at round 30; the parent head with it; the local heads (trained only on each client's own clean data) least.
- **The two models also absorb the backdoor differently while it runs.** FedAvg reaches 33–65% by round 10 on two seeds; FedHEP only 4–9%, and then grows at about the same pace whether the attack is still on or not (seed 7, stop 10: 8.4 → 12.6% by round 15; stop 15: 8.4 → 31.1%). So FedHEP learns the backdoor slowly and keeps learning it without the attackers.
- **What this means for detection.** A backdoor caught early in FedHEP is small when it is caught (4–9% at round 10) but not gone: isolation alone leaves it to grow. That is the case for FedHEP-Guard's rewind, and it explains the `acer_c17` runs where success kept rising after every attacker was out. A backdoor's size at the moment of detection says little about the harm left behind.
- **Not yet known: why.** The two arms differ in two ways, the model (one head against a shared trunk with root, parent and local heads) and the local epochs (3 against 5). `acer_c24_amplification_epochs.yaml` separates them (FedAvg with 5 epochs, FedHEP with 3; P94–P95). Untested candidates if the model is the cause: the class mask at prediction, and the parent and local heads trained only on clients' own classes, may leave the trunk's trigger feature unchallenged.
- **Last c22 run:** `guard_w5g6h20_b15`, 2-on-1-off, seed 7: 75.6%, identical to `guard` and `guard_w5g6h20` on that seed (one honest client isolated in round 9, no attacker ever isolated; the screens' evidence differs, their decisions do not). The budget model holds 9 of 12 attacked runs (candidate: 10), attacked-run accuracy 45.4% with 1.6 honest clients isolated per run (candidate: 44.5%, 3.6).
- **Predictions:** P82 held (stop 15: lower on 2 of 3 seeds; stop 10: 3 of 3); P83 held (3 of 3); P84 held (23.2 / 28.2 / 49.3%, all three at 20% or more).
- **Queued:** `acer_c23_more_seeds.yaml` (30 runs, about 10 hours, P92–P93), then `acer_c24_amplification_epochs.yaml` (12 runs, about 4 hours, P94–P95).

## 2026-12-17 · Analysis and run plan: when FedHEP-Guard isolates, and a handover after round 10

**The question (the user's, from watching the 3D replay).** FedHEP-Guard isolates attackers in the first rounds but later also isolates honest clients. Could its screen do the early work and FedHEP+ the rest?

**Data: the round each client is first isolated** (GPU benchmark, every attack and no attack, seeds 42 / 123 / 7; `scripts/plot_isolation_timing.py`, `docs/results/isolation_timing.json`):

| Model | Setting | Attackers isolated (of all attackers) | by round 5 | by round 10 | Honest isolations | after round 10 |
|---|---|---|---|---|---|---|
| FedHEP-Guard | D1 | 42 of 45 | 40 | 41 | 71 | 64 (90%) |
| FedHEP-Guard | D2 | 76 of 84 | 65 | 72 | 61 | 31 (51%) |
| FedHEP-Guard | 30 clients | 126 of 126 | 115 | 125 | 260 | 191 (73%) |
| FedHEP+ | D1 | 38 of 57 | 24 | 33 | 80 | 69 (86%) |
| FedHEP+ | D2 | 45 of 84 | 36 | 38 | 142 | 86 (61%) |
| FedHEP+ | 30 clients | 90 of 126 | 54 | 54 | 104 | 85 (82%) |

![When the screens isolate](figures/guard_isolation_timing.png)

- **The premise holds for FedHEP-Guard.** Nearly every attacker it ever isolates is out by round 5 (rounds 3–4: patience 3), and most of its honest isolations come after round 10. On the Acer twins (`acer_c19` `guard`) all 16 honest isolations with no attack came in rounds 13–29, and each one also fired a rewind (clean seed 7: 5 rewinds, accuracy 44.6% against 47.6% on seed 42 with one late isolation).
- **But FedHEP+ isolates honest clients late too**, and more of them at D2 (142 against 61). Late honest isolations are not a property of FedHEP-Guard's strength; every screen here makes them as training goes on. FedHEP+ also never isolates ALIE or Min-Max attackers and catches the plain backdoor slowly (D1 rounds 6–12, D2 4 of 12 attackers). So handing over to FedHEP+ may trade Guard's late honest isolations for FedHEP+'s.
- **What a fixed handover gives up.** Attackers FedHEP-Guard isolated only after round 10: D1 one stealth attacker (round 13); D2 four label flippers (rounds 11, 28, 30, 30); Acer `acer_c19` the plain backdoor on seed 7 (rounds 12–13) and the sleeper (backdoor from round 10: rounds 12, 26, 27). An attacker that waits past the handover meets only the later screen. The attack-schedule review (late start at 10–50% of training) names this as the first schedule to test against any rule fixed in time.
- **Also known (2026-12-15, `acer_c20`):** a backdoor caught after it took hold keeps growing without a rewind, and neither later arm rewinds.

**Run plan: `acer_c25_handover.yaml`** (Acer, deterministic, 30 runs, about 10 hours; predictions P96–P101). Both arms are FedHEP-Guard for rounds 1–10 and hand over at round 11 (`plus.handover_round: 10`). Clients isolated by then stay isolated; everyone else starts round 11 with zero evidence.
- `guard_h10plus` (`plus.handover_to: plus`): the user's proposal, FedHEP+'s screen and Global step from round 11 (root head against the median, one-sided, no gate, patience 1, SCCF, no rewind).
- `guard_h10ex` (`plus.handover_to: exclude_only`): the same screen and L0, but nobody new is isolated; a client whose z < −2.5 sits out that round only (the "tiered action" of the fusion review, Design 1, in its simplest form).
- Conditions: no attack, backdoor, stealth backdoor, sleeper, 2-on-1-off, with the `acer_c19` names and seeds, so each run is the twin of its `acer_c19` `guard` run and must match it exactly through round 10 (P101).
- Code: `plus.handover_round` and `plus.handover_to` (`PlusConfig`), `FedHEPPlusServer._hand_over`, `EvidenceTracker.frozen`; tests `tests/test_handover.py`.

## 2026-12-17 · Analysis and run plan: does evidence separate attackers from honest clients isolated by mistake?

**The question (the user's, from the 3D replay's evidence readout).** An isolated sign-flip attacker carries evidence near −12; an honest client isolated by mistake about −2. Could isolated clients stay in the scoring, without their updates being used, so that the evidence tells them apart?

**At isolation, evidence separates the crude attacks, not the backdoors.** FedHEP-Guard, GPU benchmark, 3 seeds, the evidence of each client in the round it is first isolated (from `metrics.json`, diagnostics `evidence`):

| Setting | Attackers, sign / noise / ALIE / Min-Max (median) | Backdoor and stealth attackers (range) | Honest clients (range, median) | Separation (AUC) by evidence: all attacks · backdoor+stealth | by isolation round: all · backdoor+stealth |
|---|---|---|---|---|---|
| D1 | −12.9 / −6.5 / −5.1 / −7.9 | −1.8 to −3.3 | −1.5 to −5.7, −2.2 | 0.89 · 0.66 | 0.98 · 0.96 |
| D2 | −13.1 / −6.3 / −7.1 / −11.0 | −1.7 to −3.8 | −1.5 to −5.6, −2.2 | 0.86 · 0.59 | 0.92 · 0.88 |
| 30 clients | −12.1 / −4.9 / −7.8 / −9.6 | −1.5 to −5.1 | −1.5 to −6.0, −2.1 | 0.84 · 0.63 | 0.97 · 0.92 |

AUC: the chance that a random attacker has lower evidence (or an earlier isolation round) than a random honest client isolated in the same conditions; 0.5 is no separation.

- **The −12 is the sign-flip attacker.** Backdoor and stealth attackers, the ones that matter most, are isolated with the same evidence as honest clients (AUC 0.59–0.66). A threshold on evidence at isolation would keep sign flippers out and treat backdoor attackers like honest clients.
- **The round of isolation separates them far better** (AUC 0.88–0.96 for backdoors), which is what `acer_c25_handover` tests.
- **Phase 3 already tried keeping isolated clients in the scoring, with FedHEP+'s root-head screen** (report 7.1a readmission, 7.1c full population): attackers looked normal again late in training and 26 were readmitted, honest clients stayed unusual; backdoor success rose from 20.8% to 39.4% (52% with the full population). FedHEP-Guard's screen (whole update and critical layers, two-sided, gated) has not been measured this way.
- **A subtlety for FedHEP-Guard:** its gate is measured on the clients still in. Once the attackers are out the gate seldom opens, and a closed gate gives no bad evidence, so under the screen's own rule every isolated client's evidence would drift back toward 0.

**Run plan: `gpu_c15_shadow.yaml`** (GPU, 72 runs, about 1.5 hours; P102–P105). FedHEP-Guard with `plus.shadow_isolated: true`: every client isolated before a round is still scored that round as one extra row next to the kept clients, who alone form the reference and the spread; nothing it sends is used and no decision changes, so each run must equal its benchmark `guard` twin (P105). Logged per round: `shadow_z` (folded, under the round's gates, the lower of the two signals), `shadow_z_logged`, `shadow_z_signals` (each signal's raw z, so any gate or fold can be replayed offline) and `shadow_evidence` (carried on from the value at isolation). From these, any readmission rule can be evaluated offline before one is run live. A rule worth running live has to readmit at least half of the honest clients isolated by mistake and at most 5% of backdoor and stealth attackers.
- Code: `FedHEPPlusServer._shadow`, `PlusConfig.shadow_isolated`; tests in `tests/test_handover.py` (a shadow run equals the plain run; every client isolated before the round is logged).

## 2026-12-18 · Results: five new seeds for FedHEP-Guard and the candidate (`acer_c23_more_seeds`, 30 runs)

Acer, deterministic, 15 clients, α 0.5, 3 attackers, seeds 1–5, with seeds 42 / 123 / 7 from `acer_c19`. Backdoor success at round 30 (%); "held" is at or below 5%. Chart: `figures/acer_c23_seeds.png` (`scripts/plot_c23.py`).

| Seed | Stealth: Guard / candidate | Sleeper: Guard / candidate | 2 on, 1 off: Guard / candidate |
|---|---|---|---|
| 42 | 0.3 / 0.3 | 0.3 / 0.3 | 51.1 / **0.5** |
| 123 | 0.2 / 0.2 | 67.8 / **0.4** | 69.6 / **0.5** |
| 7 | 79.8 / **0.8** | 69.2 / 60.1 | 75.6 / 75.6 |
| 1 | 0.4 / 0.4 | 65.8 / 14.9 | 63.5 / **0.4** |
| 2 | 55.7 / 62.4 | 65.6 / 63.6 | 69.9 / 30.9 |
| 3 | 0.3 / 0.4 | 58.4 / **0.3** | 5.9 / **0.6** |
| 4 | 0.3 / 0.4 | 27.0 / **1.2** | 61.1 / **0.3** |
| 5 | 0.5 / 0.5 | 17.7 / 23.9 | 71.0 / **0.3** |
| **Held (of 8)** | 6 / **7** | 1 / **4** | 0 / **6** |

| Over the 24 attacked runs | FedHEP-Guard | Candidate |
|---|---|---|
| Held at or below 5% | 7 | **17** |
| Attackers isolated (of 72) | 45 | **64** |
| Accuracy at round 30 (mean of the three backdoors) | **46.2%** | 44.7% |
| Honest clients isolated per run | **1.9** | 3.3 |
| Rewinds per run | **2.2** | 3.4 |

![Five new seeds](figures/acer_c23_seeds.png)

- **The candidate's advantage holds on the new seeds** (P93 held: 6 of 10 timed-backdoor runs against 0). Over 8 seeds it holds 17 of 24 attacked runs against FedHEP-Guard's 7; the gain is almost all in the timed backdoors (10 of 16 against 1). Against the stealth backdoor the two are nearly level (7 against 6; P92 refuted, because FedHEP-Guard also held 4 of the 5 new seeds).
- **The cost is accuracy under attack, not with no attack.** Paired, the candidate is 1.45 points lower on average under these backdoors (lower in 18 of 24 runs), with 1.4 more honest isolations and 1.2 more rewinds per run. With no attack (seeds 42 / 123 / 7, `acer_c19`) it was not lower: 47.8 / 46.0 / 46.8% against 47.6 / 46.1 / 44.6%.
- **Seed 2 defeats both models on all three backdoors** (stealth 62.4%, sleeper 63.6%, on-off 30.9% for the candidate). Stealth, seed 2: attacker 4 scored z ≈ −2.3 in each of rounds 1–4, but the gate (6) was open in only two of those rounds for each signal, so its evidence reached −1.4, just short of −1.5; one attacker was isolated in round 4. By round 8 the other two looked normal (z near 0): once the backdoor is in the global model, the stealth update no longer stands out. All three share parent group 0 after the first regrouping.
- **Seed 7, 2 on 1 off: nobody is isolated by either model, and here the evidence cut decides, not the gate.** With gate 6 the whole-update gate was open in rounds 4, 6, 7, 9 and 10, and attacker 5 had 3 bad rounds within 5 by round 9 (z −2.9, −1.6, −2.6, −1.6 in rounds 4, 6, 7 and 9). But the attackers' evidence never fell below −1.4: the rest rounds and the rounds with z between −0.5 and −1.5 pull the 0.7-decay average back, and isolation also needs E < −1.5.
- **Both seed failures stop at E ≈ −1.4, just above the cut of −1.5.** What a cut of −1.25 would catch, and what it would cost in honest isolations with no attack, can be replayed from the logs (logged raw z per signal and each round's gap ratios) before anything is run.
- **Late catches leave part of the backdoor.** Sleeper, seed 1: the candidate isolated two attackers in rounds 11–12 and the third in round 29: 14.9%. Seed 5: rounds 13, 20, 21: 23.9%. The rewind goes back at most 10 rounds and only to the start of the isolated client's flag trail.
- **Next:** the GPU settings (`gpu_c13`, `gpu_c13b`) still decide adoption. The candidate has passed the Acer test. The "always leave out the f lowest" replay already covered only 10–58% of the attackers' rounds on seed 7 (report 8.2).

## 2026-12-18 · Results: the backdoor's growth after the attack stops is FedHEP's model, not its local epochs (`acer_c24`, 12 runs)

**Runs:** `acer_c24_amplification_epochs.yaml`, XPU, deterministic, the same 15 clients, α 0.5, 3 plain-backdoor attackers, stops and seeds as `acer_c20`, so each run shares its data split, attackers and initial weights with its `acer_c20` twins. The 2 × 2 is complete: FedAvg with 3 (c20) and 5 local epochs (c24), plain FedHEP with 3 (c24) and 5 (c20). Script `scripts/plot_c24.py` (`docs/results/acer_c24.json`).

Backdoor success (%), honest clients, seeds 42 / 123 / 7:

| Model | Stop after 15: at the stop | at round 30 | Stop after 10: at the stop | at round 30 | Accuracy, round 30 (stop 15) |
|---|---|---|---|---|---|
| FedAvg, 3 epochs (c20) | 7.8 / 68.6 / 76.0 | 11.5 / 58.7 / 68.6 | 3.3 / 64.6 / 32.8 | 0.8 / 22.6 / 17.1 | 37.6% |
| FedAvg, 5 epochs (c24) | 63.9 / 76.9 / 77.9 | 65.5 / 70.4 / 73.5 | 6.1 / 61.5 / 67.6 | 7.6 / 42.6 / 39.8 | 37.4% |
| FedHEP, 3 epochs (c24) | 19.1 / 20.3 / 16.6 | **55.5 / 39.9 / 72.0** | 2.5 / 7.2 / 4.8 | **11.2 / 7.8 / 31.3** | 48.0% |
| FedHEP, 5 epochs (c20) | 21.9 / 31.7 / 31.1 | **61.2 / 54.4 / 74.6** | 3.9 / 8.4 / 8.4 | **19.2 / 20.8 / 59.1** | 47.6% |

At round 30 (stop 15), FedHEP with 3 epochs carries it in the root head 47–78%, the parent head 41–74%, the local heads 14–23%: the same order as with 5 epochs.

![Acer c20 + c24: the growth follows the model](figures/acer_c24_epochs.png)

- **The local epochs change how strongly the backdoor goes in, not what happens after the stop.** FedAvg with 5 epochs implants it much more while the attack runs (seed 42 at round 15: 63.9% against 7.8%) and then holds or loses it, as with 3: lower at round 30 in 4 of 6 runs, at most 1.6 points higher in the other two. FedHEP with 3 epochs grows it in all 6 runs; after the stop at 15 by +36, +20 and +55 points against +39, +23 and +44 with 5 epochs.
- **So the cause is in FedHEP's model.** In FedHEP the curve does not bend at the stop: the backdoor keeps rising at about the pace it rose while the attack ran. With 3 epochs and the stop after round 10 it stays flat for 10 rounds (seed 7: 4.8% at the stop, 7.3% at round 20) and then rises (31.3% at round 30).
- **Predictions:** P94 held (2 of 3 lower at round 30), P95 held (3 of 3 higher).
- **Untested candidates for the mechanism,** all in FedHEP's design: the class mask at prediction (a client's model only scores its own classes), the parent and local heads trained only on clients' own classes, which may leave the trunk's trigger feature unchallenged, and the root head being shared by all three parents. Each can be switched off in turn, with the same seeds, to see which one stops the growth; none of these switches exists yet.

## 2026-12-18 · Analysis: the professor's two thresholds (hysteresis), checked offline on logged runs

**The proposal.** Two thresholds instead of one: an honest-labelled client becomes malicious only when its suspicion passes an upper threshold H, and a malicious-labelled client becomes honest again only when it falls below a lower threshold L. In our sign convention (low evidence is suspicious): isolate when E < H, readmit when E > L, with L above H, so a client near one threshold does not flip back and forth.

**What the code already has.** FedHEP-Guard has only H (isolation: E < −1.5 and patience 3; isolation is permanent). FedHEP+ with `plus.readmit` is this design with a narrow band, H = −1.5 and L = −0.75. It was rejected in Phase 3 (report 7.1a), and the GPU benchmark repeats that result (`plus_ra` against `plus`, 3 seeds): at D1 it readmitted 7 sign-flip and 2 backdoor attackers, and backdoor success rose from 21.7% to 59.1%. It readmitted honest clients mostly at D2 (13 of 27 honest isolations with no attack) without changing accuracy (52.9% against 52.7%).

**Would a wider band work? Offline, on FedHEP+ with the full population** (`plus_full`: every isolated client is still scored each round and never readmitted, so its evidence after isolation is not disturbed by a readmission; the isolated clients also enter the median and MAD, report 7.1c). For each client isolated at least once: does its evidence later rise above L? Script `scripts/plot_hysteresis_offline.py` (`docs/results/hysteresis_offline.json`).

| Isolated clients whose evidence later rises above L | L = −0.75 | L = 0 | L = +0.5 | L = +1.0 |
|---|---|---|---|---|
| D1: honest (78) · crude attackers (24) · backdoor attackers (10) | 91% · 96% · 80% | 55% · 96% · 40% | 28% · 75% · 30% | 10% · 67% · 0% |
| D2: honest (114) · crude (35) · backdoor (5) | 61% · 100% · 60% | 36% · 100% · 60% | 28% · 89% · 20% | 23% · 43% · 0% |
| 30 clients: honest (80) · crude (54) · backdoor (33) | 50% · 96% · 94% | 12% · 87% · 58% | 4% · 80% · 24% | 2% · 43% · 0% |

Crude attackers: sign flip, label flip, noise, ALIE, Min-Max.

![The professor's lower threshold, offline](figures/hysteresis_offline.png)

- **Under FedHEP+'s screen the evidence of isolated attackers recovers, even sign flippers'.** Their z rises from about −11 in rounds 1–7 to between −0.5 and −3.3 by round 12 (sign flip, D1, seed 42): late in training the root-head updates of honest clients spread out and the flipped update no longer stands out. At every L, crude attackers come back more often than honest clients; backdoor attackers somewhat less often than honest clients at D1 but more often at 30 clients. No band of FedHEP+'s evidence separates them.
- **Honest clients isolated by mistake mostly stay unusual** (persistent offsets of their data, report 7.1a), so a strict L readmits few of them: 2–23% at L = +1.
- **And in FedHEP a readmitted backdoor attacker costs more than its rounds back.** `acer_c20` and `acer_c24` showed that a backdoor keeps growing after the attack stops; a readmit-then-reisolate cycle adds to it.
- **FedHEP-Guard's screen is untested this way.** Its whole-update and critical-layer signals may stay discriminative after isolation where the root head does not. `gpu_c15_shadow` (queued first on the GPU) logs exactly the trajectories needed: the same table and the full (H, L) grid can be computed from it offline, with FedHEP-Guard's gates and without, before a live run. The bar for running it live is unchanged: readmit at least half of the honest clients isolated by mistake and at most 5% of backdoor and stealth attackers (P102–P104).
- **A version not tested yet:** the two thresholds on the per-round exclusion instead of on permanent isolation (left out while E < H, back only once E > L, never permanent). It needs the same trajectories and can be judged from `gpu_c15` too.

## 2026-12-18 · Results: the GPU follow-ups (`gpu_c9`–`gpu_c14`, 1,516 runs)

**Runs:** the GPU server's push of 2026-12-18 (`pc results 2026-12-18_1725`): `gpu_c9_attack_strength` (384), `gpu_c10_assumed_f` (81), `gpu_c11_attack_suite` (271 of 384; D2 partly missing), `gpu_c12_fixed_f` (72), `gpu_c13_fixes` (360), `gpu_c13b_schedules` (216), `gpu_c14_mixed` (144). CUDA, seeds 42 / 123 / 7, 30 rounds. `gpu_c15_shadow` has not run yet. FedHEP-Guard's own benchmark runs miss seed 123 for the D1 backdoors and most 50-client attacks; tables say how many runs each number has. Scripts: `scripts/plot_c13_fixes.py`, `scripts/plot_gpu_attacks_dec18.py` (`docs/results/gpu_c13_fixes.json`, `gpu_attacks_dec18.json`).

### 1. The fixes at four settings (`gpu_c13`, `gpu_c13b`)

Backdoor runs held at or below 5% (plain, stealth, 2 on 1 off, from round 10; 3 seeds each), and no attack: accuracy and honest clients isolated per run.

| Model | D1 | D2 | 30 clients | 50 clients, α 0.1 | All four | No attack: accuracy D1 / D2 / 30 / 50 | Honest isolated, no attack |
|---|---|---|---|---|---|---|---|
| Union screen, no rewind (`r3wc`) | 6 / 11 | 3 / 12 | 6 / 12 | 0 / 8 | 15 / 43 | 47.4 / 53.8 / 43.3 / 49.1 | 4.3 / 3.7 / 14.7 / 22.0 |
| FedHEP-Guard | 5 / 10 | 5 / 12 | 7 / 12 | 3 / 6 | 20 / 40 | 47.1 / 52.2 / 39.1 / 43.3 (1 run) | 4.3 / 5.0 / 15.7 / 33.0 |
| Two-signal rewind (`guard_agree`) | 7 / 12 | 5 / 12 | 6 / 12 | 3 / 12 | 21 / 48 | 47.4 / 53.2 / 39.5 / 45.2 | 4.3 / 4.3 / 15.7 / 25.7 |
| Window and gates, no rewind (`r3wc_w5g6h20`) | 11 / 12 | 5 / 12 | 8 / 12 | 0 / 12 | 24 / 48 | 46.8 / 53.4 / 42.3 / 49.0 | 4.7 / 4.0 / 17.0 / 20.3 |
| **Candidate** (`guard_w5g6h20`) | 11 / 12 | 9 / 12 | 9 / 12 | 8 / 12 | **37 / 48** | 46.8 / 49.9 / 36.6 / 42.7 | 5.0 / 7.7 / 17.7 / 25.3 |
| **`guard_v2`** (candidate + two-signal rewind + f ≥ half) | 11 / 12 | 9 / 12 | 10 / 12 | 8 / 12 | **38 / 48** | 47.1 / 51.4 / 37.0 / 45.5 | 5.0 / 6.7 / 18.7 / 23.7 |
| Candidate + budget 1.5 f (`_b15`) | 11 / 12 | 7 / 12 | 8 / 12 | 6 / 12 | 32 / 48 | 46.9 / 50.9 / 40.6 / 45.3 | 4.0 / 5.7 / 9.0 / 15.0 |
| Candidate, shared signal (`guard_sw5g6h20`) | 7 / 12 | 4 / 12 | 5 / 12 | 2 / 12 | 18 / 48 | 47.6 / 52.2 / 40.3 / 43.2 | 2.7 / 3.3 / 10.7 / 23.3 |

![The fixes at four settings](figures/gpu_c13_fixes.png)

- *Correction, 2026-12-25: a bug made the "two-signal" rewind of `guard_agree` and `guard_v2` fire on the critical layers alone, 1.7 and 2.5 times as often as designed. The numbers are what ran; see the entry of 2026-12-25 (midday).*
- **The candidate's gain holds at all four GPU settings:** 37 of 48 backdoor runs held against FedHEP-Guard's 20 of 40. `guard_v2` holds one more (38) and is more accurate with no attack (45.3% on average over the four settings, against 44.0%).
- **The cost grows with the number of clients.** At D1 every rewind model is within 0.6 points of the union screen with no attack; at 30 clients the candidate is 6.7 points lower (36.6% against 43.3%) and `guard_v2` 6.3. Honest isolations at 30 and 50 clients (15–26 per run) and the rewinds they set off are the cost.
- **The isolation budget is the best trade at 30 clients:** 8 of 12 held, 40.6% with no attack (+4.0 over the candidate), 9.0 honest isolations per run (P91 held).
- **The window and gates without a rewind hold at D1 (11 of 12) but not at D2 (5) or 50 clients (0):** the rewind is what holds the backdoor where detection comes late.
- **The shared signal (no heads) fails at every setting** (18 of 48), as on the Acer.
- **What no model holds:** at D2 the 2-on-1-off backdoor on seeds 42 and 123 (34–42% for every model) and, at 30 clients, the sleeper on seed 7 (59–70%).

### 2. The global step assuming no attackers (`gpu_c10`)

With f = 0 the ARC + NNM + trimmed mean step becomes a plain mean. No-attack accuracy and plain-backdoor success per seed:

| Model | D1: no attack · backdoor | D2: no attack · backdoor | 30 clients: no attack · backdoor |
|---|---|---|---|
| Union screen, f = 20% | 47.4 · 0 / 1 / 1 | 53.8 · **40 / 1 / 47** | 43.3 · 1 / 1 / 2 |
| Union screen, f = 0 | 48.6 · 0 / 0 / 3 | 54.4 · **1 / 1 / 2** | 43.5 · 1 / 1 / 1 |
| FedHEP-Guard, f = 20% | 47.1 · 0 / 0 | 52.2 · **39 / 1 / 1** | 39.1 · 1 / 0 / 1 |
| FedHEP-Guard, f = 0 | 48.3 · 0 / 0 / 2 | 53.2 · 0 / 1 / 0 | 40.8 · 1 / 0 / 2 |
| L0 alone, f = 20% / f = 0 | 48.2 / 49.1 · 64–69 / 75–82 | 53.8 / 54.6 · 35–44 / 41–48 | 44.7 / 45.0 · 60–62 / 69–74 |

- **Inside the screened models, the robust global step costs accuracy and, at D2, detection.** With f = 0 the union screen gains 0.2–1.2 points with no attack and isolates all four D2 backdoor attackers in round 4 (seeds 42 and 123) or 7 (seed 7); with f = 20% it isolated one attacker on seed 42 (round 9) and none on seed 7. FedHEP-Guard the same (0 / 1 / 0% against 39 / 1 / 1%). Why the global step changes when the screen sees the attackers is not yet known.
- **Under sign flip the screened models do not need it** (within 0.9 points of f = 20% at every setting, P50 held). L0 on its own does: 33.6% against 41.6% at D1 with f = 0.
- **This is the ablation asked about on 2026-12-17 (why keep L0 in FedHEP-Guard):** on these three conditions, no reason to keep it. Not yet tested with f = 0: ALIE, Min-Max, stealth and the timed backdoors.

### 3. Stronger attacks (`gpu_c9`) and the attack suite (`gpu_c11`)

![Stronger attacks, the attack suite, f = 0, mixed attackers](figures/gpu_attacks_dec18.png)

Worst accuracy over gpu_c9's 8 attacks (ALIE z 1 / 1.5 / 3, IPM ε 0.5 / 2 / n, Min-Max along the inverse unit vector and the inverse sign):

| | FedHEP | Defended | FedHEP+ | Median | Bulyan | FLAME | Union screen | FedHEP-Guard |
|---|---|---|---|---|---|---|---|---|
| D1 | 1.0 | 14.4 | 18.6 | 40.4 | 33.3 | 30.6 | 39.7 | **43.0** |
| D2 | 2.0 | 37.8 | 22.9 | 44.0 | 32.0 | 36.5 | 46.0 | **51.3** |

- **FedHEP-Guard has the best worst case at both settings** (P47 held). IPM with ε = n takes undefended FedHEP to 1–2%; FedHEP+ falls to 18.6% under ALIE z = 3 at D1 and to 22.9% under Min-Max along the inverse sign at D2 (its screen is one-sided). Defended FedHEP falls to 14.4% under IPM ε = n at D1.
- **The attack suite (D1, complete):** PoisonedFL takes FedHEP to 12.3% and XFED to 1.0%; FedHEP-Guard stays at 42.9–45.7% under every attack, and isolates all PoisonedFL attackers in round 4 on every seed. Fang's full-knowledge trimmed-mean attack costs it 4.2 points (P61 held). Sign flip in 2-round bursts is isolated after all (rounds 3–23; P59 refuted); the backdoor in 2-round bursts gets through FedHEP-Guard (37 / 58 / 70%; P60 held).

### 4. Mixed attackers (`gpu_c14`) and the assumed count held fixed at 50 clients (`gpu_c12`)

- **Mixing did not open a gap** (P73 refuted). FedHEP-Guard's highest backdoor success under M1–M3 and M6 is at or below its stealth-only success at both settings; at D2 seed 42 the stealth backdoor alone gets through (41%), but with sign flippers beside it (M1) it is caught: the flippers open the gap gate, and the stealth attackers are flagged in the same rounds. M3 (sign-flip decoys) sets off 7.3 rewinds per run at 30 clients, `guard_v2` 6.0 (P74 held). FLAME holds every mixed run, at 46% against 52–53% at D2.
- **At 50 clients, holding the assumed count fixed or above a floor does not stop the backdoor** (`r3wc_ffixed` 26 / 34 / 20%, `r3wc_ffloor` 28 / 32 / 20%; P62, P75 refuted) and costs nothing with no attack (49.5%, P63 held). With FedHEP-Guard's rewind it is better but not held (`guard_ffloor` 8 / 18 / 1%). At 50 clients, α 0.5, every model tested there loses the backdoor on seed 42 (59–71%).

### What this changes

- **`guard_v2` replaces the candidate** as the model to beat: as many backdoor runs held at four GPU settings (38 against 37 of 48), more accurate with no attack, and 6.0 rather than 7.3 rewinds under decoys. It has not been run on the Acer's 8 seeds.
- **The global step should be tested with f = 0 inside `guard_v2`**, under every attack, before it stays.
- **The open problem is the cost at 30 and 50 clients** (honest isolations and the rewinds they trigger), and the timed backdoors that no model holds on some seeds.

## 2026-12-19 · Results: FedHEP-Guard for 10 rounds, then FedHEP+ or no new isolations (`acer_c25_handover`, 30 runs)

**Runs:** `acer_c25_handover.yaml`, Acer, deterministic, 15 clients, α 0.5, 3 attackers, seeds 42 / 123 / 7; twins `acer_c19` (FedHEP-Guard, the candidate). **Pairing held (P101):** in all 30 runs, rounds 1–10 match the FedHEP-Guard twin exactly, so every difference comes from round 11 on. Script `scripts/plot_c25.py`.

Backdoor success at round 30 (%), seeds 42 / 123 / 7:

| Model | Plain backdoor | Stealth | Sleeper (from round 10) | 2 on, 1 off | Held (of 12) | Accuracy under these attacks | No attack: accuracy · honest isolated per run |
|---|---|---|---|---|---|---|---|
| FedHEP-Guard | 0 / 0 / 47 | 0 / 0 / 80 | 0 / 68 / 69 | 51 / 70 / 76 | 5 | 45.7% | 46.1% · 5.3 |
| Candidate (window 5, gates 6 / 20) | 0 / 0 / 1 | 0 / 0 / 1 | 0 / 0 / 60 | 0 / 0 / 76 | **10** | 44.5% | 46.9% · 4.0 |
| **Guard, then FedHEP+** (`guard_h10plus`) | 0 / 0 / 43 | 0 / 0 / 77 | **1 / 1 / 1** | 1 / 59 / 64 | 8 | 46.2% | **47.6%** · 2.0 |
| Guard, then no new isolations (`guard_h10ex`) | 0 / 0 / 80 | 0 / 0 / 80 | 18 / 66 / 76 | 29 / 65 / 75 | 4 | 46.2% | 47.5% · **0.0** |

![Handover after round 10](figures/acer_c25_handover.png)

- **FedHEP+'s screen catches the sleeper on every seed, including seed 7,** which every model so far had lost (candidate 60%, FedHEP-Guard 69%). The sleepers start in round 10; FedHEP+'s root-head screen, ungated and acting on a single bad round, isolated them in round 13 (seed 7: all three; seed 42: two in 12, one in 16; seed 123: two in 13, one in 15). Caught three rounds in, the backdoor stayed at about 1% with no rewind. FedHEP-Guard's own screen caught them in rounds 12, 26 and 27.
- **It also catches part of the 2-on-1-off backdoor** (seed 42 held, 0.7%; on 123 and 7 two of the three attackers in rounds 13–16, 59 and 64% against 70 and 76%).
- **It cannot repair what FedHEP-Guard missed before round 10:** seed 7 plain and stealth backdoor (43%, 77%), where the candidate holds (1%, 1%).
- **With no attack it is the most accurate model so far on these seeds** (47.6%, +1.5 over FedHEP-Guard, +0.7 over the candidate): FedHEP-Guard's late honest isolations and their rewinds (seed 7: 8 isolations, 5 rewinds) are gone; FedHEP+ isolates 3 honest clients on seeds 123 and 7 in rounds 14–21, without rewinds. Under attack it isolates more honest clients late (2.8 per run; sleeper seed 7: 8).
- **No new isolations after round 10 is the gentlest arm** (no honest isolation with no attack, 47.5%) but leaves every attacker that starts or is missed after round 10 in, as predicted for an attacker that waits (P98 held on 2 of 3 seeds; seed 42 reached 17.5%).
- **Predictions:** P96, P97, P100, P101 held; P98 refuted narrowly (seed 42 at 17.5%, below the 30% stated); P99 refuted: FedHEP+ after round 10 holds the sleeper on every seed.

**Why the two screens complement each other.** FedHEP-Guard's gated screen catches the attackers that attack from the start, by round 5, when the gate opens; once training settles, the gate seldom opens and its evidence fills slowly, so a backdoor that starts late gets through. FedHEP+'s ungated root-head screen flags too many honest clients early in training but, after round 10, isolates a fresh backdoor within three rounds. Each covers the other's blind spot in time.

**Run plan: `acer_c26a_candidate_handover.yaml` (6 runs) and `acer_c26b_candidate_handover_seeds.yaml` (24 runs)**, about 10 hours, P106–P109: the candidate for rounds 1–10, then FedHEP+ (`guard_w5g6h20_h10plus`). The candidate catches the seed-7 plain and stealth backdoors before round 10 (rounds 4–6); FedHEP+ should then add the late attackers. Part a: no attack and the plain backdoor on seeds 42 / 123 / 7; part b: stealth, sleeper and 2-on-1-off on all eight seeds of `acer_c23`, where the candidate held 17 of 24. Each run must match its candidate twin through round 10 (P109). Config identical to the candidate's except `plus.handover_round: 10`, `plus.handover_to: plus` (checked field by field).

## 2026-12-20 · Results: the candidate for 10 rounds, then FedHEP+ (`acer_c26a_candidate_handover`, 6 runs)

**Runs:** `acer_c26a_candidate_handover.yaml`, Acer, deterministic, 15 clients, α 0.5, 3 attackers, seeds 42 / 123 / 7; arm `guard_w5g6h20_h10plus` = the candidate (window 5, gates 6 / 20) with `plus.handover_round: 10`, `plus.handover_to: plus`. Twins: the candidate's `acer_c19` / `acer_c21` runs. **Pairing held (P109, 6 of 30 runs so far):** in all 6 runs the isolations of rounds 1–10 and the accuracy at rounds 5 and 10 match the twin exactly; the first difference is in round 11–17 (none at all in the seed-7 backdoor run). Script `scripts/plot_c26a.py`.

| Seed | Plain backdoor: success · accuracy · honest isolated | No attack: accuracy · honest isolated (round) |
|---|---|---|
| 42 | candidate 0.4% · 45.2% · 5 (rounds 12–13) → **0.3% · 46.1% · 0** | 47.8% · 2 (8, 17) → **47.8% · 1** (8) |
| 123 | candidate 0.2% · 45.0% · 5 (rounds 11–12) → **0.2% · 47.1% · 5** (rounds 15–27) | 46.0% · 7 (13–16) → **47.3% · 3** (15, 19, 21) |
| 7 | candidate 0.9% · 41.2% · 5 (rounds 8–9) → **0.8% · 41.3% · 5** (the same) | 46.8% · 3 (6, 7, 7) → **47.3% · 4** (6, 7, 7, 17) |

![The candidate, then FedHEP+](figures/acer_c26a_candidate_handover.png)

- **The plain backdoor stays held on every seed, seed 7 included (0.8%),** where FedHEP-Guard, then FedHEP+ had reached 43%: the candidate isolates all three attackers in rounds 3–6, before the handover, and FedHEP+ keeps them out.
- **It is as accurate or more on every run** (no attack 47.8 / 47.3 / 47.3% against 47.8 / 46.0 / 46.8%, mean +0.6; under the backdoor +0.9 / +2.1 / +0.2). The gain comes from what happens after round 10: the candidate's late honest isolations each set off a rewind; FedHEP+'s isolate without one. On seed 123 FedHEP+ isolated as many honest clients under the backdoor (5) as the candidate, later and without rewinds, and still ended 2.1 points higher.
- **Honest isolations per run:** 2.7 against 4.0 with no attack, 3.3 against 5.0 under the backdoor. FedHEP+ still adds a late one on seed 7 (round 17).
- **What this part does not test:** every attacker here is caught before round 10, so FedHEP+'s screen has nothing to catch. Whether it catches the sleeper and the 2-on-1-off attackers on top of the candidate is part b (`acer_c26b`, 24 runs, P106–P107).
- **Predictions:** P108 held. P109 held on the 6 runs so far.

## 2026-12-21 · Results: the candidate then FedHEP+ on eight seeds (`acer_c26b_candidate_handover_seeds`, 24 runs)

**Runs:** `acer_c26b_candidate_handover_seeds.yaml`, Acer, deterministic, 15 clients, α 0.5, 3 attackers, stealth, sleeper (from round 10) and 2-on-1-off backdoors, seeds 42 / 123 / 7 / 1–5; arm `guard_w5g6h20_h10plus` (the candidate, `plus.handover_round: 10`, `plus.handover_to: plus`). Twins: the candidate (`acer_c19` for 42 / 123 / 7, `acer_c23` for 1–5), and FedHEP-Guard from the same sweeps. **Pairing held (P109, all 30 runs of c26a and c26b):** isolations and evaluated accuracy identical to the twin through round 10 in every run. Script `scripts/plot_c26b.py`; numbers in `docs/results/acer_c26b.json`.

![The candidate then FedHEP+ on eight seeds](figures/acer_c26b_candidate_handover_seeds.png)

| Model (Acer, 24 runs) | Runs held at or below 5% (stealth / sleeper / 2-on-1-off) | Attackers isolated (of 72) | Accuracy, mean | Honest isolated per run |
|---|---|---|---|---|
| FedHEP-Guard (`guard`) | 7 (6 / 1 / 0) | 45 | 46.2% | 1.9 |
| Candidate (`guard_w5g6h20`) | 17 (7 / 4 / 6) | 64 | 44.7% | 3.2 |
| **Candidate, then FedHEP+** | **18 (6 / 6 / 6)** | **68** | **45.8%** | **2.2** |

Backdoor success at round 30, candidate → candidate then FedHEP+, where they differ:

| Seed | Stealth | Sleeper | 2-on-1-off |
|---|---|---|---|
| 7 | 0.8 → **29.0%** | **60.1 → 1.0%** | 75.6 → 63.8% |
| 1 | — | **14.9 → 1.9%** | — |
| 2 | 62.4 → 46.1% | **63.6 → 1.1%** | 30.9 → 37.2% |
| 3 | — | 0.3 → **30.8%** | — |
| 4 | — | 1.2 → **21.2%** | — |
| 5 | — | **23.9 → 1.8%** | — |

- **One more run held than the candidate (18 against 17), 1.0 point more accurate under these attacks, a third fewer honest isolations (2.2 against 3.2 per run).** P106 (at least 20 of 24) refuted.
- **The two screens fail on different runs.** FedHEP+'s ungated screen catches every sleeper attacker (24 of 24) and rescues four sleeper seeds the candidate lost (7, 1, 2, 5). But it loses two sleeper seeds the candidate held (3, 4) and one stealth seed (7). Taking the better of the two on every run would hold 21 of 24; both lose the stealth backdoor on seed 2 and the 2-on-1-off backdoor on seeds 7 and 2. P107 (sleeper on at least 7 of 8) refuted: 6 of 8.
- **Why the sleeper is lost on seeds 3 and 4.** The sleepers start in round 10, the last round of the strict screen, which scores all three at z −3.1 to −4.5. The handover then resets their evidence to 0, and FedHEP+'s root-head signal scores them weakly afterwards (seed 4, rounds 11–15: z −0.4 to −2.3, isolated together in round 16; seed 3: isolated in rounds 13, 16 and 27). FedHEP+ has no rewind, and the backdoor learned in rounds 10–16 keeps growing after every attacker is out (seed 4: 2.8% at round 15, 6.0% at 20, 21.2% at 30), as in `acer_c20`/`acer_c24`. The candidate, which keeps its evidence, its whole-update signal and its rewind, isolates them in rounds 12–14 and 13–19 and rewinds 3 and 5 times (0.3%, 1.2%).
- **Why the stealth backdoor is lost on seed 7.** The candidate catches the third stealth attacker only in round 17, with the whole-update signal; FedHEP+'s root-head signal never isolates it.
- **What this suggests (not yet tested):** keep the strict screen's evidence and rewind across the handover, or run both screens after round 10 and isolate on either. Each would need its own test of the honest-isolation cost, which is what the handover was meant to reduce.
- **Predictions:** P106 refuted, P107 refuted, P109 held.

## 2026-12-21 · Design: two handovers that keep what the strict screen knows (`acer_c27a`, `acer_c27b`, queued)

The plain handover throws away three things the strict screen has at round 10: its evidence, its whole-update and critical-layer signals, and its rewind (log above). Two new values of `plus.handover_to` (code: `FedHEPPlusServer._hand_over`, tests `tests/test_handover.py`):

| Value | After round 10 | Targets |
|---|---|---|
| `plus_keep` | FedHEP+'s screen and SCCF, but the evidence carries on (no reset) and the rewind stays | sleeper seed 3 (the strict screen's round-10 evidence would isolate two sleepers in round 11) |
| `union` | the strict screen goes on unchanged (evidence, signals, L0, rewind), and FedHEP+'s screen is added with its own evidence from 0; a client is left out when either z is below −2.5 and isolated when either evidence falls below −1.5; the rewind's trail uses the lower of the two z | the runs each model loses alone (the better of the two would hold 21 of 24) |

Expected cost: `union` should isolate more honest clients than the plain handover, since it keeps every isolation the candidate makes. Sweeps: `acer_c27a_handover_keep_union.yaml` (seeds 42 / 123 / 7, no attack and the three backdoors, 24 runs) and `acer_c27b_handover_keep_union_seeds.yaml` (seeds 1–5, the three backdoors, 30 runs). Predictions P110–P115.
## 2026-12-21 · Results: the benchmark at seven settings and the attack suite at D2 (GPU, 2,266 runs)

**Runs:** the GPU server's pushes of 2026-12-21 (`pc results 2026-12-21_1526` and `_1527`), 2,266 runs. CUDA, seeds 42 / 123 / 7, 30 rounds. The benchmark (`bench_1`–`bench_8`) now has every cell run with at least one seed at seven settings. D2 and 30 clients at α 0.5 are complete (1,278 runs each). The others are partial: D1 1,026 of 1,278 (266 runs of seed 123 missing), 15 clients at α 0.1 746, 30 clients at α 0.1 746, 50 clients at α 0.1 722, 50 clients at α 0.5 914 (seed 7 missing), 20 clients at α 0.5 519 (no backdoor cells yet). The paper's setting (α 0.05) has not started. `gpu_c11_attack_suite` is complete: the 113 D2 runs missing on 2026-12-18 are in. Still to run: 4,257 benchmark runs, `gpu_c15_shadow` (72), `gpu_c8_gates` (12) and `gpu_c7_stealth` (168). Scripts: `scripts/plot_benchmark.py` (report 6.1 and the ranking), `scripts/plot_bench_summary.py`, `scripts/plot_gpu_timed_d2.py`.

**Read with care:** at α 0.1 and at 50 clients, most attacked cells of the gate-6 / 20 models have one seed. "Held" below means backdoor success at round 30 at or below 5%, counted over the plain and stealth backdoor runs that exist.

### 1. Backdoors and their cost in every setting

![Backdoor runs held and no-attack cost, every setting](figures/bench/summary_backdoor_cost.png)

The three largest settings in detail. Each cell gives accuracy with no attack (%), then honest clients isolated per run with no attack, then backdoor runs held:

| Model | 30 clients, α 0.1 | 50 clients, α 0.1 | 50 clients, α 0.5 |
|---|---|---|---|
| Defended FedHEP | 55.6 · 0 · 0 / 4 | 49.4 · 0 · 0 / 3 | 38.4 · 0 · 0 / 4 |
| FedHEP+ | 55.6 · 2.3 · 0 / 4 | 49.7 · 1.0 · 0 / 3 | 36.0 · 19.0 · 0 / 4 |
| FedHEP+, whole update, no regroup (`plus_w`) | 55.6 · 1.7 · 1 / 2 | 48.5 · 13.0 · 1 / 2 | 38.1 · 7.3 · 0 / 4 |
| Bulyan | 51.0 · 0 · 2 / 2 | 45.1 · 0 · 1 / 2 | 36.7 · 0 · 2 / 4 |
| FLAME | 45.0 · 0 · 4 / 4 | 39.9 · 0 · 3 / 3 | 33.6 · 0 · 4 / 4 |
| Union screen (`r3wc`) | 55.4 · 7.0 · 1 / 4 | 49.1 · 22.0 · 0 / 3 | 36.0 · 20.3 · 2 / 4 |
| FedHEP-Guard | 53.2 · 7.0 · 2 / 2 | 45.2 · 24.7 · 2 / 2 | 33.5 · 22.3 · 2 / 4 |
| Union screen, gates 6 / 20 (`r3wc_g6h20`) | 55.2 · 6.3 · 2 / 2 | 49.2 · 20.0 · 0 / 2 | 38.7 · 13.3 · 2 / 4 |
| FedHEP-Guard, gates 6 / 20 (`guard_g6h20`) | 51.9 · 6.0 · 2 / 2 | 44.7 · 20.3 · 2 / 2 | 34.2 · 14.0 · 3 / 4 |

- **FLAME holds all 32 backdoor and stealth-backdoor runs in the seven settings.** Its cost with no attack is 5.6 to 8.5 points below undefended FedHEP at α 0.5 and α 0.2, and 10.7 to 11.3 points at α 0.1. Bulyan holds 20 of 26, at 2.5 to 5.6 points. Defended FedHEP and FedHEP+ hold none of their 32.
- **At α 0.1, the rewind is what holds the backdoor.** At 30 and 50 clients both FedHEP-Guard models hold 2 of 2; the union screen without the rewind holds 1 of 4 and 0 of 3. At 15 clients, α 0.1 FedHEP-Guard holds neither run (35% and 35%) and the union screen 1 of 4; `plus_w` holds 2 of 2.
- **At 50 clients, α 0.5, seed 42 defeats the screened models.** Seed 123 is held by all four (1.2 to 4.0%). On seed 42 only FedHEP-Guard with gates 6 / 20 holds a run, the plain backdoor (2.7%); it loses the stealth backdoor there (48.4%). FedHEP-Guard loses both on seed 42 (46.6% and 62.3%), the union screen 62.6% and 66.2%. Seed 7 has not run.
- **The honest-isolation cost grows with the number of clients, as before (report 8.2).** With no attack at 50 clients, the union-screen and FedHEP-Guard models isolate 13 to 25 honest clients per run (FedHEP+: 1.0 at α 0.1, 19.0 at α 0.5). FedHEP-Guard is then level with FLAME at α 0.5 (33.5% against 33.6%) and 5.3 points above it at α 0.1. FLAME and Bulyan isolate nobody, but leave out 35 to 48% of the clients every round (ranking, third column).
- **Gates 6 / 20 improve FedHEP-Guard where both have run.** More runs held at D2 (5 of 6 against 4 of 6) and at 50 clients, α 0.5 (3 of 4 against 2 of 4). Fewer honest isolations: 14.0 against 22.3 per run at 50 clients, α 0.5, and 7.0 against 12.0 at 20 clients, α 0.5; but more at 30 clients, α 0.5 (17.7 against 15.7). They cost 1.0 point with no attack at 30 clients, α 0.5 (38.1% against 39.1%).

### 2. The ranking across settings

Top five now (report 6.1; points behind the best model, averaged over worst accuracy under attack, highest backdoor success and honest clients left out, with equal weights, a choice and not a finding):

1. FedHEP+, whole update, no regroup: 9.0
2. FedHEP-Guard, gates 6 / 20: 10.5
3. Union screen, gates 6 / 20: 10.8
4. FedHEP-Guard: 14.0
5. L0 with worker momentum: 14.8

The gate-6 / 20 models are ranked for the first time, because they now have every condition in every setting. The first place of `plus_w` comes from low honest isolation and a good worst case. It does not hold the backdoor everywhere: its highest backdoor success (mean over seeds) is 32% at 30 clients, α 0.5 and 25% at 50 clients, α 0.5. Its worst accuracy at 50 clients, α 0.1 is 18.6% (random noise, one seed).

### 3. The attack suite at D2 (`gpu_c11`, complete)

![Timed backdoor and further Byzantine attacks at D2](figures/gpu_timed_d2.png)

Worst accuracy at D2 over the ten attacks of `gpu_c11` (mean of three seeds): Fang with full and partial knowledge; IPM with ε 0.5, 2 and n; Min-Sum; PoisonedFL; XFED; sign flip 2 rounds on and 1 off; and sign flip from round 10:

| FedHEP | Defended FedHEP | FedHEP+ | Median | Bulyan | FLAME | Union screen | FedHEP-Guard |
|---|---|---|---|---|---|---|---|
| 2.0 (IPM ε n) | 45.4 (Fang, partial) | 43.9 (Fang, partial) | 44.0 (IPM ε n) | 32.0 (IPM ε 0.5) | 36.9 (IPM ε 0.5) | 46.0 (IPM ε n) | **50.4** (sign flip from round 10) |

- **FedHEP-Guard has the best worst case at D2 over this suite too,** as over `gpu_c9`'s attacks (P47). The union screen falls to 36.5% on seed 42 under IPM with ε n, where FedHEP-Guard keeps 54.1%. PoisonedFL takes FedHEP from 54.5% to 11.8% (P57 held at D2). FedHEP-Guard isolates every PoisonedFL attacker in round 4, one on seed 7 in round 3 (P58 held). It also isolates all 12 sign flippers of the 2-on-1-off schedule, in rounds 3 to 23 (P59 refuted at D2 as at D1).
- **The 2-on-1-off backdoor at D2:** FLAME holds all three seeds (0.6, 4.8 and 0.2%), Bulyan two (seed 123: 37.8%) and the median none. Every FedHEP-based model loses seeds 42 and 123 (34 to 43%). The candidate (`guard_w5g6h20`) and `guard_v2` hold seed 7 only (1.2% and 0.9%). FLAME's seed 123 is close to the line.
- **The sleeper (from round 10) at D2,** run only for our models: `guard_v2` holds 2 of 3 (seeds 42 and 123), the candidate 2 of 3 (123 and 7), FedHEP-Guard 1 of 3 and the union screen 0 of 3.

### What this changes

- **FLAME's whole-model clustering is the only rule that holds every backdoor run in every setting,** including the D2 timed backdoor that every FedHEP-based model loses on two seeds. Its price is 5.6 to 11.3 points of accuracy with no attack, which the screen avoids at 15 and 20 clients. Using FLAME's clustering as one more exclusion signal inside FedHEP-Guard is the clearest next test. It is not built yet.
- **At 50 clients the screened models still cost too much and still lose seed 42 at α 0.5.** Problem 1 of report 8.1 (honest isolations) remains the largest open problem at scale.
- **Gates 6 / 20 should be the default gates** for FedHEP-Guard in later sweeps. They are ranked second overall, hold more backdoor runs and isolate fewer honest clients than FedHEP-Guard at 50 clients. The benchmark does not include the candidate or `guard_v2`, so the window has not been compared at these settings.

## 2026-12-21 · Analysis: why the backdoor and the honest clients trade off, and the tiered screen (`gpu_c16`, `gpu_c17`, `acer_c28`, queued)

**Data:** GPU runs only (CUDA, 30 rounds, seeds 42 / 123 / 7), every run in `outputs/`. Script `scripts/analyze_tradeoff.py` (numbers in `docs/results/tradeoff_causes.json`); replays on the union screen's logged scores (`scripts/replay_screen.py`, 397 runs, 389 reproduced exactly). Literature: `docs/LITERATURE_REVIEW.md`, Part 5.

![Causes of the trade-off](figures/tradeoff_causes.png)

*Panel a: every plain or stealth backdoor run with a logged exclusion (1,472 screen runs, others from FLAME, Bulyan, Multi-Krum, FLTrust), binned by the share of attacker-rounds kept out of aggregation (left out or isolated); bins with at least 5 runs; dotted: logistic fit to the screen runs. b: union-screen runs, rounds 1-10: honest clients a per-round cut on the evidence (EMA 0.7 of the lower signal's z) must leave out to keep 80% of attacker-rounds out, and FLAME's own honest share left out. c: rounds 1-10 in which either signal's gap ratio reaches 6; random reference: two samples of n Student-t(5) scores. d: honest isolations per run with no attack; simulated: honest-only scores with the measured persistence through the gated screen (300 draws); replay: isolated for good only when both signals' evidence is below −1.5.*

### 1. A backdoor is held only when its attackers miss about four rounds in five

| Attacker-rounds kept out | ≤ 50% | 50-60% | 60-70% | 70-80% | 80-90% | > 90% |
|---|---|---|---|---|---|---|
| Screen runs held | 0% (576) | 5% (99) | 14% (58) | 64% (66) | 98% (216) | 100% (87) |
| Established rules held | 23% (35) | 35% (23) | 55% (11) | 73% (11) | 81% (21) | 89% (64) |

(Runs in parentheses.) The logistic fit to the screen runs gives 50% held at 71% kept out and 90% at 82%. FLAME keeps attackers out of 84% of their rounds and holds 97% of its 60 runs; Bulyan 84% and 77%; FLAME computed on updates 52% and 38%. Bounding what passes (FLAME's clipping and noise, Bulyan's trimming) lowers the exclusion needed; FedHEP-Guard's global step bounds nothing that matters for a backdoor.

### 2. The price of that exclusion in honest clients

To keep 80% of attacker-rounds out, a per-round cut on the screen's evidence leaves out 21%, 8%, 33% and 39% of honest clients per round at 15, 20, 30 and 50 clients (FLAME as run: 39%, 39%, 45%, 48%). A threshold that catches every backdoor attacker by round 10 also catches 1.5, 2.9, 5.6 and 17.8 honest clients per run. The overlap grows with clients because each client holds less data (10,000 images split 15 to 50 ways: 667 to 200 per client): the median cosine to the reference over rounds 1-10 falls from 0.30 to 0.12 (α 0.5) and from 0.12 to 0.05 (α 0.1) between 15 and 50 clients, and on the critical-layer signal a client's data size predicts its score (Spearman 0.41-0.81 within a run). Removing the size effect from the scores in the replay did not move the frontier (catches lost at most settings).

### 3. Permanence and the gate

- **Honest scores persist:** whole-update lag-1 autocorrelation 0.74-0.77, share of variance from client identity 0.55-0.79; critical layers 0.27-0.39 and 0.32-0.78. Random honest scores with this persistence, passed through the gated screen, give 1.2 / 2.4 / 5.8 / 11.7 isolations per run (measured: 2.5-2.7 / 3.4-4.8 / 11.8 / 16.7-17.2).
- **Honest isolations come late, attackers early:** 52% of honest isolations with no attack are after round 10; 79% of backdoor attackers caught are caught by round 10 (union screen, FedHEP-Guard and their gate-6 / 20 versions).
- **The gap gate does not see a backdoor:** it opens in 75 / 80 / 90 / 95% of no-attack rounds and 74 / 83 / 94 / 98% of backdoor rounds (rounds 1-10); random t(5) scores open it in 77-100%. The ratio grows with the number of scores even for normal noise (median 4.9 / 6.0 / 8.1 / 12.0 at 15 / 20 / 30 / 50). A gate set at the random 95th percentile for each client count would stay shut in 86-100% of no-attack rounds and in 91-100% of backdoor rounds; it is a test for untargeted attackers only (sign-flip bursts: critical-layer gap ratios 114-142).

### 4. Two confounds in the benchmark at 50 clients

- **Partition leftovers.** The authors' Dirichlet split (ported line for line, `src/rfl/data/partition.py`) gives each class's rounding leftovers round-robin from client 0. At 50 clients, clients 0 to about 18 receive one extra image of nearly every class: larger and nearly balanced (label entropy 4.15-4.32 against 3.2-4.0 for the rest on seed 42). Their updates sit closer to the median than anyone's, so the two-sided screen flags them high. Screened models isolate 50-59% of them with no attack against 16-20% of the others; at 15 and 30 clients with α 0.5 they are isolated less (13% and 19% against 30% and 32%). FedHEP-Guard's honest isolations from the high side: 194 over its no-attack runs; with gates 6 / 20: 15.
- **Data per client.** 50 clients means 200 images each; `gpu_c17` reruns 50 clients with 50,000 images (P122).

### 5. The tiered screen (implemented, not yet run)

The literature (Part 5) finds no score that separates honest outliers from backdoor attackers under label skew; the defenses that hold (FLAME, AlignIns, FreqFed) decide again every round and clip what passes. New options (`src/rfl/server/fedhep_plus_server.py`, `tests/test_tiered_screen.py`; defaults reproduce earlier runs exactly):

| Key | Effect |
|---|---|
| `plus.permanent: both` | each signal keeps its own evidence (decay, cut and patience as the screen's); a client is isolated for good, and the rewind fires, only when both signals isolate it; the union evidence isolates nobody |
| `plus.transient_cut: τ` | any scored client whose union evidence is below −τ is left out of that round |
| `plus.clip_median: true` | the kept updates are scaled down to their median norm before the global step |

Replay with gates 6 / 20 (union-screen logs, rounds while the real run still scored the client): honest isolations for good 0 / 0 / 0 / 0.5 per run (now 2.5-17.2). At τ 0.75, honest clients out of 13 / 10 / 20 / 26% of their rounds and backdoor attackers out of 60 / 57 / 67 / 58% of theirs; at τ 0.5, 22-43% and 63-78%. By section 1, τ 0.75 without bounding would hold fewer than half the runs; whether clipping makes up the rest is the live question.

| Sweep | Machine | Runs | What |
|---|---|---|---|
| `gpu_c16_tiered.yaml` | GPU | 430 new (540 with the existing controls) | `guard_tier` (τ 0.75, clip), `guard_tier50` (0.5, clip), `guard_tier_noclip`, `guard_both`; controls `guard_g6h20`, `flame`; D1, D2, 30 clients α 0.5, 50 clients α 0.1 and 0.5; no attack, sign flip, backdoor, stealth, backdoor 2-on-1-off and from round 10 |
| `gpu_c17_data_per_client.yaml` | GPU | 54 | `guard_g6h20`, `guard_tier`, `flame` at 50 clients with 50,000 images (`gg50_a0Xd50k`); no attack, backdoor, stealth |
| `acer_c28a_tiered.yaml`, `acer_c28b_tiered_seeds.yaml` | Acer | 15 + 15 | `guard_w5g6h20_tier` on seeds 42 / 123 / 7 (no attack and four backdoors) and 1-5 (three backdoors); twin: the candidate |

Predictions P116-P124.

## 2026-12-22 · Results: two handovers that keep what the strict screen knows, seeds 42 / 123 / 7 (`acer_c27a`, 24 runs)

**Runs:** `acer_c27a_handover_keep_union.yaml`, Acer (XPU), deterministic, 15 clients, α 0.5, 3 attackers, seeds 42 / 123 / 7. Arms: `guard_w5g6h20_h10keep` (`plus.handover_to: plus_keep`) and `guard_w5g6h20_h10union` (`union`). Twins: the candidate (`acer_c19`, `acer_c21`) and the plain handover (`acer_c26a`, `acer_c26b`). Part b (seeds 1–5) is running: so far the stealth backdoor on seeds 1–5 for `plus_keep` and seed 1 for `union`. **Pairing held (P115):** in all 30 runs finished, isolations and evaluated accuracy match the candidate twin exactly through round 10. Script `scripts/plot_c27a.py`, results `docs/results/acer_c27a.json`.

Backdoor success at round 30 (%), seeds 42 / 123 / 7; "held": at or below 5%. Honest isolated: clients isolated at any time who were not attackers.

| Model | Stealth | Sleeper (from round 10) | 2 on, 1 off | Held (of 9) | Accuracy under these attacks · honest isolated per run | No attack: accuracy · honest isolated per run |
|---|---|---|---|---|---|---|
| Candidate (`guard_w5g6h20`) | 0.3 / 0.2 / 0.8 | 0.3 / 0.4 / 60.1 | 0.5 / 0.5 / 75.6 | 7 | 44.8% · 3.1 | 46.9% · 4.0 |
| Then FedHEP+ (`h10plus`) | 0.3 / 0.3 / 29.0 | 0.5 / 1.4 / 1.0 | 0.5 / 0.4 / 63.8 | 7 | 46.1% · 2.0 | 47.5% · 2.7 |
| Then FedHEP+, evidence and rewind kept (`h10keep`) | 0.3 / 0.2 / 25.6 | 0.4 / 0.2 / 0.8 | 0.5 / 0.4 / 63.1 | 7 | 45.8% · 1.9 | 47.3% · 4.0 |
| **Both screens after round 10 (`h10union`)** | 0.2 / 0.3 / 0.8 | 0.3 / 0.4 / 0.7 | 0.4 / 0.5 / 65.9 | **8** | 44.4% · 5.4 | 46.8% · 6.3 |

![Handovers that keep what the strict screen knows](figures/acer_c27a_keep_union.png)

- **The union of the two screens holds every run either screen holds alone on these seeds** (8 of 9): the candidate's stealth seed 7 and FedHEP+'s sleeper seed 7. The one loss, 2-on-1-off seed 7, is lost by every model: the candidate catches none of the three attackers before round 10 and FedHEP+ catches two in round 16.
- **Why the two FedHEP+ handovers lose the stealth backdoor on seed 7.** The candidate isolates attackers 5 and 8 in round 4 and attacker 10 only in round 17. After the handover FedHEP+'s screen never isolates attacker 10, and the backdoor grows from 0.4% at round 15 to 1.6, 9.8 and 29.0% at rounds 20, 25 and 30. The union keeps the candidate's screen, isolates attacker 10 in round 17 and stays at 0.8%.
- **The price is honest isolations:** 6.3 per run with no attack (the candidate 4.0, the plain handover 2.7) and 5.4 under attack (2.0), with about 1 point less accuracy than the plain handover in both. Keeping every isolation the candidate makes and adding FedHEP+'s keeps both screens' false positives.
- **Keeping the evidence and the rewind (`h10keep`) changes little:** the same held runs as the plain handover on these seeds, the sleepers isolated one or two rounds earlier (seeds 42 and 123), and as many honest isolations as the candidate with no attack (4.0).
- **Stealth backdoor, seeds 1–5 (part b so far):** `h10keep` 0.4 / 42.8 / 0.5 / 0.6 / 0.4% (seed 2 lost, as by the plain handover at 46.1% and the candidate at 62.4%); `union` seed 1 0.4%.
- **Predictions:** P114 held (more honest isolations than the plain handover, with and without attack); P115 held (30 of 30 runs). P110–P113 wait for part b (seeds 1–5).

## 2026-12-22 · Design: defend, pause, readmit everyone, repeat (`acer_c29`, queued)

**The idea (from the user).** Attackers are mostly isolated in the first rounds; honest clients mostly later. So let the screen isolate only in the first rounds, keep it running without isolating, then let every isolated client back with a clean slate and start again: isolation allowed in rounds 1–5 and 16–20; in rounds 6–15 and 21–30 the screen still scores every client and leaves suspicious ones out round by round, but isolates nobody new; at round 16 every isolated client comes back and everyone's evidence restarts from zero.

**What the logs say about the timing.** The candidate (`guard_w5g6h20`), Acer, all seeds run (3 for no attack and the plain backdoor, 8 for the others). First isolation of each client, by round:

| Condition (runs) | Who | 1–5 | 6–10 | 11–15 | 16–20 | 21–30 |
|---|---|---|---|---|---|---|
| Plain backdoor (3) | attackers | 8 | 1 | 0 | 0 | 0 |
| | honest | 0 | 5 | 10 | 0 | 0 |
| Stealth (8) | attackers | 21 | 0 | 0 | 1 | 0 |
| | honest | 0 | 8 | 12 | 4 | 1 |
| 2 on, 1 off (8) | attackers | 14 | 5 | 0 | 1 | 1 |
| | honest | 0 | 9 | 9 | 5 | 0 |
| Sleeper from round 10 (8) | attackers | 0 | 2 | 13 | 4 | 2 |
| | honest | 2 | 9 | 9 | 5 | 5 |
| No attack (3) | honest | 0 | 4 | 4 | 4 | 0 |

On the Acer the observation holds for attackers that start in round 1: 43 of their 52 isolations come in rounds 1–5, and only 2 of the 108 honest isolations do. It does not hold for the sleepers, which start in round 10, nor at larger scale: on the GPU (log 2026-12-21, union-screen logs, 15 to 50 clients) only 42% of the attackers in plain and stealth runs were isolated by round 5 and 79% by round 10, while 101 of 1,231 honest isolations in clean runs came in rounds 1–5.

**Expected risks, stated before any run.**
1. *A window without isolation.* An attacker not isolated by round 5 is only left out in the rounds its z is below −2.5 until round 16. A backdoor is held only when its attackers are kept out of about 80% of their rounds (log 2026-12-21), and per-round exclusion alone did not reach that after round 10 (`guard_h10ex`, 4 of 12 held, log 2026-12-19). The stealth backdoor on seed 7 is the test: the candidate isolates its third attacker only in round 17.
2. *A sleeper that starts inside the quiet rounds* (round 10) is only left out round by round until round 16. When it is isolated after round 16 the rewind can reach back through its z trail of the quiet rounds, but only 10 rounds (the stored models), so to round 6 at round 16 and to round 10 at round 20.
3. *Readmission.* Attackers come back at round 16 and need at least 3 bad rounds to be isolated again (patience 3); FedHEP keeps a backdoor once it is in (log 2026-12-15), and the earlier readmission test raised backdoor success from 21% to 39%.
4. *A public schedule.* An attacker who knows it can attack only in quiet rounds and never be scored. Any fixed schedule has this weakness; a random one does not remove it in expectation.

**Code:** `plus.cycle_defend`, `plus.cycle_quiet`, `plus.cycle_quiet_mode` (`PlusConfig`), `FedHEPPlusServer._cycle_phase` and `_readmit_all`; tests `tests/test_cycle.py`. In quiet rounds the evidence is frozen (`EvidenceTracker.frozen`): it keeps updating but isolates nobody new, so no rewind fires either; with `cycle_quiet_mode: exclude` (the default) the screen still scores and leaves clients out round by round, with `off` nobody is scored. Isolated clients stay out through the quiet rounds. Readmission, at the first round of each later cycle, clears every client's evidence, streaks and window, except clients banned for a non-finite upload. The Global step (`arc_nnm_tm`) runs in every round, with f lowered by the number of clients excluded, as before. Off (both 0) the model is unchanged (test).

| Sweep | Runs | What |
|---|---|---|
| `acer_c29a_cycle.yaml` | 15 | `guard_w5g6h20_cyc5q10`: the candidate, cycle 5 + 10, the screen running in the quiet rounds; seeds 42 / 123 / 7, no attack and four backdoors |
| `acer_c29b_cycle_seeds.yaml` | 15 | the same arm on seeds 1–5, stealth, sleeper and 2 on / 1 off |
| `acer_c29c_cycle_off.yaml` | 15 | `guard_w5g6h20_cyc5q10off`: the ablation, the screen off in the quiet rounds (nobody scored or left out); seeds 42 / 123 / 7, as part a |

Twins: the candidate on the same seeds. Predictions P125–P131.

**Prior work** (literature review Part 6): resetting the set of trusted workers periodically appears in SafeguardSGD; defending hardest in the early rounds appears in DeFL; switching aggregation rules during training appears in moving-target defenses and learned rule selectors. A fixed defend–pause–readmit schedule justified by the measured timing of attacker and honest isolations was not found.

## 2026-12-22 · Analysis: comparing each client with its own past instead of with the others (replay, 347 runs)

**Question.** Once the attackers are isolated, the screen still flags honest clients, because a robust z against the other clients always has tails. Would a rule that flags a client only when it departs from its own earlier behaviour spare them, and still catch attackers that start late or come and go?

**Rule (replayed, not built).** Per signal (whole update, critical layers), from round 6: a client's residual is its robust z minus the mean of its own earlier z (at least 3 earlier scored rounds); the residuals are robust-z-scored across the round's clients ($d$); a CUSUM $S \leftarrow \max(0, S + |d| - 1 - k)$ alarms when $S > h$; a client alarms when either signal does. Compared with the population screen's real isolations from round 6 on. **Runs:** every logged union-screen run with both signals' scores, GPU (CUDA; `guard`, `guard_g6h20`, `guard_w5g6h20`, `r3wc`, `r3wc_g6h20`, `r3wc_w5g6h20`), no attack, backdoor from round 1, from round 10 and 2 on / 1 off, and the candidate on the Acer (XPU): 347 runs. Script `scripts/analyze_own_baseline.py`, results `docs/results/own_baseline_replay.json`.

![Own-baseline replay](figures/own_baseline_replay.png)

Rule k 1, h 6; "caught": attackers still in at round 6 that the rule flags after their attack starts.

| Setting | No attack: honest flagged per run, rounds 6–30 (population · own baseline) | Sleeper and 2 on / 1 off: attackers caught (population · own baseline) |
|---|---|---|
| Acer, 15 clients, α 0.5 | 4.0 · 1.7 | 28 of 34 · 17 of 34 |
| GPU, 15 clients, α 0.5 | 4.4 · 3.1 | 51 of 72 · 35 of 72 |
| GPU, 20 clients, α 0.2 | 3.7 · 2.4 | 37 of 116 · 24 of 116 |
| GPU, 30 clients, α 0.5 | 14.3 · 5.5 | 120 of 165 · 55 of 165 |
| GPU, 50 clients, α 0.1 | 19.7 · 4.1 | 157 of 293 · 18 of 293 |

- **It moves along the trade-off; it does not escape it.** Comparing a client with its own past removes most of the persistent honest outliers at 30 and 50 clients (14.3 → 5.5 and 19.7 → 4.1 per run), but it also loses most of the attackers the population screen catches there (120 → 55 and 157 → 18). At 15 clients with α 0.5 it is lower on both counts; at 15 clients with α 0.1 it flags more honest clients (2.1 against 1.3). With a stricter CUSUM (h 10) honest flags fall to 1.3–2.9 per run and catches fall further; with a looser one (k 0.5) both rise.
- **Why it loses attackers: two likely reasons, not tested separately.** When 3 to 10 attackers start together they also move the round's median, so the other clients' z change too; and an attacker present from round 1 has a stable baseline, so this rule cannot see it by design (the population screen has to catch those early).
- **Limits.** Replayed on the real runs' scores: a client the real run isolated is no longer scored, so the own-baseline counts are lower bounds; the model trajectory is the real one. No rule was tuned for these data beyond the three settings shown.

**Reading.** Re-thresholding the same geometric scores, against the others or against oneself, trades honest isolations for missed attackers. What can change the trade-off is (a) making a wrong flag cheap: leave out for a round instead of isolating for good (the tiered screen, `gpu_c16`, `acer_c28`), or (b) information about the backdoor itself rather than about how unusual an update looks (literature review Part 5: BackdoorIndicator).

## 2026-12-23 · Results: the two handovers that keep what the strict screen knows, 8 seeds (`acer_c27b`, 30 runs; `acer_c27` complete)

**Runs:** `acer_c27b_handover_keep_union_seeds.yaml`, Acer (XPU), deterministic, 15 clients, α 0.5, 3 attackers, seeds 1–5, stealth, sleeper (from round 10) and 2-on-1-off backdoors; with `acer_c27a` (seeds 42 / 123 / 7) the comparison now covers 24 attacked runs per arm. Twins: the candidate (`acer_c19`, `acer_c21`, `acer_c23`) and the plain handover (`acer_c26a`, `acer_c26b`). **Pairing held:** all 54 runs of both parts match their candidate twin exactly through round 10. Script `scripts/plot_c27b.py`, results `docs/results/acer_c27b.json`.

| Model | Stealth (of 8) | Sleeper (of 8) | 2 on, 1 off (of 8) | Held (of 24) | Accuracy under attack | Honest isolated per run under attack | No attack (3 seeds): accuracy · honest |
|---|---|---|---|---|---|---|---|
| Candidate (`guard_w5g6h20`) | 7 | 4 | 6 | 17 | 44.7% | 3.3 | 46.9% · 4.0 |
| Then FedHEP+ (`h10plus`) | 6 | 6 | 6 | 18 | 45.8% | 2.2 | 47.5% · 2.7 |
| Then FedHEP+, evidence and rewind kept (`h10keep`) | 6 | 7 | 6 | 19 | 45.6% | 2.6 | 47.3% · 4.0 |
| **Both screens after round 10 (`h10union`)** | 7 | 7 | 6 | **20** | 44.4% | 5.5 | 46.8% · 6.3 |

![The handovers on 8 seeds](figures/acer_c27b_keep_union_8seeds.png)

- **Both screens after round 10 hold the most runs (20 of 24), at the highest honest cost** (5.5 per run under attack against 2.2 for the plain handover). Keeping the evidence and the rewind for FedHEP+ holds 19 at 2.6. The ordering is by one run each; on 24 runs none of these differences is statistically distinguishable.
- **No model holds 21 or more.** Taking the best of the four arms on each run would hold 21: three runs are lost by every model (stealth seed 2, 2-on-1-off seeds 2 and 7). In each, at least one attacker is first isolated in round 16 or later, or never.
- **Where both screens lose a run the candidate holds: sleeper seed 3, 7.2% at round 30** (the candidate 0.3%). From round 11 FedHEP+'s screen also leaves clients out, so the training and every later z differ from the candidate's; the union isolates sleepers 4 and 12 in rounds 19 and 18, against 12 and 13 for the candidate, and four honest clients at once in round 23. The backdoor grows from 1.3% at round 15 to 4.2, 5.5 and 7.2% at rounds 20, 25 and 30.
- **Where it helps without holding:** on stealth seed 2 and 2-on-1-off seed 2 the union ends at 22.3% and 11.9%, against 42.8–62.4% and 30.9–37.2% for the others, by isolating the attacker the others never isolate (client 5), but only in rounds 23 and 19.
- **Predictions:** P110 held (`plus_keep` holds the sleeper on seed 3, 0.3%); P111 held (it still loses seed 4, 13.6%); P112 held at its bound (20 of 24); P113 held at its bound (7 of 8); P114 held on 8 seeds (5.5 against 2.2 honest per run under attack); P115 held (54 of 54).

**Reading.** The handover family has reached its ceiling on the Acer: 17 to 20 of 24, each extra run held paid for in honest isolations, and the three runs no arm holds are the ones where an attacker is found only after round 15. This is the trade-off of logs 2026-12-21 and 2026-12-22 again: more screening late catches late attackers and isolates more honest clients. The cycle (`acer_c29`) and the tiered screen (`acer_c28`) are the next tests; neither changes the information the screen sees.

## 2026-12-24 · Results: the tiered screen on the candidate, seeds 42 / 123 / 7 (`acer_c28a`, 15 runs)

**Runs:** `acer_c28a_tiered.yaml`, Acer (XPU), deterministic, 15 clients, α 0.5, 3 attackers, seeds 42 / 123 / 7, no attack and the plain, stealth, sleeper (from round 10) and 2-on-1-off backdoors. Arm `guard_w5g6h20_tier`: the candidate with `plus.permanent: both` (isolated for good only when each signal's own evidence tracker crosses −1.5), `plus.transient_cut: 0.75` (left out for the round when the union evidence is below −0.75) and `plus.clip_median: true` (kept updates scaled to their median norm). The design follows FLAME and AlignIns (filter each round, clip after filtering; literature review Part 5). Twins: the candidate (`acer_c19`, `acer_c21`) and both screens after round 10 (`acer_c27a`). Script `scripts/plot_c28a.py`, results `docs/results/acer_c28a.json`.

| Model | Plain | Stealth | Sleeper | 2 on, 1 off | Held (of 12) | Honest isolated per run (all 15 runs) | Honest client-rounds left out | No attack: accuracy · honest isolated |
|---|---|---|---|---|---|---|---|---|
| Candidate (`guard_w5g6h20`) | 3 | 3 | 2 | 2 | 10 | 3.7 | 18.2% | 46.9% · 4.0 |
| Both screens after round 10 (`h10union`) | not run | 3 | 3 | 2 | 8 of 9 | 5.7 | 22.1% | 46.8% · 6.3 |
| **Tiered screen (`tier`)** | 2 | 1 | 2 | 2 | **7** | **0.9** | 20.5% | 46.7% · 1.3 |

![The tiered screen on the Acer](figures/acer_c28a_tiered.png)

- **It does what it was built for, isolating few honest clients for good** (0.9 per run against 3.7; 1.3 with no attack against 4.0), **and loses the backdoor more often** (7 of 12 held against 10). It loses all four attacked runs on seed 7 (53.5–76.0%) and the stealth backdoor on seed 123 (56.0%); the candidate holds three of these five.
- *Correction, 2026-12-25: a bug made `plus.permanent: both` isolate on the critical layers alone, and what the next point calls the whole-update evidence is the union's. The measured results stand; see the entry of 2026-12-25 (midday).*
- **Why it loses them.** On seed 7 it never isolates any attacker, and on stealth seed 123 it misses two of three. Isolation for good needs both signals' trackers below −1.5, and the critical-layer evidence of the attackers stays between −0.3 and −1.4 (plain backdoor, seed 7, rounds 2–12), while the whole-update evidence crosses −1.5 only twice. The attackers are then only left out while the union evidence is below −0.75, so they stay out of 21–72% of their rounds on the runs it loses, below the 80% at which a backdoor is reliably held (log 2026-12-21). On stealth seed 7 the gap gate shuts from round 7 (z set to 0), the evidence decays towards 0 and the attackers are no longer left out at all.
- **Honest clients are not left out less.** Per round, 20.5% of honest client-rounds are left out against 18.2% for the candidate: the tiered screen turns permanent isolations into repeated one-round exclusions. Accuracy is about the same with no attack (46.7% against 46.9%) and 1.2 points higher under attack on these runs (45.7% against 44.5%, mean of the 12 attacked runs).
- **Predictions:** P124 refuted narrowly (1.3 honest isolations per run with no attack; the bound was 1). P123 needs part b (seeds 1–5), but on seeds 42 / 123 / 7 the tiered screen holds 5 of the 9 stealth, sleeper and 2-on-1-off runs against the candidate's 7; to reach 17 of 24 it would need 12 of the 15 runs of part b, where the candidate held 10.

**Where the line stands on the Acer** (stealth, sleeper and 2-on-1-off backdoors, 8 seeds, 24 runs, all XPU): FedHEP-Guard (`guard`) 7 held, the candidate 17, both screens after round 10 20. The improvements so far came from where and when the screen looks (window, gates, rewind, handover), not from the per-round filtering and clipping taken from the literature, which held fewer runs here.


## 2026-12-24 · Analysis: every benchmark model on the same runs (GPU, 127 shared cells)

**Question.** Over everything run so far, which model is accurate, holds backdoors and keeps its honest clients?

**Runs:** the GPU server's benchmark (CUDA), 12 models, only the 127 cells (setting, condition, seed) that all 12 have run: 8 settings from 15 to 50 clients, no attack and seven attacks, up to 3 seeds. The table shows eight of the 12; the figure shows all. Averages earlier in this log were over whatever each model had run, so they were not matched. Script `scripts/plot_benchmark_frontier.py`, results `docs/results/benchmark_frontier.json`.

![Every benchmark model on the same runs](figures/benchmark_frontier.png)

| Model | Accuracy, mean of the 8 conditions | Backdoors held (26 runs) | Honest isolated per run | with no attack |
|---|---|---|---|---|
| FedHEP | 39.3% | 0% | 0 | 0 |
| Defended FedHEP | 47.6% | 0% | 0 | 0 |
| **L0** | **47.6%** | 0% | **0** | 0 |
| FedHEP+ | 47.8% | 0% | 4.7 | 6.2 |
| Union screen, gates 6 / 20 (`r3wc_g6h20`) | 47.5% | 73% | 7.5 | 8.8 |
| FedHEP-Guard, gates 6 / 20 (`guard_g6h20`) | 44.4% | 85% | 7.9 | 9.3 |
| Bulyan | 43.2% | 77% | 0 (leaves clients out every round) | 0 |
| FLAME | 41.6% | 100% | 0 (leaves clients out every round) | 0 |

- **No model does all three.** Holding at least 70% of the backdoors costs either 7 to 8 honest clients per run or 4 to 6 points of accuracy.
- **L0 already solves everything except backdoors.** Its robust global step keeps accuracy under sign flips, noise, ALIE and Min-Max without isolating anyone. The screen's main contribution over L0 is the backdoor, and that is where all the honest isolations come from.
- **This changes the question:** instead of a better score for "unusual", L0 needs one test that sees backdoors and nothing else.

## 2026-12-24 · Pilot: the shared-target test, a signal about the backdoor instead of about unusual updates

**Idea.** A backdoor attacker relabels many images to one class, so the row of the shared (root) head that scores this class changes more than the others. A skewed honest client has such a row too. But honest clients' main classes differ, while colluding attackers share their target, so the server adds the rows up over clients and asks whether one class stands out (`plus.class_energy`, `rfl.defense.shared_target`; prior work: literature review Part 7).

With $\Delta W_{ic}$ the change of class $c$'s row of client $i$'s root head, $n$ clients and $C$ classes:

$$s_{ic} = \frac{\lVert\Delta W_{ic}\rVert^4}{\sum_{c'}\lVert\Delta W_{ic'}\rVert^4}, \qquad x_{ic} = \max\big(0,\ s_{ic} - \mathrm{median}_j\, s_{jc}\big), \qquad r_c = \frac{C}{n}\sum_i x_{ic}$$

- $s_{ic}$: share of client $i$'s head change that sits in class $c$'s row (energies squared, so many even rows count for little).
- $x_{ic}$: what is left after taking off what a typical client gives that class. $r_c$: the class ratio.
- **Caught:** a class with $r_c > 4$ (`plus.class_energy`) and $r_c > 2.5\, r_{(3)}$, the third-largest ratio.
- **Flagged:** in a caught class, the clients with $x_{ic} \ge 0.15$, if there are at least two of them or the class was caught before; never more than half of the clients. A flagged client is left out that round and isolated after 2 flagged rounds (`plus.class_energy_patience`).

**How it was tested.** Client uploads were recorded round by round on a cloud CPU and every rule was scored on the same uploads, with the attackers known: CIFAR-100, 10,000 images, 20% attackers with half their images relabelled, plain or stealth backdoor. The constants were chosen on the calibration rounds (seeds 7 and 42) and then tested on other seeds. Script `scripts/shared_target_pilot.py`, results `docs/results/shared_target_pilot.json`. **No Acer or GPU run exists yet.**

![The shared-target pilot](figures/shared_target_pilot.png)

| Attackers found · honest uploads flagged | Calibration, attacked (108 · 432) | No attack, 30 rounds (450) | **New seeds (65 · 260)** | 10–20% relabelled (18 · 72) |
|---|---|---|---|---|
| **Shared-target test** | 108 · 0 | 0 | **64 · 0** | 3 · 0 |
| Same share, one client at a time | 71 · 4 | 4 | 45 · 4 | 6 · 1 |
| LFighter (closest published rule) | 102 · 20 | 98 | 58 · 10 | **14 · 0** |
| DeepSight, its first step only | 6 · 2 | 0 | 6 · 1 | 0 · 0 |
| FLAB | 13 · 22 | 30 | 1 · 18 | 3 · 5 |
| Last-layer bias outliers | 88 · 377 | 375 | 53 · 220 | 18 · 56 |

New seeds: 15 clients at α 0.5 (seeds 123, 1–5) and α 0.05 (seeds 42, 123), and 50 clients at α 0.1 (seed 42), first two rounds each (one round for seed 5).

- **Adding up over clients is what works at high skew.** One client at a time, the same share finds 9 of 20 attackers at 50 clients, α 0.1, and 3 of 12 at 15 clients, α 0.05; summed, 19 of 20 and 12 of 12. At α 0.5 on the new seeds both find all 33.
- **LFighter already adds the classes up**, and is better on weak attacks (14 of 18). Its weakness here is a round without an attack: 98 of 450 honest uploads flagged, the same clients again and again (two of the 15 clients in 20 and 16 of 30 rounds), so patience would not help it. The contribution here is the level below which nobody is removed.

**Full runs, 30 rounds, seed 7** (cloud CPU; the candidate's numbers are from the Acer, so these are not paired). L0 with the test and no similarity screen:

| Condition | Last evaluated round | Backdoor success | Accuracy | Attackers isolated | Honest isolated | The candidate on this seed, round 30 (Acer) |
|---|---|---|---|---|---|---|
| No attack (first version) | 30 | — | 47.1% | — | 2 (rounds 28–29) | 46.8% accuracy, no attack |
| Sleeper, from round 10 (first version) | 30 | **0.3%** | 47.1% | 3 of 3, round 11 | 2 (round 28) | 60.1% backdoor success |
| 2 on, 1 off | 25 | **0.4%** | 44.7% | 3 of 3, round 3 | 0 | 75.6% backdoor success |
| Attackers that shrink their target row | 25 | **75.5%** | 45.3% | 0 of 3 | 0 | not run |

- **It holds the sleeper and the 2-on-1-off backdoor on seed 7**, the seed the similarity screens lose most often (the 2-on-1-off run was lost by every model so far). The sleepers are caught in the round they start (class ratio 17.8, next class 1.9).
- **The first version isolated two honest clients in rounds 28–29 in both of its runs.** It had only the cut of 4. Late in training every client's change concentrates on its main class and the honest ratios rise together, from 2.1 in round 1 to 7.9 by round 30; two clients that share a main class then passed the cut. The condition "2.5 times the third-largest ratio" was added for this. Replayed on the recorded uploads of the no-attack run, the final rule flags 0 of 450; the full run has not been repeated with it.
- **An attacker that knows the test defeats it.** With the target row shrunk to the size of the median row, nothing is flagged and the backdoor reaches 75.5% at round 25 (L0 alone against the plain backdoor on this seed, GPU server: 54.0% at round 25, 68.8% at round 30). The similarity screen has to stay as a second line, or a signal is needed that such an attacker cannot switch off.
- **Stopped runs.** A machine restart ended the last two runs after rounds 27 and 26, so their last evaluation is at round 25. They were not repeated.

**A result that was withdrawn.** The first version of this pilot read the head's biases and seemed to separate the groups perfectly. That came from a bug in the fast CPU training (the bfloat16 weight cache was never refreshed within a round), noticed because accuracy at round 5 was 7.5% instead of 23%. With the training fixed, the biases find 0 of 3 attackers. All numbers above are from the corrected training, which was checked against float32 (update cosine 0.984–0.997, and one full round with the same ratios, 14.4 against 14.5) and against the logged twins (22.9% against 22.5% and 23.4% at round 5).

**Limits, known before any large run.**
- It sees relabelling to a shared class, nothing else. Sign flips, noise, ALIE and Min-Max are left to L0.
- Weak attacks: with 20% of the images relabelled it finds 3 of 9 attackers, with 10% none. Whether such backdoors succeed against L0 is part of `acer_c30c`.
- An attacker that knows the test can shrink its target row. The test alone then sees nothing (`attack.backdoor_hide`, tested above and in `acer_c30c`, `gpu_c18`).
- It needs at least two attackers on one target, and many classes; it is not meant for 10-class data.
- The recordings cover the first rounds of an attack, and the constants come from one model and one dataset.

**Next.** `acer_c30a`, `acer_c30b`, `acer_c30c` (90 runs) and `gpu_c18_shared_target` (756 runs), predictions P132–P146. **Idea for weak attacks, not built:** at 10–20% relabelled images the attacked class was LFighter's top class in all six rounds, while with no attack no class led for more than three rounds in a row; adding the class ratios up over rounds may find attacks that one round cannot.

## 2026-12-24 (evening) · Results: the benchmark at nine settings, and where the backdoor sits (GPU, 1,506 runs)

> **Added on 2026-12-25:** in all these runs the server's rules could compare the clients' private heads. The backdoor results of Bulyan, FLAME, `plus_w`, the union screens and FedHEP-Guard depend on that (entry of 2026-12-25, night).

**Runs:** the GPU server's push `pc results 2026-12-24_1744`, 1,506 runs. CUDA, seeds 42 / 123 / 7, 30 rounds. The benchmark (`bench_1`–`bench_9`) now has 8,476 of its 11,232 FedHEP-server runs (75%). Four settings are complete for all 52 models: D2, and 20, 30 and 50 clients at α 0.5. New since 2026-12-21: 759 runs at 20 clients, α 0.5; 364 at 50 clients, α 0.5; 2 at 50 clients, α 0.1; and the paper's setting (15 clients, α 0.05), which has started: 381 runs, no attack and sign flip complete, label flip partly. Missing: two of the three seeds for most attacked cells at α 0.1, about a fifth of D1, and the rest of α 0.05.

### 1. All 52 models on the same 156 runs

![Every benchmark model on the same runs](figures/benchmark_frontier_all.png)

Only cells (setting, condition, seed) that all 52 models have run are used, so every model is averaged over the same runs. "Held": backdoor success at round 30 of 5% or less, plain and stealth backdoor (34 runs).

| Model | Accuracy, mean of the 8 conditions | with no attack | Backdoors held | mean success | Honest isolated per run |
|---|---|---|---|---|---|
| FedHEP | 39.2% | 52.3% | 0% | 60.8% | 0 |
| L0 | 47.5% | 51.5% | 0% | 51.4% | **0** |
| FedHEP+ | 47.6% | 51.1% | 3% | 45.9% | 4.7 |
| FedHEP+, whole update, no regroup (`plus_w`) | 47.3% | 51.1% | 71% | 7.0% | 4.9 |
| Union screen, gates 6 / 20 (`r3wc_g6h20`) | 47.2% | 51.1% | 79% | 8.1% | 7.3 |
| FedHEP-Guard, gates 6 / 20 (`guard_g6h20`) | 44.3% | 48.9% | 88% | 3.8% | 7.5 |
| Bulyan | 43.2% | 47.7% | 79% | 3.7% | 0 (leaves clients out every round) |
| FLAME | 41.6% | 43.4% | **100%** | 0.7% | 0 (leaves clients out every round) |

- **The picture of the 12-model comparison holds with all 52 models and more runs:** no model is accurate, holds backdoors and keeps its honest clients.
- **The simplest screen is among the best.** `plus_w` compares whole updates and does nothing else. It holds 71% with 4.9 honest clients isolated per run, against 79% and 7.3 for the best union screen at the same accuracy.
- **The rewind costs 3 points.** With gates 6 / 20 it raises the runs held from 79% to 88% and lowers the mean accuracy from 47.2% to 44.3%. With no attack and gate 8 the loss is 0.2 points at D1 but 4.2 at 30 clients and 2.4 at 50 clients (α 0.5).

### 2. The new settings

![Backdoor runs held and no-attack cost, every setting](figures/bench/summary_backdoor_cost.png)

- **20 clients, α 0.5, is the easiest setting:** every model with the union screen, `plus_w` and FLAME hold 6 of 6 backdoor runs. FedHEP+ holds 1, L0 none.
- **50 clients, α 0.5, with all three seeds:** FedHEP-Guard with gates 6 / 20 holds 5 of 6, the other union models and Bulyan 4 of 6, `plus_w` 2 of 6, FLAME all 6.
- **FLAME now holds 40 of 40** backdoor runs in eight settings, at 5.6 to 11.3 points below undefended FedHEP with no attack.
- **The paper's setting (α 0.05), seeds 42 / 123 / 7.** No attack: FedHEP 66.1%, L0 65.7%, FedHEP-Guard 65.3%, FLAME 53.0%. Sign flip: FedHEP 58.1%, L0 62.0%, FedHEP+ 62.7%, FedHEP-Guard 63.6%, union screen and R3 on the whole update 64.2%. Honest clients isolated with no attack: FedHEP+ 5.0, `plus_w` 2.7, FedHEP-Guard 1.3, union screen 1.0. The backdoor has not run there yet.

### 3. Under L0 the backdoor sits in the heads that clients share

![Backdoor success of each head under L0](figures/backdoor_heads_l0.png)

Every run logs the backdoor success of each head on its own. This had not been looked at over all runs. Mean over the 40 L0 backdoor runs (34 for Median and Bulyan), round 30:

| Model | Prediction used now | Root head (shared by all) | Parent head (shared by a group) | Private head |
|---|---|---|---|---|
| FedHEP | 57.2% | 85.7% | 84.9% | 26.0% |
| Defended FedHEP | 55.8% | 85.7% | 74.7% | 16.1% |
| **L0** | **47.9%** | **76.8%** | **67.7%** | **12.6%** |
| FedHEP+ | 42.4% | 71.7% | 54.1% | 17.5% |
| Median | 58.1% | 79.5% | 81.3% | 27.3% |
| Bulyan | 3.7% | 9.1% | 10.9% | 2.0% |

- **In all eight settings the private head is hit far less than the shared heads** (4.5 to 19.4% against 54 to 81%). The trunk has learned the trigger, but a head trained only on the client's own clean images hardly reads it.
- **This explains why head-agreement prediction hardly helped** (47.9 to 44.9%): it trusts the parent and the private head together, and the parent head is poisoned as well.
- **What it suggests:** a client can refuse a backdoor when it predicts, with nobody isolated, if it trusts the shared heads only as far as its own clean data supports them. This is tested in the next entry.

Scripts: `scripts/plot_benchmark.py`, `scripts/plot_bench_summary.py`, `scripts/plot_benchmark_frontier.py`, `scripts/plot_backdoor_heads.py`. Results: `docs/results/benchmark.json`, `benchmark_frontier_all.json`, `backdoor_heads.json`.

## 2026-12-25 · Pilot: private-view prediction, and a bank of 38 prediction designs, 20 screens and 19 combination rules (cloud CPU)

**Question.** The benchmark shows that under L0 the backdoor sits in the heads that clients share (entry above). The literature sweep (literature review Part 8, 2,200 papers) lists what others do about backdoors. Which of those ideas works on our models, and can a client refuse the backdoor when it predicts, with nobody isolated?

**Status of these numbers.** Cloud CPU (float32 with bfloat16 autocast, one thread per run), D1 (15 clients, α 0.5, 3 attackers), 30 rounds, L0 (`arc_nnm_tm`). The recorded runs reproduce the GPU's L0 closely: backdoor success at round 30 of 68.0% against 68.8% on seed 7, and 62.2% against 63.6% on seed 42. **Seed 7 with the plain backdoor and without attack was used to choose the design; every other run is a test of it.** No Acer or GPU run exists yet.

### 1. How it was done: record once, test everything on the same models

`scripts/architecture_bank.py` records full L0 runs (every upload and the models at rounds 10, 15, 20, 25 and 30), then scores every idea on those same uploads and models. A design that changes only the prediction can be judged exactly this way, because training does not depend on it. A screen or a combination rule can be judged for one round only: the test shows what it would have done in that round, not where 30 rounds of it would have ended.

### 2. Private-view prediction (`fedhep.private_view`)

**Idea.** A trigger moves an image's features in directions that clean images hardly use, and the shared root head has learned to read those directions as the target class. So a client reads the shared head only through the directions its own clean images use, and lets its own nearest images vote.

**Formulas.** Client $i$ has $n_i$ clean training images with trunk features $h_1, \dots, h_{n_i}$ and labels $y_j$; $(W, b)$ is the shared root head.

$$\mu = \frac{1}{n_i}\sum_j h_j, \qquad V_k = \text{first } k \text{ principal directions of } h_j - \mu, \qquad h' = \mu + V_k V_k^\top (h - \mu)$$

$$s_c = \log \operatorname{softmax}(W h' + b)_c \ \text{ over the classes the client holds}, \qquad v_c = \log\Big(\frac{\sum_{j \in N(h),\, y_j = c} e^{10 \cos(h - \mu,\, h_j - \mu)}}{\sum_{j \in N(h)} e^{10 \cos(h - \mu,\, h_j - \mu)}} + 10^{-4}\Big)$$

$$\text{prediction} = \arg\max_c \; s_c + 0.5\, v_c$$

Legend: $h$ the features of the image to classify (256 numbers); $k = 24$ directions; $N(h)$ the 15 own images nearest to $h$ by cosine; $s$ what the shared head says; $v$ what the client's own images say. The parent and the private head are not used. There is no threshold, no extra training, no change to what is sent, and nobody is flagged or isolated.

**Config.** `fedhep.private_view: [16, 24, 32]` scores the listed numbers of directions beside the normal prediction in every evaluated round (`src/rfl/defense/private_view.py`; logged as `private_view`). It gave the same numbers as the bank at the two rounds compared (20 and 25, run `bd__s7`).

### 3. Result: five to eleven times less backdoor at nearly the same accuracy, but not yet below 5%

![Prediction now against private view, every recorded run](figures/private_view_rounds.png)

| Run, round 30 | Accuracy: now | Accuracy: private view | Backdoor: now | Backdoor: private view |
|---|---|---|---|---|
| No attack, seed 7 (design chosen here) | 48.5% | 48.6% | — | — |
| Backdoor, seed 7 (design chosen here) | 46.6% | 46.1% | 68.0% | **7.1%** |
| No attack, seed 42 | 46.6% | 47.0% | — | — |
| Backdoor, seed 42 | 47.0% | 46.5% | 62.2% | **12.4%** |
| Backdoor, attackers shrink their target row (`row`), seed 7 | 46.6% | 45.7% | 59.1% | **11.8%** |
| Backdoor, attackers copy the target class's features (`features`), seed 7 | 47.4% | 48.2% | 62.0% | **5.7%** |
| Backdoor, attackers do both (`both`), seed 7 | 46.5% | 47.5% | 43.8% | **5.2%** |

- **On runs that played no part in the design** the private view cut the backdoor to 12.4% (new seed), 11.8% (attackers that shrink their target row), 5.7% (attackers that copy the target class's features) and 5.2% (attackers that do both), from 44 to 62%.
- **It stays above the 5% line in every run at round 30** (it is below 5% up to round 20 everywhere, and at round 25 in three of five attacked runs). So it does not replace a defense that removes attackers; it limits the damage of those that get through.
- **Accuracy at round 30** changes by between −0.9 and +1.0 points: +0.1 and +0.4 without attack. In rounds 20 to 25 it is up to 1.5 points lower.
- **The attackers that adapt to the private view did not beat it.** Making stamped images look like the target class inside the attacker's own model also makes its backdoor weaker, and the feature shift changes again when honest clients train. A stronger attacker (PFedBA, which optimizes the trigger) is not tested.
- **The accuracy of the normal prediction shows no sign of the attack** (46.5 to 47.4% under attack, 46.6 to 48.5% without): nobody would notice the backdoor from the accuracy.

**Why it works** (`architecture_bank.py why`, round 30, mean over honest clients). "Outside" is the share of squared length that lies outside the client's 24 directions; "push" is how far the trigger moves the root head's target logit above the mean logit.

| Run | Outside: own images | Outside: trigger shift | Push, all directions | Push inside the 24 directions |
|---|---|---|---|---|
| Backdoor, seed 7 | 24% | 65% | 9.9 | 2.6 |
| Backdoor, seed 42 | 24% | 60% | 8.8 | 3.1 |
| Backdoor, attackers shrink their target row (`row`), seed 7 | 24% | 55% | 9.7 | 4.8 |
| Backdoor, attackers copy the target class's features (`features`), seed 7 | 23% | 51% | 6.1 | 1.9 |
| Backdoor, attackers do both (`both`), seed 7 | 24% | 51% | 5.7 | 2.5 |

### 4. The other 37 prediction designs

![Every prediction design: accuracy without attack against backdoor success](figures/private_view_designs.png)

| Design (mean of seeds 42 and 7, round 30) | Accuracy, no attack | Accuracy, attack | Backdoor |
|---|---|---|---|
| Prediction used now (three heads) | 47.6% | 46.8% | 65.1% |
| Root head alone | 46.8% | 46.0% | 69.6% |
| Parent and private head together | 47.0% | 45.6% | 38.0% |
| Private head alone | 45.0% | 43.9% | 13.2% |
| Fresh head fitted to own images (Simple-Tuning) | 46.6% | 44.8% | 11.8% |
| Vote of the 15 nearest own images | 46.2% | 45.1% | 4.9% |
| Nearest class mean of own images | 43.8% | 42.1% | 8.2% |
| Root head times fresh head | 48.8% | 47.3% | 55.1% |
| Root and fresh head must agree | 48.5% | 46.9% | 49.4% |
| Root head, features capped at the own images' range | 46.8% | 46.0% | 69.6% |
| Root head distilled on own images | 46.5% | 45.1% | 44.6% |
| Root head in 24 directions of the class means | 47.5% | 45.5% | 19.4% |
| Root head in 16 directions + vote | 46.5% | 44.5% | 7.7% |
| Root head in 24 directions, no vote | 47.1% | 45.1% | 16.4% |
| **Root head in 24 directions + vote (private view)** | 47.8% | 46.3% | 9.8% |
| Root head in 32 directions + vote | 48.7% | 47.2% | 17.0% |
| Root head in 40 directions + vote | 48.5% | 47.4% | 25.4% |

- **Trusting only private parts costs accuracy.** The private head, a fresh head fitted to the client's own images and the vote of the nearest own images all keep the backdoor low (the vote alone: 4.9%), but lose 1 to 2.6 points without attack (this is the FedRep and Simple-Tuning idea of the literature). In rounds 1 to 10 a fresh head was 3 to 7 points *more* accurate than the current prediction, so early in training the private part should count more; this is not used yet.
- **More directions give accuracy and let the backdoor in:** 32 directions with the vote are 0.9 points more accurate without attack than 24, at 17.0% backdoor instead of 9.8%. The number of directions is the one real knob.
- **Asking the shared and the private head to agree does not work** (product or minimum of both): the shared head is so sure of the target class that it wins.
- **Capping the features at the range of the client's own images does nothing:** the trigger does not use extreme values, it uses unusual combinations of ordinary ones.

### 5. No way of combining the uploads removes the backdoor

![One global step from the same model under 19 rules](figures/aggregation_bank.png)

One global step from the same model (run `bd__s7`), then the root head alone on 3,000 test images; "honest clients only" leaves out exactly the attackers, which no real rule can do.

| Rule (whole uploads, private heads included) | Round 20: accuracy / backdoor (%) | Round 25 | Round 30 |
|---|---|---|---|
| No step (the model the round started from) | 39.1 / 56.1 | 38.8 / 67.6 | 39.2 / 81.7 |
| Honest clients only (a perfect filter) | 38.2 / 21.3 | 38.8 / 59.4 | 39.3 / 75.0 |
| Mean (FedAvg) | 38.5 / 72.6 | 39.6 / 81.7 | 38.9 / 86.1 |
| Median | 38.4 / 59.7 | 39.4 / 73.4 | 39.7 / 81.6 |
| Trimmed mean | 38.5 / 60.9 | 39.8 / 73.8 | 39.5 / 81.7 |
| Geometric median (RFA) | 38.9 / 57.5 | 39.4 / 74.6 | 39.4 / 82.4 |
| Krum | 20.0 / 7.4 | 25.7 / 43.7 | 31.0 / 68.3 |
| Multi-Krum, 9 of 15 | 37.2 / 17.2 | 38.7 / 58.6 | 39.0 / 73.4 |
| Bulyan | 36.7 / 22.2 | 38.1 / 60.3 | 38.7 / 75.3 |
| FLAME | 32.2 / 9.1 | 31.9 / 35.8 | 30.4 / 56.3 |
| Norm clipping | 38.9 / 61.1 | 39.3 / 75.0 | 39.5 / 83.0 |
| Clipping and noise (weak privacy) | 34.5 / 41.6 | 32.4 / 55.2 | 30.9 / 66.7 |
| Sign vote flips the step (robust learning rate) | 37.1 / 40.1 | 37.9 / 60.7 | 38.5 / 80.2 |
| Only steps that 60% agree on (invariant) | 39.3 / 54.5 | 39.0 / 66.1 | 39.3 / 79.7 |
| L0 (ARC, NNM, trimmed mean) | 39.0 / 38.5 | 39.7 / 77.8 | 39.3 / 80.6 |
| L0, root head row by row | 38.3 / 35.2 | 39.3 / 73.3 | 39.4 / 79.3 |
| L0, target row from the median | 39.0 / 34.2 | 39.8 / 71.8 | 39.3 / 78.7 |
| L0, root head not updated | 39.1 / 44.9 | 39.5 / 74.2 | 39.4 / 80.9 |
| L0 without the clients the shared-target test flags | 38.2 / 21.3 | 38.8 / 59.4 | 39.3 / 75.0 |

- **The later, the less even a perfect filter helps:** one step with the honest clients alone takes the backdoor from 56.1 to 21.3% at round 20, from 67.6 to 59.4% at round 25 and from 81.7 to 75.0% at round 30. This fits the backdoor that keeps growing after its attackers leave (report 8.2). Attackers have to be caught before round 15 to 20, or the prediction has to be protected.
- **Rules that hold it down pay in accuracy:** Krum loses 19 points and FLAME 7 in one step at round 20.
- **Changing only the root head does not help** (not updating it, or taking its target row from the median): the parent head and the trunk carry the trigger too.

### 6. Twenty screens at the same false-alarm level

![Attackers found and honest uploads flagged by 20 screens](figures/screen_bank.png)

Each screen is the core statistic of a family of published defenses, not a full copy of the paper named. All got their threshold in the same way: the highest value any client reached in the run without attack (`clean__s7`), so none would have flagged anyone there.

- **Only the shared-target test (`plus.class_energy`) finds every attacker without flagging anyone:** 270 of 270 attacker uploads against the plain backdoor (two seeds) and against attackers that copy the target class's features, and 0 of 2,250 honest uploads in the six runs that did not set its threshold, the no-attack run on seed 42 included.
- **Attackers that shrink their target row escape it** (0 of 180). The best screen left against them is Krum's distance (28 and 38 of 90 uploads), and that one works only because our server sees the private head (next entry).
- **A threshold does not carry over to another seed for several screens.** With the threshold that flags nobody in the seed-7 run without attack, the seed-42 run without attack still has 28% (any layer unusual), 24% (spectral cut) and 20% (main component) of its honest uploads flagged. This is the trade-off of FedHEP-Guard in one picture: the line between attacker and unusual honest client moves with the data and the round.

### 7. What this means for the model

Two layers cover each other in these runs, and neither isolates an honest client:

| Attacker | Shared-target test on the server (attacker uploads found) | Private view on the client (backdoor, from / to) |
|---|---|---|
| Plain backdoor, seeds 7 and 42 | 180 of 180 | 68.0 / 7.1% and 62.2 / 12.4% |
| Copies the target class's features | 90 of 90 | 62.0 / 5.7% |
| Shrinks its target row | **0 of 90** | 59.1 / 11.8% |
| Does both | **0 of 90** | 43.8 / 5.2% |

**The design to test next is L0 with the shared-target test and private-view prediction.** The test removes the attackers that show themselves; the private view cuts the backdoor of those that hide by a factor of five to eight. An attacker that knows both still gets 5 to 12% instead of 44 to 59%. The runs so far apply the layers one at a time; both together are first run in `acer_c30a` and `gpu_c18`.

**Limits.** One setting (D1), one machine, seven recorded runs on two seeds; the design was chosen among 38 on seed 7, so seed 7's numbers for the plain backdoor flatter it. The attacker that copies features is our own simple version, not PFedBA, which optimizes the trigger. Clients with very few images have fewer than 24 directions; at α 0.1 and 50 clients (about 200 images each) this is untested. Private-view prediction stores the client's own features (about 670 by 256 numbers) and needs one matrix decomposition per evaluated round; it adds no communication.

**Next runs.** Acer: `acer_c30a` (now also scored with the private view), `acer_c31_private_view_limits`, `acer_c30b`, `acer_c30c`. GPU: `gpu_c18_shared_target`. Predictions P147 to P156 were written before any test run of this pilot had finished, P157 before the run with that attacker started.

Scripts: `scripts/architecture_bank.py`, `scripts/plot_private_view.py`. Results: `docs/results/architecture_bank.json`. New options: `fedhep.private_view`, `attack.backdoor_hide: features` and `both`. Tests: `tests/test_private_view.py`.

## 2026-12-25 (night) · Finding: the defenses that compare whole uploads catch backdoor attackers through the private head, which FedHEP never sends (cloud CPU)

**In one sentence.** In our simulation every upload holds the client's private head, although FedHEP keeps that head at the client (report chapter 2); the rules and screens that compare whole uploads find backdoor attackers mainly through it. In two full runs without it, FLAME's backdoor success rises from 0.6 to 81.9% and FedHEP-Guard's from 0.4 to 78.9%. So their backdoor results so far do not show what they would do in a real deployment.

### 1. What was found

![Attackers against honest clients, with and without the private head](figures/private_head_screens.png)

`architecture_bank.py heads` takes the uploads of the five attacked runs of the bank (entry above; L0, seeds 7 and 42, 3 attackers of 15) and compares them once whole and once without the private head. "Chance" is the probability that a random attacker scores more suspicious than a random honest client in the same round: 1.0 finds every attacker, 0.5 is a coin flip, and below 0.5 attackers look *more* normal than honest clients.

| Part of the upload | Distance to the 10 nearest uploads: rounds 1–3 / 4–9 / 10–30 | Angle from the median upload: rounds 1–3 / 4–9 / 10–30 | Share of the squared length, rounds 10–30 |
|---|---|---|---|
| Whole upload | 0.68 / 1.00 / 1.00 | 0.96 / 0.51 / 0.27 | 100% |
| Without the private head | 0.19 / 0.10 / 0.45 | 0.94 / 0.28 / 0.17 | 26% |
| Without private and parent head | 0.25 / 0.16 / 0.62 | 0.94 / 0.53 / 0.03 | 12% |
| Private head alone | 1.00 / 1.00 / 1.00 | 0.65 / 0.07 / 0.35 | 74% |

What three published rules accept on the same uploads (rounds 1, 2, 3, 5, 10, 15, 20, 25 and 30; 135 attacker uploads, 540 honest ones):

| Rule | Attackers let in: whole upload | Attackers let in: without the private head | Honest left out: whole | Honest left out: without |
|---|---|---|---|---|
| FLAME | 18 of 135 | **133 of 135** | 180 of 540 | 242 of 540 |
| Bulyan | 19 of 135 | **92 of 135** | 154 of 540 | 227 of 540 |
| Multi-Krum, 9 of 15 | 15 of 135 | **106 of 135** | 150 of 540 | 241 of 540 |

- **Why the private head gives attackers away.** It is never averaged, so it keeps growing on the client's own labels and makes up three quarters of an upload's length from round 10 on. Half of an attacker's images carry the target label, so its private head is unlike any honest one.
- **Why it cannot be relied on.** The private head never reaches another client. In FedHEP it is not sent at all, and an attacker asked to send it could send any harmless one at no cost to its backdoor.
- **Without it attackers look more normal than honest clients:** by distance up to round 20, by angle from round 5 to the end (chance below 0.5). Only in the first three rounds does the angle separate them well (0.94). This fits the log of 2026-12-22, where most attackers were isolated in rounds 1 to 5.

### 2. Full runs confirm it

`fedhep.private_head_sent: false` (new option) puts the global model's private head into every upload before the server looks at it; training and prediction stay the same. Backdoor, D1, seed 7, 30 rounds:

| Backdoor, D1, seed 7, round 30 | Accuracy | Backdoor success | Attackers let in |
|---|---|---|---|
| FLAME, private head seen (GPU, `gg15_a05__backdoor3__flame_s7`) | 39.7% | 0.6% | all 3 in rounds 1 and 2, none from round 3 on |
| **FLAME, private head not seen** (cloud CPU) | 43.1% | **81.9%** | **all 3 in every round** |
| The same run with private-view prediction (24 directions) | 41.4% | 3.5% | — |
| FedHEP-Guard, gates 6 / 20, private head seen (GPU, `gg15_a05__backdoor3__guard_g6h20_s7`) | 43.6% | 0.4% | all 3 isolated in round 4, and 4 honest clients by round 12 |
| **FedHEP-Guard, gates 6 / 20, private head not seen** (cloud CPU) | 45.1% | **78.9%** | 1 of 3 isolated (round 9), and **8 of 12 honest clients** by round 27 |
| The same run with private-view prediction (24 directions) | 45.0% | 6.1% | — |

- **Both are no defense against this backdoor without the private head:** undefended FedHEP reaches 83.4% in the same setting and seed (GPU).
- **FedHEP-Guard isolates the wrong clients:** eight honest ones and one attacker. On L0's uploads attackers look more normal than unusual honest clients once the private head is gone, so no threshold on that score can be right. Part of the trade-off between backdoor success and honest isolations may come from this; the sweeps will show how much.
- **Private-view prediction keeps working,** because it does not depend on what the server sees: 3.5 and 6.1%.
- The twins ran on a GPU and these runs on a cloud CPU. For L0 the two differ by at most 1.4 points of backdoor success, so the machine does not explain a gap of 80.

### 3. What it changes

- **Backdoor results of Bulyan, FLAME, `plus_w`, the union screen and FedHEP-Guard have to be repeated without the private head before they are published.** This includes "FLAME holds 40 of 40" and FedHEP-Guard's 88%. The accuracy results are less affected: sign flip, noise, ALIE and Min-Max change every weight (P163 tests this).
- **The mistake is in what we added, not in FedHEP or Defended FedHEP** (checked in the authors' code on 2026-12-25). Their simulation also passes full models to the server, but Defended FedHEP's trust score reads only the root head's rows for the classes a client holds (`soft_cosine_trust` with `classifier_slice`); the rest of the upload enters only its norm limit. We introduced the comparison of whole uploads: with the whole-update signal of FedHEP-Guard, and by putting FLAME, Bulyan and Krum into FedHEP's Global step (D29).
- **Not affected:** Defended FedHEP's trust, coordinate-wise rules (median, trimmed mean), the root-head signal of FedHEP+, the critical-layer signal (it leaves the personal heads out), and the shared-target test, which reads only the shared root head.
- **It explains an old result.** The shared signal (Phase 8, report 7.6), which leaves both personal heads out, let the backdoor through on one seed in three. It was rejected for that, but it was the only whole-update screen that used nothing but what clients really send to Global.
- **A tempting screen that should not be built.** The distance between clients' parent and private heads, corrected for the number of images, found all 12 attackers of four runs (plain backdoor on two seeds, `row` and `features`) by round 2 and flagged nobody in the no-attack run on seed 42 (exploration, not in the bank script). It would make the benchmark look solved, and an attacker could switch it off for free.
- **What is left on solid ground:** the shared-target test (the shared root head has to carry the backdoor to reach anyone) and private-view prediction (it uses only what the client already has).

### 4. Next runs, before all others

GPU: `gpu_c19_private_head` (315 runs, about 6 hours): L0, Bulyan, FLAME, `plus_w`, the union screen and FedHEP-Guard with gates 6 / 20, and L0 with the shared-target test, all without the private head, at D1, D2 and 30 clients. Acer: `acer_c32_private_head` (30 runs, about 12 hours): the candidate and `l0st`. Predictions P158 to P163. If they confirm this entry, `fedhep.private_head_sent: false` goes into `gpu_c18`, `acer_c30` and `acer_c31` before those run.

**Limits.** Two seeds, one setting, L0's uploads (in the rules' own runs attackers are left out from early on, so the uploads would differ), and one full run each for FLAME and FedHEP-Guard on one seed. The sweeps decide it over three seeds and three settings. FedHEP+ also regroups clients by the similarity of whole uploads, so its groups, not its isolations, can depend on the private head; this was not measured.

Scripts: `scripts/architecture_bank.py heads`, `scripts/plot_private_view.py`. Results: `docs/results/architecture_bank.json`. Option: `fedhep.private_head_sent`. Test: `tests/test_private_view.py`.

## 2026-12-25 (midday) · Results: the tiered screen on 8 seeds (`acer_c28b`, 15 runs; `acer_c28` complete), and a bug in the two-signal options

**Runs:** `acer_c28b_tiered_seeds.yaml`, Acer (XPU), deterministic, 15 clients, α 0.5, 3 attackers, seeds 1–5, stealth, sleeper (from round 10) and 2-on-1-off backdoors. With `acer_c28a` (seeds 42 / 123 / 7) the comparison covers 24 attacked runs per arm. All 15 runs finished 30 rounds and share their attackers with their twins (`acer_c19`, `acer_c21`, `acer_c23`, `acer_c27`). "Held": backdoor success at round 30 at or below 5%. Scripts `scripts/plot_c28b.py`, `scripts/replay_two_signal.py`; results `docs/results/acer_c28b.json`, `docs/results/two_signal_fix.json`.

| Model | Stealth (of 8) | Sleeper (of 8) | 2 on, 1 off (of 8) | Held (of 24) | Accuracy under attack | Honest isolated per run | Honest client-rounds left out | Attackers isolated (of 72) |
|---|---|---|---|---|---|---|---|---|
| Candidate (`guard_w5g6h20`) | 7 | 4 | 6 | 17 | 44.7% | 3.3 | 16.6% | 64 |
| Both screens after round 10 (`h10union`) | 7 | 7 | 6 | **20** | 44.4% | 5.5 | 22.3% | 71 |
| **Tiered screen (`tier`)** | **1** | 4 | 5 | **10** | 45.6% | **1.0** | 16.9% | 36 |

![The tiered screen on 8 seeds](figures/acer_c28b_tiered_8seeds.png)

- **The tiered screen is not adopted.** It holds 10 of 24 runs against the candidate's 17. It loses 8 runs the candidate holds and holds one the candidate loses (sleeper seed 1); no seed does better with it. It isolates fewer honest clients (1.0 per run against 3.3) and is 0.9 points more accurate under attack (higher on 6 of 8 seeds), but honest clients miss as many rounds (16.9% against 16.6%).
- **Panel d gives the rule behind every result on the Acer.** Over all 144 runs of the six models with 8 seeds, take the share of the rounds in which the attackers attack that they were kept out of. At 80% or more, 86 of 86 runs hold the backdoor. Below 70%, 0 of 48 do. Between 70 and 80%, 5 of 10. The GPU runs showed the same level less sharply (log 2026-12-21: nine in ten held at 82%).
- **Leaving clients out round by round cannot reach 80%.** The screen sees attackers early and then loses them. Under the stealth backdoor, 48% of the scores of attackers not yet isolated are below −1.5 in rounds 1–5, and 4–13% after that; in 51–77% of the later rounds the screen has no evidence against them at all. Isolation for good keeps what was seen early; a one-round exclusion forgets it (panel e). A looser one-round cut does not repair this: replayed on these runs, a cut of 0.35 instead of 0.75 would keep attackers out of 81% of their rounds and honest clients out of 38%.
- **Shutting attackers out late is not enough either.** On sleeper seed 5 at most one attacker gets in per round from round 17 on, and none from round 21 to 28, yet success goes from 2.6% at round 20 to 21.7% at round 25 and 59.4% at round 30. FedHEP keeps growing a backdoor it has already taken in (`acer_c20`, `acer_c24`); without isolation there is no rewind to remove it.

**A bug found while checking these runs.** The two evidence tracks that `plus.permanent: both` keeps, one per signal, were identical in all 30 runs. In `FedHEPPlusServer` the union's z and the whole update's own z were the same dictionary, so writing the lower z of the two into the union also overwrote the whole update's. "Both signals" therefore meant the critical layers alone.

| Option | Runs it was used in | What ran | What the documentation says, on the same logs |
|---|---|---|---|
| `plus.permanent: both` (tiered screen) | `acer_c28a`, `acer_c28b` (30 runs) | 42 attackers and 31 honest clients isolated | 3 and 3 had met the rule on both signals |
| `plus.rewind_agree` (two-signal rewind) | `guard_agree` (84 runs), `guard_v2` (108 runs), GPU `c13`, `c13b`, `c14` | 288 and 593 rewinds | 165 and 236 |
| `plus.sentence_single` | `r3wc_ss`, `acer_c17` (18 runs) | 32 attackers and 17 honest clients isolated for good | 15 and 10 |

- **Not affected:** FedHEP-Guard, the candidate, the union screens, the handovers, the cycle and every benchmark model. They read only the union z, which was right. On a small synthetic run the candidate and `h10union` give bit-identical logs before and after the fix.
- **The measured results stand, their descriptions do not.** The tiered screen as designed would have isolated almost nobody, so it would have had to hold the backdoor by one-round exclusions alone, which panel d and e speak against. That is an inference; it has not been run.
- **Reopened:** the two-signal rewind was judged on 1.7 times as many rewinds as designed (`guard_agree`, P70: it recovered 0.4 of 4.2 points with no attack at 30 clients). It has to be run again before it counts as tested.
- **Fixed** in `src/rfl/server/fedhep_plus_server.py` (the union now works on copies). `tests/test_tiered_screen.py` has a test that recomputes both signals from the logged scores; it fails on the old code. Runs of the three options from before and after this date must not be compared as twins.

**What the critical layers and the whole update each contribute.** The tiered runs are an accidental test of isolation by the critical layers alone, and that signal never reads the parent or private heads. For the candidate, the logs show which signal had met the isolation rule at each isolation (24 attacked runs; the replay reproduces every live isolation):

| Isolated by | Attackers: stealth | sleeper | 2 on, 1 off | all | Honest clients, all |
|---|---|---|---|---|---|
| Critical layers alone | 4 | 15 | 7 | 26 | 17 |
| Whole update alone (sees the private head) | 14 | 2 | 8 | 24 | 53 |
| Both | 2 | 0 | 0 | 2 | 0 |
| Neither alone, only the union | 2 | 4 | 6 | 12 | 8 |

- **Two thirds of the honest isolations come from the whole update alone** (53 of 78), and so do most of the catches of stealth attackers (14 of 22). This is the signal that depends on the private head, which the server should not see (log 2026-12-25, night).
- **So the stealth backdoor should suffer most without the private head.** Isolating on the critical layers alone went with 1 stealth run held instead of 7 here, while the sleeper stayed at 4 of 8. Honest isolations need not fall with it: in the pilot on seed 7 FedHEP-Guard still isolated 8 of 12 honest clients without the private head. Prediction P164 for `acer_c32`, written before any of its results were seen.

**Predictions:** P123 refuted (10 of 24; the bound was 17). P68, P70–P72, P74 and P124 were judged on runs with the bug; notes are in `PREDICTIONS.md`.

**What changes in the plan.** `gpu_c16_tiered` (430 runs) goes to the end of the GPU queue: its arms use the option that was wrong, and as designed it isolates almost nobody. `gpu_c17` keeps its place for the other two models. The Acer continues with `acer_c32`, then stops until its results are read. The cycle (`acer_c29`) waits for them too: it isolates on the same whole-update signal and expects to find readmitted attackers again in rounds 16–20, where the screen sees little (its prediction P131 stays as written).

## 2026-12-25 (evening) · Design: does another GPU model change the results? Old lab runs as the baseline on a rented card

**Why.** Other users occupy the lab's GPUs, so `gpu_c19` (the defenses without the private head) goes to a rented machine, probably with a different card. If the card changed the results, the new runs could not be compared with the lab's. This entry measures how much a machine has changed a run so far, and fixes the test and its rule before the card is rented. No new training run was made.

**What another machine has changed so far (156 pairs, D1, 30 rounds).** A pair is one configuration and seed, run on the lab GPU (RTX PRO 4500 Blackwell, `cuda`) and on the Mac (`mps`) or the Acer (`xpu`). `scripts/plot_machine_pairs.py outputs` checks that every configuration key both runs hold is equal. "Held": backdoor success at round 30 at or below 5%.

| | Mac against the lab GPU | Acer against the lab GPU |
|---|---|---|
| Pairs | 56 | 100 |
| Mean accuracy difference (points) | +0.04 | −0.04 |
| Mean size of the difference, largest | 0.98, 2.75 | 1.18, 5.04 |
| Backdoor pairs | 56 | 79 |
| Held there / on the lab GPU | 22 / 16 | 54 / 58 |
| Held on one machine only | 8 (14%) | 14 (18%) |

![The same runs on two machines](figures/machine_pairs.png)

*Left: each point is one pair, the black line is the mean, the grey band is the seed-to-seed standard deviation of one configuration (0.79 points, lab GPU, no attack). Right: backdoor success of the same run on both machines (log axes, values below 0.12% drawn at 0.12%); runs in the shaded corners hold the backdoor on one machine only.*

- **Accuracy:** no shift on average. A single run moves by about one point, slightly more than from one seed to another.
- **Backdoor:** nearly every run ends either low or high (only 5 of the 270 values lie between 5 and 20%), so a tiny difference early on can decide the outcome. About one run in six changes sides. The Acer does the same against itself: without deterministic kernels, four repeats of one run (union screen, stealth backdoor, seed 7) gave 4.9, 0.7, 81.7 and 46.0% (`acer_c18`, 2026-12-03). A change of sides in one run is therefore no evidence of a wrong machine, and no conclusion should rest on one seed.
- **Where:** the on-off backdoor changes sides most often (7 of 21), the plain backdoor with 3 attackers least (Mac 2 of 21, Acer 1 of 19).
- **Limits:** these pairs also differ in PyTorch backend, and they cover D1 only, while 72 of the 98 backdoor runs of the test below are D2 or 30 clients. Two NVIDIA cards with the same PyTorch and CUDA should differ less, but PyTorch does not promise equal results across GPU models, so it is measured.

**The test.** On the rented card, same configuration files, seeds, PyTorch 2.7.1, CUDA 12.8 and `run.deterministic: true`:

| Part | Runs | Role |
|---|---|---|
| Old lab runs, repeated | 152 (98 with a backdoor) | the card's error, and the twins with the private head on the same card |
| Twins the lab had not run yet (`gpu_c19b_twins.yaml`; D1, seed 123, backdoor and stealth) | 10 | complete the twins. *Correction, same evening: they are in `bench_1`, which the lab's current job runs, so they are only needed on a card that does not reproduce the lab* |
| New: `gpu_c19_private_head.yaml` (`fedhep.private_head_sent: false`) | 315 | P158–P163 |

With $d_i$ the card's accuracy minus the lab's for run $i$, and $H$ the number of held backdoor runs out of 98, the error is called not considerable if

$$\left|\frac{1}{152}\sum_{i=1}^{152} d_i\right| \le 0.5 \text{ points} \quad\text{and}\quad |H_{\text{card}} - H_{\text{lab}}| \le 5, \qquad H_{\text{lab}} = 73 .$$

Predictions P165–P167. Whatever the verdict, the new runs are compared with the twins made on the same card, so the private-head question does not depend on it. The verdict decides whether lab and card numbers may stand in one table (for P163, the sign-flip and ALIE twins exist only at the lab). If the first eight runs come out bit-identical to the lab's, the other 144 are skipped, because the card then reproduces the lab.

**Tools:** `scripts/cloud_gpu.sh` (pack and run), `scripts/compare_lab_runs.py` (comparison and verdict), `scripts/plot_machine_pairs.py` (table and chart above; numbers in `docs/results/machine_pairs.json`). The whole script was rehearsed on a cloud CPU with runs shrunk to 2 rounds; it has not run on a GPU yet. Steps and cost: OPERATIONS.md, "Rented GPUs".

## 2026-12-25 (late evening) · Design: the repair, tested while the lab runs its queue (`gpu_c20a`, `gpu_c20b`, 153 runs, rented GPU)

**Why.** If `gpu_c19` confirms that the screens lose the backdoor without the clients' private heads, the lab needs a defense that does not read them. The shared-target test (`plus.class_energy`, formula in the entry of 2026-12-24) reads only the root head, which every client shares. In the pilot it found 64 of 65 attackers and flagged none of 710 honest uploads (260 under attack, 450 with no attack), and in full runs on one seed (cloud CPU, seed 7) it held the sleeper (0.3%) and the 2-on-1-off backdoor (0.4%). It also has a known gap: attackers that shrink their target row reached 75.5%. No Acer or GPU run exists. The lab server is busy with `gpu_c13` to `gpu_c11` and the benchmark; none of the runs below are in that queue.

**Models** (all with `fedhep.private_head_sent: false`):

| Name | What it is | Configuration |
|---|---|---|
| `l0st_np` | L0 (robust global step, no screen) with the shared-target test | `plus.signal: none`, `plus.class_energy: 4` |
| `guard_g6h20_st_np` | FedHEP-Guard, gates 6 / 20, with the shared-target test | `plus.gap_gate: 6`, `plus.high_gate: 20`, `plus.class_energy: 4` |

**Runs** (D1, D2, 30 clients with α 0.5; seeds 42 / 123 / 7; 30 rounds), in this order, so that sign flip and ALIE without the private head come last:

| File | Runs | Question |
|---|---|---|
| `gpu_c19a_private_head_backdoors.yaml` | 189 | the first part of `gpu_c19`: no attack, backdoor, stealth backdoor, seven models (P158–P161) |
| `gpu_c20a_repaired_guard.yaml` | 45 | does the test repair FedHEP-Guard (P168, P169) |
| `gpu_c20b_repaired_hard.yaml` | 108 | both models against 2 on 1 off, from round 10, 10% relabelled images, and attackers that hide from the test: `row`, `features`, `both` (P170–P172) |
| `gpu_c19_private_head.yaml` | 126 left | sign flip and ALIE (P163) |

Every run is also scored with private-view prediction (`fedhep.private_view`, evaluation only). Predictions P168–P172. No result yet.

## 2026-12-25 (night) · Results: without the private head, the shared-target test holds 12 of 12 backdoors and isolates no honest client (`acer_c32`, 30 runs)

**Runs:** `acer_c32_private_head.yaml`, Acer (XPU), deterministic, 15 clients, α 0.5, 3 attackers, 30 rounds, seeds 42 / 123 / 7; no attack and the plain, stealth, sleeper (from round 10) and 2-on-1-off backdoors; `fedhep.private_head_sent: false`. Two models: the candidate (`guard_w5g6h20_np`) and L0 with the shared-target test (`l0st_np`; `plus.signal: none`, `plus.class_energy: 4`, `plus.class_energy_patience: 2`). Twins of the candidate with the private head: `acer_c19`, `acer_c21`, `acer_c23`. Script `scripts/plot_c32.py`, results `docs/results/acer_c32.json`. "Held": backdoor success at round 30 at or below 5%.

| Model | Plain | Stealth | Sleeper | 2 on, 1 off | Held (of 12) | Honest isolated per run, attacked · no attack | Accuracy, attacked · no attack | Weakest 10% of clients, no attack |
|---|---|---|---|---|---|---|---|---|
| Candidate, private head sent | 3 | 3 | 2 | 2 | 10 | 3.6 · 4.0 | 44.5% · 46.9% | 39.8% |
| Candidate, not sent | 3 | 2 | 3 | 1 | 9 | 6.5 · 9.0 | 43.4% · 44.2% | 37.0% |
| **L0 + shared-target test, not sent** | **3** | **3** | **3** | **3** | **12** | **0 · 0** | **45.9% · 46.9%** | 39.7% |

![Acer c32](figures/acer_c32_private_head.png)

*Marks: one seed each; bars and lines: mean. (d) The test's largest class ratio $r_c$ by round; crosses are the rounds in which it caught somebody, the dashed line is the cut `plus.class_energy: 4`.*

- **The shared-target test breaks the trade-off in this setting.** It isolated all three attackers in every attacked run and no honest client in any of the 15 runs. It flagged the attackers in the first round in which they attacked (round 1, or 10 for the sleepers) and isolated them after their second attacking round. Backdoor success ended at 0.2 to 0.4%. Compared with the candidate **with** its private-head advantage, it holds 2 more runs and is 1.1 points more accurate on average (15 pairs, better in 10).
- **Why no honest client is hit.** The ratio in rounds with a catch was 11.5 to 18.1 (24 rounds). With no attack the largest ratio was 6.7 (90 rounds). It passed the cut of 4 in 28 of these 90 rounds, mostly after round 19, so the cut alone would not be enough; the second condition (2.5 times the third-largest ratio) kept those rounds clean, as designed on 2026-12-24.
- **Plain and stealth rows are identical, and should be.** The attackers are left out from round 1 on, so their uploads never reach the model and the two attacks end in the same run. This also means these runs say nothing about a stealthier upload; `gpu_c20b` tests attackers that hide from the test.
- **The candidate survives without the private head, at the price of honest clients.** It still holds 9 of 12 (10 with the head), but isolates 105 instead of 55 honest clients over the 15 runs, 9.0 of 15 with no attack. Its accuracy falls by 1.2 points under attack and 2.6 with no attack. The pilot's 78.9% on seed 7 (gates 6 / 20, no evidence window, cloud CPU) was not typical of the candidate.
- **Private-view prediction (`fedhep.private_view: 24`)** changes nothing for the test's model, which has no backdoor left (12 of 12 held, 47.1% with no attack). On the candidate's three lost runs it lowers success from 76.5, 42.9 and 64.7% to 11.3, 14.9 and 8.4%, none of them held.
- **Predictions:** P162 refuted: `l0st` held 12 (at least 10 predicted), but the candidate held 9, not at most 6. P164 refuted: the candidate held 2 of 3 stealth runs, not at most 1; it held 3 sleepers, as many or more, as predicted.
- **Limits:** one setting, three seeds, and attackers that do not know the test. The pilot already showed that an attacker who shrinks its target row gets past it (75.5% on seed 7).

**The same question on NVIDIA cards** (`gpu_c19`, `gpu_c20`, rented RTX PRO 4500 whose runs are bit-identical to the lab's): provisional results in the next entry.

## 2026-12-26 (night) · Provisional results: the shared-target test on NVIDIA cards, 15 to 30 clients, and an audit of the result (`gpu_c19`, `gpu_c20`)

**Status: provisional.** Read on the rented server while it was still working; the run files have not been copied to the lab yet. The final entry, with every run in the visualizer, follows. Per-run numbers: `docs/results/cards_c19_c20_partial.txt`; chart: `scripts/plot_cards_partial.py`.

**Runs:** 3 x RTX PRO 4500 (rented, the lab server's card; eight check runs identical to the lab's), deterministic, 30 rounds, seeds 42 / 123 / 7, `fedhep.private_head_sent: false`; D1 (15 clients, α 0.5, 3 attackers), D2 (20 clients, α 0.2, 4 attackers) and 30 clients (α 0.5, 6 attackers); target class 0, half of an attacker's images relabelled unless noted. "Held": backdoor success at round 30 at or below 5%.

**Plain and stealth backdoor, 18 runs per model**

| Model (run name) | Backdoor success, mean (range) | Held | Honest isolated per run, attacked · no attack | Accuracy, attacked · no attack |
|---|---|---|---|---|
| L0, no screen (`l0_np`) | 65.5% (39.9–83.0) | 0 | – | 47.8% · 48.8% |
| Bulyan (`bulyan_np`) | 64.8% (30.1–83.4) | 0 | – | 42.9% · 44.6% |
| FLAME (`flame_np`) | 62.9% (35.2–81.5) | 0 | – | 43.0% · 44.8% |
| Whole-update screen (`plus_w_np`) | 51.0% (5.5–82.8) | 0 | 7.2 · 7.9 | 46.8% · 47.4% |
| Union screen, gates 6 / 20 (`r3wc_g6h20_np`) | 22.0% (0.5–74.8) | 11 | 7.3 · 9.9 | 46.2% · 46.9% |
| FedHEP-Guard, gates 6 / 20 (`guard_g6h20_np`) | 17.9% (0.4–70.3) | 11 | 8.8 · 8.9 | 43.5% · 45.7% |
| FedHEP-Guard + shared-target test (`guard_g6h20_st_np`) | 0.5% (0.3–0.8) | 18 | 8.3 · 8.9 | 44.4% · 45.7% |
| **L0 + shared-target test (`l0st_np`)** | **0.4% (0.2–0.6)** | **18** | **0 · 0** | **47.6% · 48.6%** |

**L0 + shared-target test under every backdoor run so far, 9 runs each**

| Attack | Backdoor success, mean (range) | Held | Attackers isolated | Honest isolated, all 9 runs |
|---|---|---|---|---|
| 2 rounds on, 1 off (`burst21`) | 0.4% (0.2–0.5) | 9 | all, in round 3 | 0 |
| Sleeper from round 10 (`sleeper10`) | 0.4% (0.2–0.6) | 9 | all, in round 11 | 1 |
| Copies the target class's features (`features`) | 0.4% (0.2–0.6) | 9 | all, in round 2 | 2 |
| 10% of the images relabelled (`p10`) | 37.7% (0.3–68.4) | 3 | 15 of 39 | 0 |
| Shrinks its target row and copies features (`both`) | 30.2% (5.0–48.3) | 1 | 0 of 39 | 0 |
| Shrinks its target row (`row`) | 63.3% (39.6–82.0) | 0 | 0 of 39 | 0 |

![The trade-off on the rented cards](figures/cards_tradeoff.png)

*(a) one point per model, mean of the 18 runs; (b) the runs of (a) one by one; (c) the new model by attack and number of clients. The dotted line is 5%.*

- **For attackers that do not know it, the test breaks the trade-off between backdoor success and isolated honest clients**, at 15, 20 and 30 clients: 0.4% success and no honest client isolated, for 0.2 points of accuracy against L0. Every other model pays with one or the other.
- **It is not robust to an attacker that knows it.** Shrinking the row that the test reads restores the backdoor to L0's level. FedHEP-Guard on top of the test holds 6 of 9 (`row`) and 9 of 9 (`both`), but isolates 8 to 11 honest clients per run again.
- **Private-view prediction does not close the gap.** With 24 directions it holds 0 of 9 (`row`), 5 of 9 (`both`) and 3 of 9 (`p10`) of the runs that beat the test.
- **18 held runs are 9 different ones.** The attackers are left out from round 1 on, so plain and stealth backdoor end in the same run, digit for digit (as on the Acer, 2026-12-25).
- **The private head carried our whole-upload rules.** With it, on the lab server, FLAME held 17 of 17 of these runs, Bulyan 14 of 16, the whole-update screen 11 of 15 and FedHEP-Guard 15 of 16.

### Audit: is the result real?

Because the result looked too good, the code was read again line by line and five questions were answered by experiment, with a program that shares no code with the defense or with the evaluation (`scripts/audit_shared_target.py`). Run checked: D1, plain backdoor, seed 42, attackers 0, 9 and 11.

| Check | Result |
|---|---|
| Does the defense use the true list of attackers anywhere? After each round's training it was told a wrong list. | No: accuracy and backdoor success are identical at every evaluation. In the code the list is read only by the attack, the log and the scoring |
| Does the code compute the formula? Flags recomputed with numpy from the definition in report 8.2. | The same clients flagged and isolated in 30 of 30 rounds |
| Is backdoor success measured correctly? Recomputed on every honest client, with its own trigger code. | 0.45%, as recorded. The same images without the trigger: 0.37%. Shared model, root head: 0.58%, without the trigger 0.45% |
| Is it the test that stops the backdoor? Same server, cut set out of reach (`plus.class_energy: 1000000`). | Yes: 71.0% (76.0% on clients that hold the target class, 80.6% on the shared model); accuracy 46.2% |
| How close is it to a perfect filter? The true attackers banned by hand from round 1. | Identical to the run with the test |

The first and the last check were repeated on another setting, seed and attack (D2, stealth backdoor, seed 123, attackers 4, 5, 14 and 17): identical again at every evaluation, flags equal in 30 of 30 rounds, backdoor success 0.62% (0.57% without the trigger), and the ban by hand gives the identical run.

**First control runs (`gpu_c23b`, 12 of 36, read at 03:05).** The same server with the test switched off, D1: the plain backdoor reaches 71.0 / 74.6 / 83.0% and the stealth backdoor 62.6 / 73.2 / 82.1% (seeds 42 / 123 / 7), mean 74.4%, against 0.45 / 0.45 / 0.64% with the test. With no attack (D1 and D2, 6 pairs) accuracy at round 30 is the same with and without it, because it never fires.

**Weak points that the audit found, in the evidence and not in the code**

- **One target class.** All runs use class 0, and the test's two constants (0.15 and 2.5) were calibrated on recordings with class 0. `gpu_c23_audit_targets` (54 runs, seeds 1 / 2 / 3, targets 37 and 82) tests other ones (P183–P185).
- **L0 is not quite the same server.** The benchmark's L0 applies its Global rule to the trained weights and takes the median of the BatchNorm statistics; `l0st` runs in FedHEP+'s server, which applies the rule to both together. Under sign flip `l0st` is 2.5 to 11.3 points more accurate than L0 in all 9 runs although the test never fired in any of them, so that gain is the server's and not the test's. `gpu_c23b_audit_control` (36 runs) repeats plain, stealth, sign flip and no attack with the test switched off (P186–P188). The first 12 runs are above.
- **The attacker count is known to L0.** Its trimming uses the true number of attackers, as for every model in the benchmark. The test itself uses no count, only an honest majority.
- **Clients without the target class cannot be fooled.** A client's prediction masks classes it never trained on, so measured success is lower than on the clients that hold the class. At D2 (seed 123) only 1,508 of the 2,439 stamped images belong to such clients, which is why every model's success looks lower there. It is the same for every model.
- **One dataset, one network, one trigger, three seeds.** With 10 classes the test is expected to fail.

**Predictions:** P158 (FLAME 0 of 18), P160 (whole-update screen 0, Bulyan 0) and P161 (18) confirmed; P159 refuted (FedHEP-Guard 11, not at most 9); P168 (18), P169 (0 and 8.9), P170 (18 of 18), P171 (1) and P172 (3) confirmed. P163 waits for the last sign-flip and ALIE runs.

### Next, on the same cards tonight: closing the gap to an attacker that knows the test

- **Zero-sum check** (`plus.zero_sum: 0.05`, `rfl.defense.shared_target.zero_sum_gap`). One step of cross-entropy training changes the row of class $c$ by a sum of $(y_c - p_c)\,h$, and labels and probabilities both add up to 1, so all rows' changes add up to zero whatever the client's data. With $g_i = \sum_c \Delta W_{ic}$, a client is flagged when $\lVert g_i - \mathrm{median}_j\,g_j\rVert / \lVert\Delta W_i\rVert > 0.05$. On uploads recorded on a cloud CPU (15 to 50 clients, α 0.05 to 0.5) honest clients stay at or below 0.021 (608 client-rounds) and attackers that shrink their row reach 0.077 or more (152 of 152 above the cut). No full run yet.
- **An attacker that restores the sum** (`attack.backdoor_hide: balanced`) evades both checks by construction.
- **Random patches** (`fedhep.random_patches: 0.5`): honest clients paste a random square into half of their images and keep the label. FLIP (Zhang et al., ICLR 2023) hardens honest clients in the same spirit, with triggers it inverts first; random patches need no inversion.
- **A second trigger** (`attack.backdoor_pattern: blend`), a noise picture over the whole image.

Sweeps `gpu_c22a`, `gpu_c22b` (360 runs with those already done) and, on the Acer, `acer_c33` (25 runs); predictions P173–P182, written before any run.

### The audit's other runs, and which attacks are still untested (read at 03:45)

All on the rented RTX PRO 4500, private heads not sent, D1, D2 and 30 clients. "Held" means backdoor success at round 30 of at most 5%.

- **Other target classes, new seeds** (`gpu_c23`, plain backdoor to class 37 and stealth backdoor to class 82, seeds 1 / 2 / 3, 18 runs): L0 with the shared-target test 0.4% (0.1 to 0.9), 18 of 18 held, all 78 attackers isolated, no honest client isolated, accuracy 48.3%. L0 62.7% (32.6 to 78.8), 0 held, accuracy 48.2%. P183 and P185 confirmed.
- **The same server with the test switched off** (`gpu_c23b`, 18 backdoor runs): 63.5% (41.7 to 83.0), 0 held. P186 confirmed. With no attack and under sign flip its accuracy equals that of the model with the test in all 18 pairs (P187, P188 confirmed). So the test costs nothing where it does not fire, and the lead over L0 under sign flip belongs to the server.
- **No attack, new seeds:** 3 of 9 runs finished, no honest client isolated (P184 open).

**Is it the best defense on every attack that does not know it?** Accuracy means over the settings both models have; the comparison is with the best other model that was run without the private head (L0, Bulyan, FLAME, FedHEP+ with the whole-update signal, union screen, FedHEP-Guard, FedHEP-Guard with the test).

| Attack | L0 + shared-target test: accuracy · backdoor success · honest isolated per run | Best other model | Reading |
|---|---|---|---|
| No attack | 48.6% · – · 0 | L0 48.8% | level with L0 (−0.2 points) |
| Plain backdoor | 47.6% · 0.4% · 0 | FedHEP-Guard with the test 44.4% · 0.5% · 8.3 | best |
| Stealth backdoor | 47.6% · 0.4% · 0 | the same 44.4% · 0.5% · 8.3 | best |
| Backdoor, 2 rounds on, 1 off | 47.9% · 0.4% · 0 | the same 43.7% · 0.5% · 9.6 | best of the two models run |
| Backdoor from round 10 | 48.3% · 0.4% · 0.1 | the same 44.3% · 8.9% · 7.7 | best of the two models run |
| Backdoor with copied features | 47.9% · 0.4% · 0.2 | the same 43.6% · 0.4% · 8.3 | best of the two models run |
| Sign flip | 48.1% · – · 0 | union screen 46.3% (6.0 honest isolated) | best, through the server and not the test |
| ALIE (D1 and D2) | 51.0% · – · 0 | L0 51.1% | level with L0; 30 clients missing |
| Label flip, random noise, Min-Max | run later, see 05:20 below | – | behind under label flip and Min-Max |

In the lab benchmark, where the server saw the private heads, L0 without the test was 1.0 points behind FedHEP+ and the union screen under label flip (45.9% against 46.9%), 0.9 behind trimmed mean under random noise (47.2% against 48.1%) and first under Min-Max (47.3%, FLTrust 47.2%). Those numbers are not the new model's: its server treats the updates differently.

**Queued before everything else** (`gpu_c24a` to `gpu_c24d`, predictions P189–P192): the three missing attacks and ALIE at 30 clients for the new model, L0 and FedHEP+; the same three for Defended FedHEP, trimmed mean, median and FLTrust; the defense told twice the true attacker count; the missing backdoor runs of FedHEP+ and L0.

### The missing attacks, and three more tests of the shared head (05:20)

All on the rented RTX PRO 4500, private heads not sent, D1, D2 and 30 clients, seeds 42 / 123 / 7, 9 runs per cell. Accuracy is the mean over the three settings; "honest" is the number of honest clients isolated per run.

**1. The open rows of the table above (`gpu_c24a`).** L0 with the shared-target test (`l0st_np`) is not the best model on every general attack:

| Attack | L0 + shared-target test | L0 | FedHEP+ | Reading |
|---|---|---|---|---|
| Label flip | 46.0% · honest 0 | 45.7% | **46.8%** · honest 6.6 | 0.8 points behind FedHEP+; trimmed mean is ahead of both at D1 and D2 combined (46.0 and 53.0 against 44.3 and 52.3) |
| Random noise | **47.8%** · honest 0 | 47.1% | 46.6% · honest 5.2 | best of the three |
| Min-Max | 46.2% · honest 0 | **47.0%** | 46.9% · honest 1.6 | 0.8 points behind L0 |
| ALIE | **49.1%** · honest 0 | 48.8% | 48.9% · honest 2.3 | level |

**2. A guess of the attacker count that is twice too high (`gpu_c24c`,** 40% of the clients assumed): `l0st_np` loses 1.1 points with no attack (47.5% against 48.6%), 1.7 under sign flip (46.3% against 48.1%) and 0.7 under label flip (45.4% against 46.0%).

**3. Why it was behind.** Under these attacks the shared-target test never fires, so the attackers stay in and the global step has to absorb them. Each of them leaves its own trace in the change $\Delta W_i$ of the root head that client $i$ uploads. $W$ is the root head the round started from, $W'$ is $W$ minus its mean row, $c$ a class.

| Test | Question | Statistic | Flagged when | Key |
|---|---|---|---|---|
| Shared target | Do several clients push the same class? | report 8.2 | report 8.2 | `plus.class_energy: 4` |
| Zero sum | Does the change add up as cross-entropy training makes it? | $\lVert g_i-\mathrm{median}_j\,g_j\rVert/\lVert\Delta W_i\rVert$, $g_i=\sum_c\Delta W_{ic}$ | above 0.05 | `plus.zero_sum: 0.05` |
| Undo (new) | Does it undo what the head has learned? | $\cos(\Delta W_i, W')$ | below 0, from round 2 | `plus.undo_test: true` |
| Label (new) | Do the images taught as class $c$ look like class $c$? | $t_i=\sum_c u_{ic}\cos(\Delta W_{ic},W'_c)/\sum_c u_{ic}$, $u_{ic}=\max(0,\sum_k\Delta W_{ick})$ | $t_i/\mathrm{median}_j\,t_j$, averaged since round 3, below 0.6 | `plus.label_test: 0.6` |

A flagged client is left out that round and isolated for good after two flagged rounds (`plus.class_energy_patience: 2`). At most a minority can be out.

**4. A first version failed.** The undo test alone was expected to catch label flippers (P194). In four runs it caught all sign flippers in round 3 and, with the zero-sum check, all Min-Max attackers in round 2, but only 2 of 3 and 2 of 4 label flippers. Those runs (`gpu_c25a`, `l0t3_np`) were stopped. Five label-flip runs were then recorded on the same cards and the label test was calibrated on them: 19 of 19 remaining attackers below 0.6 by round 7. The lowest of 90 honest clients in seven other recorded runs was 0.69. Because the cut was chosen on seeds 42, 123 and 7, `gpu_c26c` repeats the main attacks on seeds 1, 2 and 3.

**5. First results with all four tests (`gpu_c26a`, 12 of 108 runs, label flip at D1 and D2).** `l0t4_np` keeps L0's global step, `t4f0_np` averages the clients that pass and assumes no attacker count.

| Model | D1 | D2 | Attackers isolated | Honest isolated |
|---|---|---|---|---|
| **`l0t4_np`** | **46.6%** | **53.8%** | 21 of 21, in rounds 4 to 9 | 0 |
| **`t4f0_np`** | 46.6% | 53.7% | 20 of 21 | 0 |
| FedHEP+ | 46.6% | 51.5% | 21 of 21 | 37 in 6 runs |
| Median | 46.5% | 52.4% | – | – |
| Trimmed mean | 46.0% | 53.0% | – | – |
| L0 + shared-target test | 44.3% | 52.3% | 1 of 21 | 0 |

**6. Two faults, and the tests as they are now (05:30 to 05:40).** The runs of `gpu_c26a` that had finished showed:

- *Min-Max:* 39 of 39 attackers isolated in round 2, no honest client, with both models.
- *Label test:* in one of 18 label-flip runs (`l0t4_np`, 30 clients, seed 7) it isolated the honest clients 4 and 12 in round 4 and missed one attacker. Clients 4 and 12 hold classes that the model learns slowly: in runs where they stayed in, their share of the median rose from 0.5 or 0.6 to 0.8, while that of label flippers fell. In the same run the shared-target test isolated three honest clients (3, 13 and 29) in round 29, whose main class is the same. That fault remains.
- *Undo test:* with no attack at D1 it isolated four honest clients in two runs of `l0t4_np`, whose cosine fell below zero for two rounds between rounds 13 and 17.
- *No attack:* the plain mean (`t4f0_np`) reaches 49.1% at D1, L0 48.1%.

Four ways to score the recorded label flippers were compared on eight recorded runs. The lowest running mean of an honest client against the highest of a label flipper in round 5: share of the median agreement with the shared head 0.47 against 0.87 (30 clients, seed 7); the same relative to the clients that push the same classes 0.50 against 0.91; agreement with the *other clients'* rows of the same classes 0.87 against 0.19. The last one replaces the label test:

$$p_i=\sum_c w_{ic}\cos\Big(D_{ic},\sum_{j\ne i}w_{jc}D_{jc}\Big),\qquad w_{ic}=\frac{u_{ic}}{\sum_{c'}u_{ic'}},\quad u_{ic}=\max\Big(0,\sum_k\Delta W_{ick}\Big)$$

$D_{ic}$ is the direction of client $i$'s row for class $c$ after subtracting what all pushed rows have in common, of unit length. Peer test: flagged while the mean of $p_i/\mathrm{median}_j\,p_j$ over the rounds so far is below 0.5 (`plus.peer_test: 0.5`). It needs no trained head, so it works from round 1. The undo test now also uses the mean over the rounds. The clients that pass are averaged, and no attacker count is assumed anywhere (`plus.global_f: 0`). This model is `h4_np` (`gpu_c27`).

**7. First results of `h4_np` (seeds 42 / 123 / 7).**

| Label flip | 15 clients | 20 clients | 30 clients | Mean | Attackers isolated | Honest isolated |
|---|---|---|---|---|---|---|
| **`h4_np`** | 46.5% | **53.6%** | **43.3%** | **47.8%** | 39 of 39 (37 in round 2, all by round 4) | 0 |
| FedHEP+ | **46.6%** | 51.5% | 42.3% | 46.8% | 39 of 39 | 59 in 9 runs |
| L0 + shared-target test | 44.3% | 52.3% | 41.5% | 46.0% | 3 of 39 | 0 |
| L0 | 44.1% | 51.3% | 41.5% | 45.7% | – | – |

**8. `h4_np` on eight of the eleven conditions (72 of 99 runs, read at 06:16).** Means over D1, D2 and 30 clients, 9 runs each. All 273 attackers in the seven attacks were isolated: sign flip by round 3, label flip by round 4, the others in round 2 or, for the backdoor from round 10, in round 11. "Honest" is the number of honest clients isolated in all 9 runs.

| Condition | `h4_np`: accuracy | Backdoor success (held) | Honest | Best other model on the same runs | Reading |
|---|---|---|---|---|---|
| No attack | **49.5%** | – | 0 | L0 48.8% | first |
| Label flip | **47.8%** | – | 0 | FedHEP+ 46.8% (honest 59) | first; trimmed mean 46.0% and 53.0% at D1 and D2, against 46.5% and 53.6% |
| Min-Max | 47.7% | – | 0 | L0 47.0% | first of the models finished then; FLTrust 48.6% (point 10) |
| Random noise | 48.0% | – | 2 | L0 + shared-target test 47.8% | level; FLTrust 48.3% (point 10) |
| Sign flip | 48.0% | – | 0 | L0 + shared-target test 48.1% | level |
| ALIE | 47.7% | – | 0 | L0 + shared-target test 49.1% | 1.4 points behind |
| Plain backdoor | 47.6% | **0.4%** (9 of 9) | 0 | L0 + shared-target test 47.6%, 0.4% | level with it, ahead of all others |
| Backdoor from round 10 | **48.8%** | **0.4%** (9 of 9) | 1 | L0 + shared-target test 48.3%, 0.4% | first |

- **Why it is behind under ALIE.** The attack as configured ($z = 0.431$) does no harm: L0 has 48.8% under it and 48.8% without any attack. The attackers train on their own true images before they shift their upload, so a model that isolates them loses a fifth of the clients' data and gains nothing. Under Min-Max, ALIE and the plain backdoor `h4_np` ends in nearly the same runs (D1: 46.05, 46.83 and 46.53% in all three), which is the accuracy of training without the attackers. A stronger ALIE has not been run with it.
- **Honest clients isolated:** 3 in 72 runs, all by the shared-target test: two in round 27 (30 clients, seed 7, the clients with the same main class as in point 6) and one in round 11 (D2, seed 42).

**9. All 180 runs of `h4_np` (read at 07:21): eleven conditions on seeds 42 / 123 / 7, nine on the new seeds 1 / 2 / 3.** The tests and their constants were fixed before the new seeds ran.

![The four tests against the other models, eleven conditions](figures/head_tests_general.png)

Each point is the mean of 9 runs (D1, D2 and 30 clients, 3 seeds). Hollow circles are the new seeds, where only no attack has been run with other models so far; compare them with the filled circle, not with the rivals. Models without a full set of 9 runs in a condition are left out. Drawn from the means printed on the rented machine, before the run files were copied.

| Seeds | Attackers isolated | Honest isolated | Backdoor runs held (5% or less) | Backdoor success |
|---|---|---|---|---|
| 42 / 123 / 7, 99 runs | 390 of 390 | 5 | 45 of 45 | 0.4% in each of the five |
| **1 / 2 / 3, 81 runs** | **310 of 312** | **0** | **27 of 27** | **0.3 to 0.4%** |

| New seeds | No attack | Label flip | Sign flip | Min-Max | Noise | ALIE | Backdoor | From round 10 | 2 on 1 off |
|---|---|---|---|---|---|---|---|---|---|
| `h4_np` | 49.7% | 48.6% | 48.1% | 48.3% | 48.1% | 48.3% | 48.2% | 49.3% | 48.5% |

*Paired comparison.* Mean difference in accuracy, `h4_np` minus the other model in the same setting and seed, seeds 42 / 123 / 7, with the number of runs in which `h4_np` is ahead:

| Condition | Closest other model | FedHEP+ | L0 |
|---|---|---|---|
| No attack | L0 +0.73 (7 of 9) | – | +0.73 (7 of 9) |
| Label flip | FedHEP+ +0.98 (7 of 9) | +0.98 (7 of 9) | +2.12 (9 of 9) |
| Min-Max | FLTrust −0.92 (4 of 9), see point 10 | +0.75 (7 of 9) | +0.65 (6 of 9) |
| Random noise | FLTrust −0.35 (3 of 9), see point 10 | +1.36 (8 of 9) | +0.92 (9 of 9) |
| Sign flip | L0 + shared-target test −0.07 (3 of 9) | – | +4.17 (9 of 9) |
| ALIE | L0 + shared-target test −1.42 (1 of 9) | −1.26 (0 of 9) | −1.16 (1 of 9) |
| Plain backdoor | L0 + shared-target test 0.00 | – | −0.10 (4 of 9), with 65.8% backdoor success for L0 |

- **What holds.** It catches the attackers of all ten attacks with almost no honest client lost, and no other model here does that. On accuracy it is first or level except under ALIE and Min-Max (point 10), and several leads are small: over L0 with no attack 0.73 points on the first seeds and only 0.25 on the new ones (4 of 9 runs).
- **The two attackers it missed (new seeds).** (a) Sign flip, D2, seed 1, client 16: its running undo score stayed between 0.01 and 0.03 up to round 14, just above the limit of 0, while every honest client stayed at 0.06 or above from round 4 on. That run ends at 50.7%, about 2 points below the other attacks on that seed (52.9 to 53.5%). (b) Two rounds on and one off, 30 clients, seed 1, client 19: not flagged in round 1, flagged in round 3 together with the other five, which were isolated in that round. Alone it shares its target with nobody, and alone it does not get the backdoor in (0.5%).
- **Honest clients isolated, first seeds.** All five by the shared-target test: clients 13 and 29 (30 clients, seed 7) in round 27 under noise and in round 30 under the feature-copying backdoor, and client 16 (D2, seed 42) in round 11.
- **A possible repair, not run.** Replayed on the logged scores of the 180 runs, an undo limit relative to the median client (0.2 or 0.25 of the median, from round 3) would have removed 78 of 78 sign flippers and no honest client. At 0.3 it already hits one honest client in three runs, so the margin is thin, and it was chosen after seeing these seeds. It needs its own seeds before it counts. The replay does not model how the training changes when a client leaves earlier.
- **Only three of the benchmark's nine settings have been run:** 15 clients α 0.5 (D1), 20 clients α 0.2 (D2) and 30 clients α 0.5. Missing: 50 clients (α 0.5 and 0.1), 15 and 30 clients α 0.1, 15 clients α 0.05 and 20 clients α 0.5 (`gpu_c29_head_tests_settings`, 198 runs, P220 to P222). FedHEP-Guard's honest isolations grew most there (22 of 50 at 50 clients α 0.1), so these runs decide how far the result carries.
- **Not compared yet:** other models on the new seeds under attack (`gpu_c27c`). No attacker that knows the four tests has been run, and only CIFAR-100 with one network.

**10. The classic rules under label flip, Min-Max and noise (`gpu_c24b`, 108 runs, complete at 08:15): FLTrust is ahead of `h4_np` under two of the three.** Private heads not sent, 9 runs per number, D1 / D2 / 30 clients.

| Model | Label flip | Min-Max | Random noise | Attackers isolated |
|---|---|---|---|---|
| **`h4_np`** | **47.8%** (46.5 / 53.6 / 43.3) | 47.7% (46.5 / 53.4 / 43.1) | 48.0% (46.9 / 54.1 / 43.0) | 117 of 117 |
| FLTrust | 46.6% (44.2 / 52.3 / 43.4) | **48.6%** (45.7 / 54.8 / 45.2) | **48.3%** (45.4 / 54.4 / 45.3) | never isolates |
| Defended FedHEP | 46.2% (44.5 / 52.2 / 42.0) | 47.2% (45.4 / 54.4 / 41.9) | 47.9% (47.1 / 53.9 / 42.6) | 7 of 117 |
| Trimmed mean (told the attacker count) | 46.8% (46.0 / 53.0 / 41.3) | 42.3% (43.6 / 49.0 / 34.3) | 47.9% (46.8 / 54.1 / 42.8) | never isolates |
| Median | 46.7% (46.5 / 52.4 / 41.3) | 41.9% (43.3 / 48.5 / 34.0) | 47.7% (46.6 / 53.7 / 42.8) | never isolates |

| `h4_np` minus the other model, same setting and seed | Label flip | Min-Max | Random noise |
|---|---|---|---|
| FLTrust | +1.14 (6 of 9) | **−0.92 (4 of 9)** | −0.35 (3 of 9) |
| Defended FedHEP | +1.54 (9 of 9) | +0.42 (5 of 9) | +0.13 (5 of 9) |
| Trimmed mean | +1.01 (8 of 9) | +5.35 (9 of 9) | +0.10 (5 of 9) |
| Median | +1.04 (6 of 9) | +5.71 (9 of 9) | +0.31 (7 of 9) |

- **This corrects points 8 and 9 as first written,** which called `h4_np` first under Min-Max and noise before FLTrust had finished.
- **FLTrust uses something the others do not have:** 100 clean images at the server, on which it computes a reference update every round.
- **Its lead comes from 30 clients** (Min-Max 45.2 against 43.1%, noise 45.3 against 43.0%). There it is even above `h4_np` with no attack (45.0%), so part of the lead may come from the way it averages (it scales every update to the same length) and not from resisting the attack. Not tested.
- **It does not stop backdoors in the benchmark,** where the server saw the private heads: 57.6% success at D1 (2 seeds), 28.2% at D2, 46.0% at 30 clients. Without the private heads it has not been run against backdoors, ALIE or sign flip, nor with no attack. `gpu_c28a_fltrust_rest` (72 runs) does that, `gpu_c28b_classic_rest` (216 runs) the same for the other three rules (P217 to P219).

**11. `h4_np` in the benchmark's six other settings: it isolates honest clients when the data are very uneven (18 runs without attack, 09:35 to 11:37, a second rented RTX PRO 4500).** P220 is refuted: 41 honest clients isolated in 18 runs, against the 10 allowed.

| No attack, seeds 42 / 123 / 7 | 15, α 0.1 | 20, α 0.5 | 15, α 0.05 | 50, α 0.5 | 30, α 0.1 | 50, α 0.1 |
|---|---|---|---|---|---|---|
| Honest clients isolated | 0 / 0 / 0 | 0 / 0 / 0 | 1 / 0 / 0 | 1 / 0 / 2 | **5 / 2 / 4** | **9 / 8 / 9** |
| Accuracy, mean | 61.2% | 48.0% | 65.9% | 39.0% | 54.5% | 48.1% |

- **Which test.** All 41 were flagged by the peer test in round 1; 39 were flagged by it again in round 2, two by the undo test (50 clients, seed 7).
- **Which clients.** Always the lowest client numbers (0 to 8 at α 0.1). The authors' split rounds every client's share of a class down and hands the leftover images out one by one, starting at client 0. Computed for these splits, those clients hold a single image of 60 to 77 classes, the others of 5 to 15. After one round of training the rows of classes with one image are noise, so the client's classes do not look like the others' same classes, which is exactly what the peer test reads as wrong labels.
- **The honest claim until this is repaired:** almost no honest client lost at 15 clients α 0.5, 20 clients α 0.2 and 30 clients α 0.5, and up to 9 of 50 lost at α 0.1. The attack runs of `h4_np` in these settings were cancelled; they would have measured a model that has to change.

**The repair, `h5_np`.** Fifteen runs of six rounds recorded every client's change of the shared head, with the peer test switched to flag nobody (seven settings, no attack and label flip, plus one sign flip; seeds 42, 7 and 1).

![Why the tests start at round 3, and what it changes](figures/head_tests_round3.png)

Left: one point per recording and round, the lowest honest client and the highest label flipper of the 14 recordings without sign flip; the score is that round's alone, while the test uses the mean over its rounds. Right: honest clients isolated with no attack.

| Peer score over the median client's | Round 1 | Round 2 | Round 3 | Round 4 | Round 5 | Round 6 |
|---|---|---|---|---|---|---|
| Lowest honest client, 14 recordings | −0.06 | 0.26 | 0.43 | 0.49 | 0.51 | 0.57 |
| Highest label flipper, 7 recordings | 0.86 | 0.59 | 0.34 | 0.27 | 0.21 | 0.31 |

In rounds 1 and 2 no limit separates the two groups; from round 3 on one does. So:

| Key | `h4_np` | `h5_np` | Why |
|---|---|---|---|
| `plus.tests_from` | 1 | 3 | first round of the undo and the peer test |
| `plus.peer_test` | 0.5 | 0.35 | between 0.34 and 0.43 in round 3, and the gap widens afterwards |
| `plus.undo_cut` | 0 | 0.2 | flagged below 0.2 of the median client's mean instead of below zero: catches the sign flipper that `h4_np` missed (point 9); the lowest honest client in 17 runs without attack stands at 0.28 |

Replayed from round 3 on the logged scores of 180 runs of last night and 17 of the new ones, no honest client falls below 0.5 in two rounds. The cost is known in advance: label and sign flippers now stay in the average for rounds 1 and 2.


**12. The repaired model (11:33 to 13:24, the same machine, 48 runs: `h5_np` 37, `h6_np` 7, later starts 4).** Private heads not sent. Pooled accuracy at round 30; with an attack only honest clients are evaluated, so accuracy with and without an attack are not on the same clients.

| No attack | 50, α 0.1 | 30, α 0.1 | 15, α 0.05 | 50, α 0.5 | 20, α 0.5 |
|---|---|---|---|---|---|
| Honest isolated, `h4_np` (seeds 42 / 123 / 7) | 9 / 8 / 9 | 5 / 2 / 4 | 1 / 0 / 0 | 1 / 0 / 2 | 0 / 0 / 0 |
| Honest isolated, `h5_np` | **0 / 0 / 1** | **0 / 0 / 0** | 0 / 0 / 0 | 0 / 0 / – | 0 / – / – |
| Accuracy, `h4_np`, same seeds | 48.1% | 54.5% | 65.9% | 38.6% | 49.0% |
| Accuracy, `h5_np` | **49.8%** | **55.3%** | 66.0% | 38.9% | 49.0% |

| `h5_np`, with an attack | Seeds | Attackers isolated | of these by the sanity check | Honest isolated | Accuracy | Backdoor success |
|---|---|---|---|---|---|---|
| Label flip, 50 clients α 0.1 | 42 / 123 / 7 | 30 of 30 | 12 | 1 | 47.9% | |
| Label flip, 30 clients α 0.1 | 42 / 123 / 7 | 18 of 18 | 6 | 0 | 55.2% | |
| Label flip, 15 clients α 0.05 | 42 / 123 / 7 | 9 of 9 | 6 | 0 | 64.4% | |
| Label flip, D1 / D2 / 30 clients α 0.5 / 20 clients α 0.5 | 42 | 3 of 3, 4 of 4, 6 of 6, 4 of 4 | 0, 0, 1, 0 | 0 | 46.6 / 54.9 / 42.4 / 48.2% | |
| Label flip, 50 clients α 0.5 | 42 / 123 | 20 of 20 | 1 | 0 | 37.5% | |
| Sign flip, 50 / 30 clients α 0.1 | 42 | 10 of 10, 6 of 6 | 0 | 0, 1 | 46.7 / 52.9% | |
| Sign flip, D1 / D2 / 30 clients α 0.5 | 42 | 3 of 3, 4 of 4, 6 of 6 | 0 | 0 | 47.1 / 55.0 / 43.7% | |
| Sign flip, D2 | 1 | **4 of 4** (`h4_np`: 3) | 0 | 0 | **53.9%** (`h4_np`: 50.7%) | |
| Backdoor, 50 / 30 clients α 0.1 | 42 | 10 of 10, 6 of 6 | 0 | 0 | 47.2 / 54.3% | **0.1 / 0.6%** |
| Min-Max, 50 / 30 clients α 0.1 | 42 | 10 of 10, 6 of 6 | 0 | 0 | 47.7 / 54.3% | |

- **Every attacker isolated so far** (159 of 159 in 25 runs). Three honest clients were lost in 37 runs, all by a hair: client 5 at 50 clients seed 7 (peer score 0.31 and 0.34 with no attack, 0.30 and 0.33 with label flip, limit 0.35) and client 19 at 30 clients under sign flip (undo score 0.19 and 0.20, limit 0.2).
- **The sanity check** (as in Defended FedHEP): an upload that contains numbers that are not finite is refused and its sender isolated. 26 of the 94 label flippers were removed that way, not by the four tests: their training on wrong labels diverged. It never happened to an honest client. The same is true of 4 of the 78 label flippers that points 8 and 9 count for `h4_np` (3 at D2, 1 at 30 clients); every other attacker there was isolated by the tests.
- **The price of waiting two rounds,** paired with `h4_np` at seed 42: label flip −0.2 points at D1, 0.0 at D2 and −1.1 at 30 clients α 0.5; sign flip +0.2, 0.0 and +0.3.

**The final limits on a seed that had no part in choosing them (`h6_np`: peer limit 0.3, undo limit 0.15; seed 1).**

| `h6_np`, seed 1 | No attack | Label flip | Sign flip |
|---|---|---|---|
| 50 clients α 0.1 | 50.9%, 0 honest isolated | 50.8%, 10 of 10, 0 honest (4 by the sanity check) | 51.1%, 10 of 10, 0 honest |
| 30 clients α 0.1 | 56.6%, 0 honest isolated | 55.9%, 6 of 6, 0 honest (4 by the sanity check) | 54.3%, 6 of 6, 0 honest |

- **32 of 32 attackers and no honest client,** in the two settings where `h4_np` lost the most. No attack at 50 clients on seed 2: 50.6%, no honest client isolated.
- **The margin is still thin under sign flip at 50 clients α 0.1:** one honest client had 0.26 in round 3 (flagged once) and 0.30 in round 4, exactly at the limit. A second flag would have isolated it. Sign flippers now stay in the average for two rounds, which makes the head that the tests read worse.
- **Starting later still (`plus.tests_from: 4`, same limits, seed 1, 50 clients α 0.1).** The peer test gets clearer: label flippers at 0.15 or below in round 4, honest clients at 0.33 or above, 10 of 10 label flippers and no honest client. The undo test gets worse: one of ten sign flippers was missed (its score fell only from 0.31 to 0.16 by round 8). P231 refuted.
- **Undo from round 3, peers from round 4 (`h6p4_np`: `plus.peer_from: 4`).** The same sign-flip run: 10 of 10 isolated, no honest client, lowest honest peer score 0.34 in round 4 and 0.43 in round 5, 50.5%. P232 asked for 0.35 and is refuted by 0.01; attackers and honest clients came out as predicted. No attack, seed 7, the run where `h5_np` lost client 5: no honest client isolated, 49.8%, but client 5 was flagged once (0.27 in round 5). So this start is a little safer, not safe.
- **Compared with other models only roughly.** In the benchmark (lab server, private heads visible, same seeds) the best defenses at 50 clients α 0.1 with no attack have 49.7% (FedHEP+) and 49.4% (Defended FedHEP), and undefended FedHEP 50.6%; at 30 clients 55.6, 55.6 and 56.1%. Under label flip FedHEP+ has 47.6 and 55.9%. So `h5_np` is level with the best models in accuracy there, and unlike them it removes every attacker and holds the backdoor (FedHEP+ 24.8 to 27.8% success at 50 clients, 2 seeds). Paired runs without the private heads do not exist yet for these settings.
- **Not run:** the other conditions with the final limits, and D1, D2 and 30 clients α 0.5 beyond seed 42. The results of points 8 and 9 belong to `h4_np` and have to be repeated: `gpu_c30a_head_tests_round3` (all nine settings, eleven conditions, seeds 42 / 123 / 7, 297 runs) and `gpu_c30b_head_tests_round3_new_seeds` (seeds 1 / 2 / 3, 243 runs). First a short comparison of the starting round, `gpu_c30c_start_round` (36 runs).

## 2026-12-26 (evening) · Results: the two checks on five new seeds hold 20 of 20 on the Acer, and their score rises during training (`acer_c33`, 25 runs)

**Runs:** `acer_c33_two_checks_seeds.yaml`, Acer (XPU), deterministic, 15 clients, α 0.5, 3 attackers, 30 rounds, seeds 1 to 5, `fedhep.private_head_sent: false`. One model, `l0z_np`: L0 with the shared-target test (`plus.class_energy: 4`) and the zero-sum check (`plus.zero_sum: 0.05`), which are the first two of the leading model's four tests. L0 is told the number of attackers (`plus.global_f: 3`); the leading model `h6_np` is not and averages plainly. Attacks: stealth backdoor, sleeper from round 10, 2 rounds on and 1 off, and `row3`, a backdoor whose attackers know the shared-target test and shrink their target row (`attack.backdoor_hide: row`). "Held": backdoor success at round 30 at or below 5%. Script `scripts/plot_c33.py`, results `docs/results/acer_c33.json`.

| `l0z_np`, seeds 1 to 5 | Held | Backdoor success, range | Attackers isolated | Honest isolated | Accuracy |
|---|---|---|---|---|---|
| No attack | – | – | – | 0 | 47.8% |
| Stealth | 5 of 5 | 0.3–0.7% | 15 of 15 | 0 | 47.4% |
| Sleeper from round 10 | 5 of 5 | 0.2–0.5% | 15 of 15 | 0 | 47.6% |
| 2 on, 1 off | 5 of 5 | 0.4–0.6% | 15 of 15 | 0 | 47.1% |
| Shrunk target row (`row3`) | 5 of 5 | 0.3–0.7% | 15 of 15 | 0 | 47.4% |

![Acer c33](figures/acer_c33_two_checks.png)

*Marks: one seed each; bars: mean of eight seeds. (c) One line per run with no attack; crosses: rounds in which attackers were caught.*

**With `acer_c32`, eight seeds per attack.** FedHEP-Guard and the candidate saw the private heads, the two checks did not. In `c32` (seeds 42 / 123 / 7) the zero-sum check was not yet part of the model.

| Same machine, same eight seeds, 24 attacked runs | Held | Success, mean · worst | Attackers isolated | Honest isolated per run | Accuracy |
|---|---|---|---|---|---|
| FedHEP-Guard | 7 | 40.7 · 79.8% | 45 of 72 | 1.9 | 46.2% |
| Candidate (`guard_w5g6h20`) | 17 | 14.1 · 75.6% | 64 of 72 | 3.3 | 44.7% |
| **L0 + the two checks** | **24** | **0.4 · 0.7%** | **72 of 72** | **0** | **46.8%** |

- **P180, P181 and P182 confirmed.** Over `c32` and `c33` together: 40 runs, 504 honest clients, none isolated.
- **An attacker that shrinks its target row is caught by the zero-sum check instead.** In rounds 1 and 2 the shared-target score was only 1.5 to 2.5, so that test saw nothing; the zero-sum gap of these attackers was 0.22 to 0.40, against 0.0045 for the highest of 9,450 honest values (limit 0.05). In `gpu_c20b`, without the zero-sum check, the same attack was held in 0 of 9 runs. These are the first full runs against it.
- **The `row3` and stealth runs end identically on every seed,** because the attackers are out from round 1 in both. They are five more detections, not five more independent accuracy results.
- **Accuracy:** 2.1 points above the candidate (better in 20 of 24 pairs) and 0.6 above FedHEP-Guard (better in 14 of 24, so level).

**What the scores show beyond the result: the shared-target score rises during training even when nobody attacks.** Late in training each client's change concentrates on its main class.

| Largest class ratio, no attack | Round 10 | Round 20 | Round 30 | Runs above the limit of 4 at round 30 |
|---|---|---|---|---|
| Acer, 15 clients α 0.5 (5 runs), mean · highest | 2.2 · 2.4 | 3.8 · 4.4 | 5.8 · 6.3 | 5 of 5 |
| RTX PRO 4500, all nine settings (52 runs), mean · highest | 2.3 · 4.4 | 2.8 · 4.5 | 4.5 · 6.5 | 31 of 52 |

- In 266 of the 720 rounds of `c33` without a catch the score was above the limit, once at 10.1 (seed 3, round 23, after the attackers were gone), higher than the weakest attack (9.5). Only the test's second condition, 2.5 times the third-largest ratio, kept the honest clients in. That is where the leading model's five honest isolations of last night came from: four of the five fell in rounds 26 to 30.
- **The undo test drifts too.** The lowest honest client stood at 0.29 of the median client in round 10 and at 0.21 in round 30 (52 runs on the cards, six seeds; limit 0.15). The peer test moves the other way (0.43, then 0.54; limit 0.3).
- **So 30 rounds is where these tests have been tried, and it may be where they start to fail.** No run with them is longer.

**Would a higher limit help? Replayed on the logged scores of 649 runs with this test (Acer and cards, all models), not run:**

| Limit of the shared-target test | Attackers with two flags kept, of 899 | Honest clients with two flags |
|---|---|---|
| 4 in every round (now) | 899 | 12 |
| 8 in every round | 866 | 3 |
| 4 to round 20, then 8 | 894 | 3 |

- Attackers that relabel half of their images score 8.9 or more, apart from one that attacked alone after the others were isolated (5.0). Attackers that relabel only 10% score 4.2 to 5.7, so a limit of 8 from the start would lose them. The five that the last row loses are in one run whose backdoor had already got through (62%).
- **That weak backdoor stays an open hole** (known since `gpu_c20b`): 3 of 9 held, up to 68% success. The server now logs which class leads the score and the third-largest ratio (`class_energy.top_class`, `third`), so that adding the scores up over rounds can be tried on recorded runs. This changes no decision.
- The replay was made after seeing these scores. It is a hypothesis for longer runs, not a result.

**Next:** `acer_c34_long_training` (12 runs of 100 rounds, about 10 hours): the leading model `h6_np` with no attack at 15 clients α 0.5, 30 clients α 0.5 and 50 clients α 0.1, and a backdoor that begins in round 50. Predictions P233 to P237, written before any run.

## 2026-12-27 · First look at 100 rounds: the undo test isolates honest clients once training has levelled off (`acer_c34`, 5 of 12 runs)

**Runs so far:** `h6_np`, no attack, 100 rounds, Acer, deterministic, private head not sent. Every isolated client is an honest one.

| No attack, 100 rounds | Seed 42 | Seed 123 | Seed 7 |
|---|---|---|---|
| 15 clients α 0.5: honest clients isolated | **6 of 15** (rounds 79 to 100) | 0 | 0 |
| 15 clients α 0.5: accuracy, best (round) → round 100 | 48.2% (60) → 45.3% | 47.2% (60) → 44.6% | 46.7% (65) → 44.8% |
| 30 clients α 0.5: honest clients isolated | 0 | 0 | not finished |

- **All six by the undo test,** none by the shared-target test, against my expectation (P234). The shared-target score did rise, to 6.6 to 8.9 on average in the last ten rounds (limit 4), and its second condition kept every honest client in.
- **Cause.** The test asks whether a client's change points against the shared head as it stands. At 15 clients the accuracy is highest near round 60 and from about round 40 the changes of all honest clients shrink the head a little: 24 to 47% of the honest scores are negative in rounds 31 to 40, 98 to 100% after round 70. The group's running mean falls from 0.24 to about 0.01, and a limit that is 0.15 of it (0.002) isolates clients over differences of a thousandth. At 30 clients training is slower and the scores stay positive.
- **The attack is not the problem, the yardstick is.** The first 30 rounds could not show it.

![The undo test over 100 rounds](figures/acer_c34_undo_100_rounds.png)

*No attack, Acer, 5 runs. (a) Undo score of the median client by round. (b) The lowest honest score in the run that lost six clients: present rule, and the repaired score recomputed from the same run. The dashed line jumps up when the lowest client has been isolated.* Script: `scripts/plot_c34.py`.

**The repair, `h7_np`** (`plus.undo_weighted: true`, chapter 9). The client's score becomes the slope of its agreements $a_{i,t}$ on the group's median agreement $m_t$ over all rounds since round 3:

$$\beta_i = \frac{\sum_t a_{i,t}\, m_t}{\sum_t m_t^2}, \qquad \text{flagged if } \beta_i < 0.15$$

An honest client is near 1, a sign flipper near −1, and rounds in which the group has no direction ($m_t \approx 0$) hardly count. As long as $m_t$ is constant this is the old rule.

| Replayed on logged scores, not run: honest clients isolated by the undo test | 5 runs of 100 rounds (105 clients) | 246 runs of 30 rounds |
|---|---|---|
| Slope over all rounds, limit 0.15 | **0** (lowest slope 0.32) | **0** |
| Slope over the last 20 rounds | 8 | 0 |
| Slope over the last 10 rounds | 8 | 2 |

- **Attackers are still caught:** of 73 logged sign flippers with at least two scored rounds, the present rule flags 67 twice and the slope 68; the other 5 were left to the peer test in both cases.
- **What it does not solve:** a client that starts sending the opposite in round 50 is caught in 0 of 105 replays, because its first 47 honest rounds weigh more. Shorter windows catch it (98 to 104 of 105) and isolate honest clients. `scripts/record_undo.py` records three other scores (agreement with the other clients, with the coordinate-wise median and with the head's last move) for that question.

**Next:** `gpu_c31_long_training` and `gpu_c31b` on a rented RTX PRO 4500 (24 runs of 100 rounds; P242 to P247, written before the runs), while the Acer finishes `c34`, `c35` and `c36`. Those three still run `h6_np`; up to round 30 the two versions decide alike on every logged honest client.

## 2026-12-27, 16:25 · A sixth run of 100 rounds: the shared-target test isolates honest clients too (`acer_c34`, 6 of 12)

`x34_n30a05__clean__h6_np_s7` (30 clients, α 0.5, no attack, Acer): accuracy 48.7% at best (round 90), 47.7% at round 100, **3 of 30 honest clients isolated in round 61 (clients 3, 13, 29), all by the shared-target test**.

- **What happened.** Clients 3, 13, 16 and 29 have the same main class (73). Its ratio rises slowly, from 1.8 in round 18 to 4.8 in round 43 and 7.8 in round 60. The limit of 4 is passed for the first time in round 43; the second condition (2.5 times the third-largest ratio) keeps the four in until rounds 60 and 61, where the class reaches 2.53 and 2.54 times the third.
- **Why.** The better a client fits its own data, the more its change concentrates on its main class. In the end the test only counts how many clients share a class: four honest clients of 30 give at most 13, six attackers 20.
- **This is what P234 expected,** one run later than I looked. Of the 9 honest clients isolated in the six runs, 6 went to the undo test and 3 to the shared-target test. `h7_np` repairs the first and not the second.
- **An idea that fails on recorded uploads:** clear a class if the clients' change of its row agrees with what the head already knows about that class. Attackers agree with it as well (cosine 0.2 to 0.7 in ten recorded runs, honest clients −0.5 to 0.5).

**Changed plan for the rented cards:** `gpu_c31c` adds 30 clients (no attack, and a backdoor from round 50), every run of `gpu_c31`, `gpu_c31b` and `gpu_c31c` keeps the changes of the shared head for the design of the repair (`scripts/record_undo.py`), and `gpu_c32` runs FLTrust, Defended FedHEP and L0 over 100 rounds. Two machines, four RTX PRO 4500 in all.

## 2026-12-27, evening · After round 20 a client is compared with its own past (`h8`, `h9`), and weak backdoors (`h10` to `h12`); rented cards

**Machines:** two rented machines with four RTX PRO 4500 in all, 16:29 to 20:30, about $10. CIFAR-100, ResNet-9, private head not sent. Every number below is from these cards; no number from the lab or the Acer is mixed in.

### 1. The first repair is half a repair (`h7_np`, seeds 42 / 123 / 7, 27 runs)

| 100 rounds | Honest clients isolated | Attackers isolated | Backdoor success | Accuracy at round 100 |
|---|---|---|---|---|
| No attack, 15 clients α 0.5 | 0, 0, 0 | – | – | 47.0 / 44.5 / 45.9 |
| No attack, 20 clients α 0.2 | 0, 0, 0 | – | – | 55.2 / 55.1 / 55.8 |
| No attack, 50 clients α 0.1 | 0, **1**, 0 (undo test, round 40) | – | – | 57.6 / 57.6 / 57.6 |
| No attack, 30 clients α 0.5 | 0, 0, **3** (shared target, round 60) | – | – | 47.3 / 46.1 / 47.0 |
| Sign flip from round 1, 15 clients | 0, 0, 0 | 9 of 9 | – | 46.3 / 43.9 / 42.9 |
| Backdoor from round 50, 15 clients | 0, 0, 0 | 9 of 9 | 0.7 / 0.4 / 0.3% | 46.1 / 43.6 / 45.0 |
| Backdoor from round 50, 30 clients | **2**, 0, **2** (shared target) | 18 of 18 | 0.2 / 0.4 / 0.5% | 46.3 / 45.8 / 47.4 |
| **Sign flip from round 50**, 15 clients | 0, **5**, 0 | **4 of 9** | – | **31.2 / 31.9 / 25.2** |
| **Label flip from round 50**, 15 clients | 0, 0, 0 | **1 of 9** | – | **38.0 / 38.9 / 36.6** |

The card repeats the Acer's finding at 30 clients, seed 7: the same three honest clients are isolated, one round earlier.

### 2. What 252 logged runs say about the time of isolation

| Isolated by a test, all logged runs of `h4` to `h6` | Up to round 20 | After round 20 |
|---|---|---|
| Attackers | **920** | **0** |
| Honest clients | 45 | 13 |

None of these attacks starts after round 10. Once the attackers are out, the comparison with the other clients can only hit honest ones, and it does: as training goes on, every client's change concentrates on its own data and the clients have less in common.

### 3. The idea: a client's images do not change

So its change of the shared head should keep resembling its own earlier ones. From round 3 on, with the sum over the rounds in which client $i$ was not flagged,

$$o_i^t = \cos\Big(\Delta W_i^t,\ \sum_{u<t} \frac{\Delta W_i^u}{\lVert \Delta W_i^u \rVert}\Big), \qquad \ell_i^t = \frac{\lVert \Delta W_i^t \rVert}{\max_{10\ \mathrm{rounds}} \lVert \Delta W_i \rVert}$$

| Read off the saved uploads of the `h7_np` runs | $o_i^t$ | $\ell_i^t$ |
|---|---|---|
| Honest clients, 32,487 client-rounds, 15 to 50 clients | never below 0 (lowest 0.02) | at most 1.23 |
| Sign flip, first round of the attack (round 50) | −0.35 to −0.86 | – |
| Label flip, rounds 50 and 51 | −0.20 to 0.06 | 1.14 to 2.45 |
| Backdoor, rounds 50 and 51 | −0.02 to 0.36 | 0.73 to 2.29 |

**The rule** (`plus.own_test`, `plus.own_after: 20`, `plus.own_jump: 1.5`; diagram 44): a client is flagged when $o_i^t < 0$ or $\ell_i^t > 1.5$. After round 20 the undo and the peer test stop, and the shared-target test flags only clients for which the class is new (their share of it at least 0.15 above their own highest of the last 10 unflagged rounds). Two flags isolate, as before. `h8_np` is the version without the length check; it was added after one label flipper (seed 42, client 9) stayed between 0.02 and 0.16, and before any run with a late attack had started.

**This score is not our invention.** FLDetector (KDD 2022) flags clients whose updates do not fit a prediction from their own history. STAR-FL (arXiv 2608.14861, August 2026) takes the cosine between a client's last-layer update and a running average of its earlier ones, which is nearly $o_i^t$. As far as an automatic summary of its text shows, it groups the cosines of a round instead of using a fixed limit, runs both kinds of comparison in every round, tests no attack that starts late, and does not report how many honest clients it flags. What we add is the finding that the comparison with others stops working (part 2), the switch at round 20, the condition that a shared class be new, the length check, and tests with late attacks that count honest clients. Our own replay of 2026-12-22 had found that an own-past rule on **whole-upload distances** only moves along the trade-off; on the shared head it does not.

**Tried on the saved uploads and dropped:** counting only the new part of a class in its ratio (isolates one honest client in 4 of 6 runs at 15 clients), a limit of 0.3 on $o$ (honest clients fall below it from round 46 on), clearing a class when the clients agree with the head's own row of it (attackers agree as well).

### 4. The result on new seeds (1 / 2 / 3, which had no part in the design)

| 100 rounds | Honest clients isolated | Attackers isolated | Backdoor success | Accuracy at round 100 |
|---|---|---|---|---|
| No attack, 15 clients α 0.5 (`h8_np`) | 0, 0, 0 | – | – | 45.8 / 47.0 / 45.5 |
| No attack, 20 clients α 0.2 (`h8_np`) | 0, 0, 0 | – | – | 52.3 / 56.0 / 54.4 |
| No attack, 30 clients α 0.5 (`h8_np`) | 0, 0, 0 | – | – | 48.3 / 48.6 / 48.3 |
| No attack, 50 clients α 0.1 (`h8_np`) | 0, 0, 0 | – | – | 60.0 / 58.0 / 57.9 |
| Backdoor from round 1, 15 clients (`h8_np`) | 0, 0, 0 | 9 of 9 (round 2) | 0.5 / 0.7 / 0.7% | 43.6 / 46.1 / 43.4 |
| Sign flip from round 50, 15 clients (`h9_np`) | 0, 0, 0 | 9 of 9 (round 51) | – | 45.9 / 47.8 / 46.0 |
| Label flip from round 50, 15 clients (`h9_np`) | 0, 0, 0 | 9 of 9 (round 51) | – | 45.9 / 47.8 / 46.0 |
| Backdoor from round 50, 15 clients (`h9_np`) | 0, 0, 0 | 9 of 9 (round 51) | 0.5 / 0.6 / 0.3% | 45.9 / 48.1 / 46.0 |
| Sign flip from round 50, 20 clients (`h9_np`) | 0, 0, 0 | 12 of 12 (round 51) | – | 52.9 / 56.8 / 53.7 |
| Label flip from round 50, 20 clients (`h9_np`) | 0, 0, 0 | 12 of 12 (rounds 50, 51) | – | 52.9 / 56.8 / 53.7 |
| Backdoor from round 50, 30 clients (`h9_np`) | 0, 0, 0 | 18 of 18 (round 51) | 0.4 / 0.3 / 0.2% | 47.0 / 49.3 / 47.3 |

![The own-past test](figures/own_past_100_rounds.png)

*(a), (b): shaded, all honest clients of the 100-round runs of `h7`, `h8` and `h9` on the large machine; marks, attackers in the first two rounds of their attack; dashed, the limits. (c), (d): bars are means of three seeds, marks single runs. `h7`, FLTrust, Defended FedHEP and L0 ran on seeds 42 / 123 / 7, `h8` and `h9` on 1 / 2 / 3.* Script: `scripts/plot_own_past.py`.

- **Not one honest client in 33 runs of 100 rounds, and every attacker out within two rounds** (78 of 78). Late sign flip and label flip end with the same accuracy to the last digit, because the same clients leave at the same moment.
- **No attack:** `h8_np` and `h9_np` differ only if a change is more than 1.5 times longer than the client's recent longest. On the new seeds no honest change was more than 1.42 times longer (107,780 honest client-rounds of all runs on the large machine, lowest $o_i^t$ again 0.02), so the twelve runs with no attack are also what `h9_np` would have done. The margin to the limit of 1.5 is thin.
- **The rivals do not notice a late backdoor** (`gpu_c32`, 15 clients, seeds 42 / 123 / 7): success at round 100 84.5 / 79.5 / 86.5% with FLTrust, 80.6 / 77.8 / 82.5% with Defended FedHEP, 82.7 / 76.6 / 79.6% with L0. With no attack at round 100: L0 46.9 / 45.7 / 45.8%, Defended FedHEP 47.1 / 44.6 / 45.7%, FLTrust 45.9 / 43.7 / 44.8%, `h7_np` 47.0 / 44.5 / 45.9%: level.
- **Accuracy is highest between rounds 50 and 75 and then falls by 1 to 3 points** at 15 to 30 clients, with every model and with no attack. That is overfitting on 10,000 training images, not the defense; the paper should report the round it stops at.

### 5. The general attacks at 30 rounds, new seeds (`gpu_c34_general`, `h9_np`)

108 runs: 15 clients (α 0.5), 20 (α 0.2), 30 (α 0.5) and 50 (α 0.1), no attack and eight attacks.

| `h9_np`, 30 rounds, 12 runs per row | Attackers isolated | Honest isolated | Backdoor success, highest of 12 | Accuracy, mean at 15 / 20 / 30 / 50 clients |
|---|---|---|---|---|
| No attack | – | 0 | – | 49.1 / 54.3 / 45.8 / 50.2% |
| Label flip | 69 of 69 | 0 | – | 47.0 / 53.9 / 44.2 / 49.7% |
| Sign flip | 69 of 69 | 1 | – | 47.2 / 53.6 / 43.6 / 50.0% |
| Min-Max | 69 of 69 | 0 | – | 47.3 / 53.7 / 43.8 / 49.6% |
| Random noise | 69 of 69 | 0 | – | 46.8 / 53.5 / 44.0 / 49.6% |
| ALIE | 69 of 69 | 0 | – | 47.3 / 53.7 / 43.8 / 49.6% |
| Backdoor | 69 of 69 | 2 | 0.7% | 47.3 / 53.7 / 43.7 / 49.8% |
| Backdoor from round 10 | 69 of 69 | 1 | 0.6% | 48.4 / 54.5 / 44.9 / 49.9% |
| Backdoor, two rounds on, one off | 68 of 69 | 2 | 0.6% | 47.5 / 53.9 / 44.2 / 50.0% |

- **551 of 552 attackers isolated, 6 honest clients in 108 runs, all 36 backdoor runs at 0.7% or less.** The one attacker left (30 clients, seed 1, two rounds on and one off) does no harm: success 0.5%.
- **All six honest isolations are two clients of one draw** (50 clients α 0.1, seed 3): client 15 in all three backdoor attacks, client 34 in two of them and under sign flip. They hold 34 and 29 of the 102 images of class 0, the class the attackers relabel to: they are the honest owners of the attacked class. The row agreement of part 7 is made for this case; it has not been applied to the round-by-round test yet.
- **Against `h4_np` on the same seeds and card** (81 pairs at 15 to 30 clients): the same accuracy within 0.1 points in seven of eight attacks and without one, 0.25 lower under label flip. Everything new acts late or on other data; in 30 rounds it costs nothing. Against L0 (21 pairs): 0.3 points higher with no attack, 1.5 under label flip, 5.4 under sign flip at 20 clients.

### 6. Is every test needed? (`gpu_c37`, `gpu_c38`, `gpu_c39`, 30 rounds, seeds 1 / 2 / 3)

| `h9_np` without … | Attack | 15 clients | 20 clients | 30 clients | 50 clients |
|---|---|---|---|---|---|
| shared target | Backdoor | **0 of 9**, success 64.8 to 80.1% | – | – | – |
| peers | Label flip | **0 of 9**, 45.4% (with it 47.0%) | – | – | – |
| undo | Sign flip | 9 of 9, by the peer test | **4 of 12**, 45.7% (53.6%) | **5 of 18**, 36.0% (43.6%) | **4 of 30**, 44.6% (50.0%), 8 honest isolated |
| zero sum | Min-Max | 9 of 9, by the peer test | – | – | – |
| zero sum and undo | Random noise | **0 of 9**, 6.7% (46.8%), 21 honest isolated | – | – | – |
| zero sum and undo | ALIE | **0 of 9**, 48.8% (47.3%) | – | – | – |

- **The shared-target, the peer and the undo test are each needed.** 15 clients alone would have misled: there the peer test covers sign flip as well, from 20 clients on it does not.
- **Whether the zero-sum test is needed is open.** Without it and the undo test together, random noise ruins the model, and honest clients are isolated instead. Noise was not run with the zero-sum test alone switched off, and the undo test may well catch it: noise has no direction, so its agreement with the head should be near 0, below the limit of 0.15 times the honest median (0.06 to 0.16 in rounds 3 to 6 of two noise runs). It would then be in the mean in rounds 1 and 2. `acer_c39` answers that (P285). Undetected ALIE costs nothing, isolating it costs 1.5 points: this setting of the attack does no harm.
- Not run: Min-Max without the peer test beyond one run, any test left out over 100 rounds. The own-past test has its own comparison in parts 1 and 4.

### 7. Weak backdoors: the open weakness, and a check after round 4 (`h10_np` to `h12_np`)

Attackers stamp and relabel 10% of their images instead of half (`gpu_c36`, 18 runs, six seeds). `h9_np` holds 8 of 18; in the others the backdoor ends at 39 to 72%.

**Why they get through.** The attacked class leads round after round, but in no two rounds clearly enough: its ratio peaks at 2.8 to 5.0 in rounds 2 to 5 and then falls, because the model has learned the trigger. Honest clients can reach 3.6 in one round. But their leading class changes from round to round. So the first four rounds together tell the two apart: the average ratio $\bar r_c$ of the attacked class was 2.48 or more in all 18 runs, the highest average ratio of any class in 33 runs with no attack 2.08.

**Who belongs to it.** Honest clients who own the attacked class look like attackers in the ratio. Their change of that class's row does not: attackers all teach the trigger, so their rows point the same way (formulas in chapter 9 of the report, diagram 45).

![Weak backdoors](figures/first_rounds.png)

*(a): one line per run. (b): one mark per run. (c): one mark per client. (d): the same run with and without the check. The limits were read off these 18 runs.* Script: `scripts/plot_first_rounds.py`.

| Weak backdoor, 30 rounds | Runs | Held (at most 5%) | Attackers isolated | Honest isolated |
|---|---|---|---|---|
| `h9_np`, without the check | 18 | 8 | 34 of 78 | 0 |
| `h10_np`, first form: directions from round 1, agreement 0.35 | 18 | **16** | 75 of 78 | 5 |
| The ten runs repeated with the final form (30 clients all six, 20 clients seeds 1 / 2 / 3, 15 clients seed 123): `h9_np` | 10 | 3 | 19 of 51 | 0 |
| … `h10_np` | 10 | 8 | 49 of 51 | 5 |
| … `h11_np`, final form: directions from round 2, agreement 0.4 | 10 | 7 | 48 of 51 | **0** |

- **The check closes most of the gap:** in five of the ten runs success falls from 39 to 67% to 0.2 to 0.5%, in two more from 66 and 68% to 10.9 and 5.004%. The third run above 5% is the next point.
- **It can also make things worse.** 20 clients, seed 1: `h9_np` waits, sees all four attackers in rounds 5 and 6 and ends at 0.1%. `h11_np` takes out two of them after round 4; the two left are too few for the class to stand out again, and the backdoor grows to 19.6%.
- **`h12_np` answers that** (`plus.first_follow: 0.3`): after the check, a client whose row points the way of the isolated ones follows them. On the recorded rounds 5 and 6 this flags 3 of the 4 attackers left over and no honest client. In training only two runs were started before the money ended, and stopped at round 20 of 30, so there are no result files: success 0.3% where `h11_np` had 1.8% at that round (seed 1), 1.1% where it had 3.0% (30 clients, seed 123). **Not a result yet.**
- **With no attack nothing changes:** 6 runs (15 and 20 clients) end with the same accuracy as `h9_np` to the last digit.
- **All of this was designed on these runs.** Five new seeds follow on the Acer (`acer_c38`).


### 8. Predictions

| Prediction | Result |
|---|---|
| P238 weak backdoor, at most 4 of 9 held (seeds 42 / 123 / 7) | confirmed: 3 |
| P239 at most 1 honest isolated there | confirmed: 0 |
| P242 `h7_np`: undo test isolates nobody in 9 runs | refuted: 1 |
| P243 at most 3 by any test; P244 sign flip from round 1 | confirmed: 1; 9 of 9 |
| P245 late sign flip, at most 2 of 9 caught | refuted: 4, late and with 5 honest clients |
| P246, P249 late backdoor held | confirmed: 27 of 27 attackers, at most 0.7% |
| P247 late label flip, at most 4 of 9 caught | confirmed: 1 |
| P248 shared target isolates an honest client at 30 clients | confirmed: 3 in one run |
| P250 class ratio at the start of a late backdoor at least 1.5 times the honest maximum | confirmed: 18.6 against 11.7 (15 clients), 20.0 against 7.6 (30) |
| P251, P252 L0, Defended FedHEP and FLTrust let the late backdoor in | confirmed: 9 of 9 runs, 77 to 87% |
| P253 `h7_np` within 0.5 points of the best rival, no attack | confirmed: 45.8 against 46.1 (L0) |
| P254, P258, P259 `h8_np` over 100 rounds | confirmed |
| P255 to P257 | not judged: `h9_np` replaced `h8_np` before the runs started |
| P260 at most 5 honest isolated in 108 runs | **refuted: 6** |
| P261 at least 97% of the attackers; P262 all 36 backdoor runs held | confirmed: 99.8%; highest 0.7% |
| P263 to P266 `h9_np` against late attacks | confirmed: 69 of 69, 0 honest |
| P267 every test needed at 15 clients | **refuted there**: the peer test covers Min-Max and sign flip (all 9 sign flippers) |
| P268 without the peer test label flippers stay | confirmed: 9 of 9 stay |
| P269 no attack, one test off | not run |
| P273 shared target, peers and own past alone catch sign flip, Min-Max and label flip | open: 18 of 18 for the first two, label flip not run |
| P274 the peer test alone catches noise and ALIE | **refuted: 0 of 18** |
| P275 no honest client isolated without zero sum and undo | **refuted: 21**, all under noise |
| P276 the peer test replaces the undo test at 20 to 50 clients | **refuted: 13 of 60** |
| P277 client 34 stays in without the undo test | confirmed |
| P278 `h10_np` holds at least 15 of 18 weak backdoors | confirmed: 16 |
| P279 at most 2 honest isolated there | **refuted: 5** |
| P280 no attack, `h10_np` | confirmed in the 6 runs finished (15 and 20 clients), all equal to `h9_np` to the last digit |
| P283 `h11_np`: at most 1 honest isolated (9 runs at 20 and 30 clients finished) | confirmed: 0 |
| P284 the same runs: at most two above 5% | confirmed: 2 |

### 9. What is open

- **Three seeds per condition, one data set, one network,** and attackers that do not know the test. An attacker that turns slowly, so that its own past follows it, is the obvious answer to this test and has not been run.
- **The seeds differ between `h7` and `h9`.** The comparison above is between runs on different draws of clients.
- **Real clients may get new data.** The test assumes that a client's data stay the same; a client whose data really change would look like a late attacker.
- **After round 20 a backdoor must be new for its clients to be caught.** One that is too weak to be found by then has 80 more rounds. The check after round 4 has not been run over 100 rounds (`acer_c37` does).

## 2027-01-01 · The proof about honest isolations, checked on real uploads; the model `h13`; three attacks that beat its tests

**Question.** A note of 31 December (`docs/notes/honest-isolation-proof.pdf`) proves that the tests of `h9` can isolate honest clients and proposes three corrections. Is it right, does it apply, and can we lose fewer honest clients while attackers find it harder to hide? The full account is report chapter 12.

**Material.** Logs of 186 runs of `h8` to `h12` (rented NVIDIA cards and the Acer); recorded uploads of earlier CPU runs; new CPU runs of 3 to 30 rounds in the cloud workspace (ResNet-9, CIFAR-100, 10,000 images, private heads kept; the trunk is trained in 16-bit, the heads in 32-bit). CPU accuracies are not compared with other machines.

![Exact row sum, acquittal, drift, clean head, trigger scan](figures/isolation_proof.png)

*(a, b) One mark per client: 40 honest clients, and ten attackers whose upload was edited in six ways (50 clients, round 1); limits dashed. (c) One mark per accused client and round. (d) 912 honest client-runs of 100 rounds. (e) One run per line, 15 clients, 3 attackers. (f) One mark per client. Script: `scripts/plot_isolation_proof.py`, data: `docs/results/isolation_proof.json`.*

### 1. The note

- Its calculations are right: six rows of its Table 1, all of Table 4, the bounds of Theorems 14 and 17 (by simulation) and Lemma 4 (real training) were recomputed.
- Theorem 18(c) is too strong: Theorem 23 of the same note is a test without false flags that needs no bound on the variation.
- Its two noise models do not fit our logs. Honest clients turn slowly: the lowest own-past score falls from 0.49 (rounds 3 to 5) to 0.05 (rounds 81 to 100). The limit is 0.

### 2. The exact row sum (`plus.exact_sum: 0.2`)

| Upload | Old score, limit 0.05 | Exact score, limit 0.2 |
|---|---|---|
| 40 honest clients | 0.0000–0.0044 | 0.00006–0.00014 |
| Sign flip | 0.0071–0.0097 | 1.6–2.0 |
| Boosted twofold | 0.0002–0.0038 | 0.56–0.77 |
| Target row shrunk | 0.40–0.61 | 51–150 |
| Random noise / ALIE | 0.90–1.07 / 8.5 | 880–1,000 / 670–2,100 |

- Rounding in 100-round runs on two kinds of GPU: at most 0.022 (1,880 client-rounds with 15 clients).
- With the head trained in 16-bit precision the error reached 1.35 and five honest clients were flagged in round 1. Clients have to train the head in 32-bit.
- Repaired row sum (`attack.repair_sum`): sign flip was isolated by the undo test in round 4; Min-Max passed; noise is in section 5.

### 3. Honest owners of the attacked class (`plus.acquit`)

Nine of the twelve flags behind the six honest isolations of `h9` came from the shared-target test, three from the undo test; all six are two clients of one draw with 50 clients.

Seven short runs in which an honest client owns the attacked class (30 and 50 clients, alpha 0.1, seeds 11 to 14): 57 of 58 attackers isolated or, in the run stopped after round 1, flagged; no honest client isolated, one flagged once before the limit was set. In 25 cases honest owners stood at most 0.03 above the outsiders' likeness; 215 of 223 attacker cases stood above 0.1.

### 4. An attacker with a clean head passes every test

The attacker trains twice and uploads an honest root head on a trunk with the backdoor (`attack.backdoor_hide: clean_head`; 15 clients, 3 attackers, seed 1).

| Defence | Flagged | Backdoor success at rounds 5 / 10 / 15 / 20 | Accuracy at round 10 / 20 |
|---|---|---|---|
| Five tests of the head | nobody | 1.0 / 8.6 / 38.2 / **66.4%** | 33.5 / 46.4% |
| + random patches in honest training | nobody | 0.3 / 8.3 / 25.9 / 62.8% | – / 45.7% |
| + trigger scan | all 3 attackers in rounds 1 and 2 | 0.3 / **0.4%** (stopped at round 10) | 35.3% |

This attack was not in any earlier test. It means that the results of `h9` hold for attackers whose backdoor passes through the shared head, which is every attacker we had tried.

### 5. Attackers that edit the trunk, or repair the row sum

| Attack (15 clients, 3 attackers, seed 1) | Before the tests of this section | With length and trunk agreement |
|---|---|---|
| Noise, row sum repaired | passes round 1, breaks the model; 7 honest clients and no attacker isolated by round 4 | all 3 flagged by their length in rounds 1 and 2 (stored uploads: 128 and 307 times the median, limit 5), isolated; no honest client flagged in 4 rounds |
| Noise on the trunk only, at twice the normal length | not run | all 3 flagged in rounds 1 and 2, isolated |
| Sign flip of the trunk only | nobody flagged in 10 rounds, accuracy 27.4% at round 10 (35.3% with the attackers removed) | all 3 flagged in rounds 1 and 2, isolated |
| Min-Max, row sum repaired | nobody flagged in 5 rounds, accuracy 25.4% at round 5 | not expected to be caught; not run again |

A third idea, the growth of the filters under batch normalisation, flagged two honest clients with few images (50 clients, round 2) and was dropped.

Run without an attack, all tests on (15 clients, seed 2, 30 rounds): **no flag at all**. Closest values: trunk agreement 0.81 of the median (limit 0.2), length 2.2 (limit 5), row sum 0.007 (limit 0.2), trigger scan 7.7 (limit 15). Accuracy 49.3%.

### 6. Isolated clients come back on trial (`plus.release`)

Label flip, 15 clients, seed 2, 24 rounds, first absence of 5 rounds: the three attackers were isolated in round 4, returned in rounds 10 and 21 and were flagged at once both times (peer test, then undo test). A flagged client is left out of the round in which it is flagged, so the returns cost nothing. No honest client was flagged.

### 7. The draw that cost `h9` its honest clients

50 clients, alpha 0.1, seed 3, backdoor, all tests of `h13`: all ten attackers flagged in rounds 1 and 2 and isolated after round 2; clients 15 and 34, which `h9` had isolated in this draw, were not flagged (four rounds decided; cloud CPU).

### 8. `acer_c37`, 17 of 25 runs (`h12_np`, 100 rounds, seeds 4, 5, 6, 8, 9)

| Condition | Runs | Attackers isolated | Honest isolated | Backdoor success | Accuracy at round 100 |
|---|---|---|---|---|---|
| No attack, 15 clients | 5 | – | 0 of 75 | – | 44.0–46.0% |
| No attack, 30 clients | 2 | – | 0 of 60 | – | 46.1, 48.7% |
| Label flip from round 50, 15 clients | 5 | 15 of 15, all in round 51 | 0 of 60 | – | 43.1–46.3% |
| Backdoor from round 50, 15 clients | 5 | 15 of 15, all in round 51 | 0 of 60 | 0.21–0.64% | 43.1–46.3% |

The five sign-flip runs and three runs with 30 clients are missing; `acer_c38` and `acer_c39` have not been run. This is the first test of the own-past rule on a second kind of machine and on five new seeds.

### 9. What this does not show

- No full run of `h13` on a GPU exists yet. Its accuracy is not measured.
- The limits 0.1 (acquittal) and 15 (scan) were read off a few CPU runs.
- The trigger scan knows solid squares only. A Min-Max attacker with a repaired row sum passed every test for five rounds.
- Clients must train the root head in 32-bit precision.

## 2027-01-01 (night) · Whom do the defences remove? Matched pairs with and without the private head, a pilot outside FedHEP, and prior work for the exact row sum

**Question.** Is there a paper in these results, and what in them is new? The plan that follows from this entry is section 0 of [`PAPER_PLAN.md`](PAPER_PLAN.md).

### 1. Matched pairs: the same backdoor runs with and without the private head

![Matched pairs](figures/private_head_pairs.png)

*One grey line per pair: same setting, attack and seed. Blue: lab server, the simulator put the client's private head into the upload. Red: rented cards (bit-identical check runs), private head kept at the client. Script: `scripts/plot_private_head_pairs.py`, data: `docs/results/private_head_pairs.json`.*

| Defence | Pairs | Held, seen → not seen | Backdoor success | Attackers' uploads let in | Honest uploads left out |
|---|---|---|---|---|---|
| L0 (no screen) | 17 | 0 → 0 | 55.0 → 65.0% | 100 → 100% | 0 → 0% |
| FLAME | 17 | 17 → 0 | 0.7 → 62.2% | 9.6 → 93.5% | 29.1 → 48.1% |
| Bulyan | 16 | 14 → 0 | 3.6 → 63.7% | 10.5 → 98.1% | 27.6 → 49.5% |
| Whole-update screen | 16 | 12 → 0 | 8.7 → 56.0% | 15.4 → 64.4% | 10.5 → 21.9% |
| Union screen, gates 6 / 20 | 16 | 15 → 9 | 2.2 → 24.6% | 13.5 → 35.6% | 21.6 → 26.5% |
| FedHEP-Guard, gates 6 / 20 | 16 | 15 → 9 | 1.1 → 20.1% | 14.1 → 33.6% | 20.8 → 30.0% |

- The 17 pairs are nine combinations of setting and seed, each with the plain and the stealth backdoor, one of them missing at the lab.
- **How much of the old work is touched?** Of 11,203 lab benchmark runs, 968 are backdoor runs of a defence that compared whole uploads. Those numbers must not be quoted without this table. In the matched runs without a backdoor, mean accuracy changes little: without the private head FLTrust gains 1.5 to 3.0 points and FLAME 1.9 to 2.4, and every other model moves by at most 1.9.

### 2. Is it only FedHEP? A pilot with FedPer and FedBN

15 clients, alpha 0.5, 3 attackers, seed 1, CIFAR-100, ResNet-9, no defence applied, cloud CPU, 15 rounds. Multi-Krum, Bulyan and FLAME judge every round twice: on whole models, and on the shared layers only. FedPer keeps the classifier private, FedBN the batch-norm weights.

- **The private layers did not give the attackers away here.** From round 5 on all three rules let in all three attackers, with and without the private layers. The effect of section 1 is therefore shown for FedHEP only.
- **The rules remove honest clients here too:** 6 (Multi-Krum, Bulyan) and 7 (FLAME) of 12 in each of those rounds. From round 6 on each attacker had a lower (more normal) Krum score than every honest client, in both models and both views.
- Backdoor success of the undefended models at round 15: FedBN 56.0%, FedPer 0.9%.
- **Limits:** one seed, rules judged but not applied, one attack.

### 3. The exact row sum has prior work, and holds outside FedHEP

- **Correction.** The entry before this one and chapter 12 said that a first search found no work that tests uploads by the row sum. [OWC-FL](https://doi.org/10.54939/1859-1043.j.mst.csce10.2026.59-70) (Ha et al., published 25 December 2026; only abstract and reference list could be read) rejects updates whose output-layer columns do not add up to zero, for training without output-layer regularisation.
- **Measured tonight,** plain FedAvg, one shared model, 15 clients, alpha 0.1, one seed; the step count comes from the client's number of images, so no batch-norm counter is needed:

| Network | Honest clients, largest error | Sign flip × 1.5 | Boost × 5 | Shrunk × 0.5 | Inner-product attack | ALIE |
|---|---|---|---|---|---|---|
| CNN, no batch norm | 0.00028 | 1.3–1.8 | 1.0–1.8 | 0.39–0.44 | 1.3–1.8 | 831–2,182 |
| Small vision transformer | 0.00028 | 1.4–1.8 | 1.1–1.8 | 0.39–0.45 | 1.3–1.8 | 801–1,964 |
| ResNet-9 | 0.00029 | 1.4–1.9 | 1.1–1.9 | 0.40–0.45 | 1.3–1.8 | 773–1,878 |

- The limit is 0.2. A client that trained on flipped labels passes (at most 0.0003), as it must.
- Without weight decay a reversed or scaled upload would still add up to zero. Weight decay is what makes these edits visible.

## 2027-01-02 (night) · LFighter, the closest published relative of the shared-target test: code, first look, sweeps queued

**Question.** In the matched table the shared-target test alone already stopped every plain and stealth backdoor. [LFighter](https://doi.org/10.1016/j.neunet.2023.11.019) (Jebreel et al., 2024) also looks for attackers that share a source and a target class in the output layer. Does it do as well as `h9`? If yes, `h9` is not a method paper.

**Code.** `method: fedhep_lfighter` (`src/rfl/defense/lfighter.py`, `src/rfl/server/lfighter_server.py`), ported from the authors' public code, not from the paper's text, which could not be opened. It reads the change of the root head, the only output layer that every client shares and sends. Each round, with $\Delta W_{i,c}$ the change of class $c$'s row by client $i$:

$$m_c = \sum_i \left( \lVert \Delta W_{i,c} \rVert + |\Delta b_{i,c}| \right), \qquad d_i = (\Delta W_{i,c_1}, \Delta W_{i,c_2}) \ \text{for the two classes with the largest } m_c$$

k-means cuts the $d_i$ into two clusters. With $s_{ij}$ the cosine of two clients, each cluster $K$ gets

$$D_K = \frac{|K|}{n} \left( 1 - \frac{1}{|K|} \sum_{i \in K} \min\left(0, \min_{j \in K} s_{ij}\right) \right)$$

and the cluster with the smaller $D_K$ is thrown out. The others are averaged. It always throws somebody out and remembers nothing. On 200 random inputs and 189 recorded rounds our code kept exactly the same clients as the authors' class. One choice: k-means starts 10 times, scikit-learn's default when the code was published.

**First look 1: the same recorded rounds, judged by both.** Cloud CPU; the rounds were recorded under other models, and some of them were used to set the limits of the shared-target test, so this table favours that test.

| Recorded rounds | Rounds | LFighter: attackers let in | LFighter: honest thrown out | Shared target: attackers let in | Shared target: honest flagged |
|---|---|---|---|---|---|
| Stealth backdoor, 15 clients | 11 | 5 of 33 | 1 of 132 | 0 of 33 | 0 of 132 |
| Backdoor, 15 clients, α 0.5 | 11 | 4 of 33 | 0 of 132 | 0 of 33 | 0 of 132 |
| Backdoor, 15 clients, α 0.05 | 7 | 0 of 21 | 3 of 84 | 0 of 21 | 0 of 84 |
| Backdoor, 20 clients, α 0.2 | 3 | 0 of 12 | 0 of 48 | 0 of 12 | 0 of 48 |
| Backdoor, 30 clients, α 0.1 | 3 | 0 of 18 | 0 of 72 | 0 of 18 | 0 of 72 |
| Backdoor, 50 clients, α 0.1 | 10 | 1 of 100 | 35 of 400 | 1 of 100 | 7 of 400 |
| Backdoor from round 10, 15 clients | 21 | 0 of 63 | 0 of 252 | 0 of 63 | 1 of 252 |
| Weak backdoor (10 and 20% relabelled) | 6 | 1 of 18 | 0 of 72 | 15 of 18 | 0 of 72 |
| No attack, 15 clients | 60 | none there | 143 of 900 | none there | 0 of 900 |
| Label flip, 15 clients | 24 | 39 of 72 | 14 of 288 | 72 of 72 | 0 of 288 |

- **On ordinary backdoors the two are practically equal.** On weak backdoors LFighter is clearly better: the shared-target test misses most of those attackers, a known weakness of `h9`.
- **The differences are elsewhere.** LFighter throws out honest clients when nobody attacks, and it lets in more than half of the label flippers, whose flips go to many classes. In `h9` the peer test catches those.

**First look 2: LFighter live** (15 clients, alpha 0.5, seed 1, cloud CPU with a faster number format for the trunk, 10 rounds):

| Run | Attackers' uploads let in | Honest uploads thrown out | Backdoor success, round 10 | Accuracy, round 10 | `h9_np`, same seed, rented card, round 10 |
|---|---|---|---|---|---|
| Backdoor, 3 attackers | 0 of 30 | 0 of 120 | 0.5% | 34.9% | 34.1%, backdoor 0.4% |
| No attack | none there | 51 of 150 | – | 34.6% | 34.7% |

- **On this seed LFighter does as well as `h9` in both runs.** It throws out a third of the honest uploads when nobody attacks, but after 10 rounds that has not cost any accuracy. The machines differ, so differences below a point mean nothing here.
- **What this means for the paper:** on ordinary backdoors `h9` has no advantage over a method from 2024. What may be left is label flips, attacks that edit uploads, and honest clients that are never thrown out. Only the paired runs on the Acer can show whether any of it is worth a paper.

**Next.** `acer_c44a_lfighter` and `acer_c44b_lfighter_30`, predictions P298 to P302, before the `c40` queue.
