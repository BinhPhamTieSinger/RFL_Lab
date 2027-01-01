# Paper plan

Status 2026-11-14 (section 0 added on 2027-01-01). This document turns the results so far into a paper: what can be claimed today, what still needs experiments, how the paper differs from the closest published work, and the outline with every figure mapped to the runs behind it. Method details are in [`RESEARCH_PLAN.md`](RESEARCH_PLAN.md); results in [`EXPERIMENT_LOG.md`](EXPERIMENT_LOG.md); the broad literature in [`LITERATURE_REVIEW.md`](LITERATURE_REVIEW.md).

**Rule for this document:** a claim is listed as supported only when completed runs show it. Everything else is marked pending, with the experiment that decides it.

## 0. The paper, decided by what is new (proposal of 2027-01-01, night)

**Status of this section:** a proposal. Sections 1 to 8 below are the older plan; where they disagree, this section is newer.

### 0.1 What cannot be the contribution

Every single test of `h9` has a published relative. Checked on 2027-01-01:

| Our test | Closest published work | What is still different in ours |
|---|---|---|
| Shared target | [LFighter](https://doi.org/10.1016/j.neunet.2023.11.019), [DeepSight](https://doi.org/10.14722/ndss.2022.23156), [FLAB](https://doi.org/10.1016/j.eswa.2025.130415) | it can answer "nobody attacks"; the acquittal of honest class owners |
| Zero sum | [OWC-FL, 25 December 2026](https://doi.org/10.54939/1859-1043.j.mst.csce10.2026.59-70) (not read in full): zero column sums of the output-layer update | theirs assumes no weight decay; see 0.3 |
| Undo | [CosDefense, 2023](https://doi.org/10.48550/arXiv.2304.00160): cosine between the global last layer and the client's update | theirs takes the absolute value and removes everybody above the round's mean |
| Peers | [class-wise update analysis, IEEE Access 2026](https://doi.org/10.1109/access.2026.3711928) (not read in full) | open until it is read |
| Own past | [STAR-FL, 2026](https://doi.org/10.48550/arXiv.2608.14861) (not read in full), [FLDetector](https://doi.org/10.1145/3534678.3539231) (not read in full) | when the comparison with others stops working, and the switch to the client's own past |
| Attack with a clean head (chapter 12) | [BapFL, 2024](https://doi.org/10.1145/3649316) (not read in full): poisons the encoder and keeps the classifier fixed | do not claim as new |

So "we propose five tests" would be rejected, and rightly.

### 0.2 The question that is ours: whom do the defences remove?

**Working title:** *Removing the Wrong Clients: What Robust Federated Learning Defences Do When They See Only What Clients Send*

Plain and stealth backdoor, 15, 20 and 30 clients, CIFAR-100, rented cards, private heads kept at the client:

| Defence | Runs | Backdoor success | Attackers' uploads let in | Honest uploads thrown out | Accuracy |
|---|---|---|---|---|---|
| None (L0, robust mean only) | 18 | 65.5% | 100% | 0% | 47.8% |
| FLAME | 18 | 62.9% | 93.8% | 48.6% | 43.0% |
| Bulyan | 18 | 64.8% | 97.1% | 49.3% | 42.9% |
| FedHEP-Guard (ours, old) | 18 | 17.9% | 31.0% | 29.7% | 43.5% |
| Shared-target test alone (`l0st`) | 18 | 0.4% | 0% | 0% | 47.6% |
| Four tests (`h4`) | 27 | 0.4% | 0.3% | 0% | 47.8% |
| `h9` (other seeds: 1, 2, 3) | 9 | 0.3% | 0.9% | 0.1% | 48.2% |

Two published defences let nearly every attacker in, throw out half of the honest clients, and are no better than no screen. With no attack at all FLAME still throws out 36% and Bulyan 40% of the honest uploads.

**Contributions, in this order**

1. **A measurement:** under uneven data, backdoor attackers look *more* normal than honest clients, so distance-based defences remove honest clients.
2. **A warning about simulators:** the same defences look perfect when the simulator hands the server the private head (FLAME 17 of 17 runs held, then 0 of 17). This is what our first 11,203 lab runs are good for: they are the "before" side of matched pairs.
3. **A limit:** the note's theorems on when an honest client can be isolated, and one check that no honest client can fail, now exact under weight decay and momentum (0.3).
4. **A defence built from known signals** that abstains when nobody attacks, needs no attacker count and no data at the server: 551 of 552 attackers and 6 of 2,553 honest client places isolated in 108 runs.

### 0.3 What is left of the exact row sum

OWC-FL (abstract only) uses that the change of a softmax layer adds up to zero over the classes *without output-layer regularisation*. Two things follow from our version, and both need a check against their full text:

- **With weight decay the sum is not zero but known exactly** from the step count, learning rate and momentum. Measured error of honest clients at most 0.0003 on three networks that are not FedHEP.
- **Weight decay makes the check stronger.** Without it a reversed or scaled upload still adds up to zero, because $-1.5 \cdot 0 = 0$. With it the expected sum is a known vector that is not zero, and a reversed, scaled or boosted upload misses it (error 0.39 to 1.8 against a limit of 0.2).
- **An attacker that knows the check can repair the sum** (chapter 12). It stops edits, not poisoned data. The paper must say so first.

### 0.4 What we tested tonight because it could have sunk the paper

- **Is the private-head effect general?** *No, not in this pilot.* In FedPer (private classifier) and FedBN (private batch norm), 15 clients, one seed, seeing the private layers did not help: Multi-Krum, Bulyan and FLAME let in all three attackers from round 5 to round 15, with and without them. So contribution 2 is a statement about FedHEP-like models until more is run.
- **Is contribution 1 general?** *So far yes.* In the same pilot the three rules let in all attackers and threw out 6 or 7 of 12 honest clients in each of those rounds. Backdoor success at round 15 without a defence: FedBN 56.0%, FedPer 0.9%, so FedPer needs no defence against this attack.
- **Did others make our mistake?** Five public code bases read, not run: [FederatedScope](https://github.com/alibaba/FederatedScope) and [PFLlib](https://github.com/TsingZ0/PFLlib) send only the shared layers. [BapFL](https://github.com/BapFL/code) compares shared layers in Multi-Krum but includes the private ones in the length that its norm clipping cuts. [Bad-PFL](https://github.com/fmy266/Bad-PFL) hands whole models to the server and contains no defence. The FedHEP authors' code hands over whole models; only its norm limit uses the private part.
- **Is it already published?** The closest evaluation study, [Decoding FL Defenses](https://doi.org/10.48550/arXiv.2502.05211), lists six pitfalls (data sets, data split, algorithm, scale, attacks, metrics). Private layers at the server are not among them.

### 0.5 What is missing, in order

| # | Runs | Why a reviewer will ask |
|---|---|---|
| 1 | The table of 0.2 with a second data set (CIFAR-10) and plain FedAvg, FedPer and FedBN beside FedHEP | "Is this only your model?" |
| 2 | CosDefense, OWC-FL, STAR-FL and LFighter as baselines | "How do you compare with the closest work?" |
| 3 | `acer_c40a` to `acer_c43` (`h13`, written, 46 hours) | attackers that know the tests |
| 4 | Five seeds in the main table | error bars |
| 5 | Full text of OWC-FL, class-wise analysis, BapFL | novelty |

### 0.6 Where and when

| Conference | Deadline | Rank (ICORE) | Fit |
|---|---|---|---|
| IJCNN 2027, Cape Town | 31 January 2027 | B | 6 pages; contributions 1, 2 and 4 on two data sets |
| ECML PKDD 2027, Eindhoven | not announced; 12 March in 2026 | A | all four |
| ESORICS 2027, Vienna (spring cycle) | 20 April 2027, firm | A | all four, with attackers that know the tests |

IJCNN is reported to answer on 15 March, before the ESORICS deadline. So a rejected IJCNN paper can still go to ESORICS in a stronger version. The same paper must never be under review at two places at once. Dates come from conference lists and must be checked on the official pages.

## 1. Thesis

Working thesis (the second half is pending):

> In hierarchical personalized federated learning, defenses that judge a client by its distance from the consensus fail in both directions: they systematically remove honest clients whose data is unusual, and they cannot see attackers that hide inside the consensus. A defense that bounds every client's influence and separates "different" from "malicious" with more than one signal *[pending: FedHEP-Guard]* keeps accuracy and fairness under both crude and adaptive attacks at a measured, small cost.

Working titles (pick after the method results):
1. *Different Is Not Malicious: Robust Hierarchical Personalized Federated Learning under Data Heterogeneity*
2. *When Robust Aggregation Punishes the Honest Minority: A Study and a Defense for Hierarchical Personalized FL*

**Whose work is what.** FedHEP and Defended FedHEP are the work of the FedHEP paper's authors ([Topology-aware-FDL](https://github.com/nam200718/Topology-aware-FDL)). The paper must cite them as prior work and baselines, never as ours. Our contribution starts at FedHEP+.

## 2. Claims and their status

| # | Claim | Status | Evidence |
|---|---|---|---|
| C1 | Distance-based screening isolates honest clients systematically under non-IID data: the same clients, early in training, whatever the attack. | **Supported** | α = 0.2, 20 clients: about 9 of 20 honest clients isolated per run with no attack, first in round 5, on 3 seeds and one held-out seed; the same clients flagged across attacks (log, 2026-11-14 entries). |
| C2 | Those false isolations cost accuracy and fairness, not just a few points of average accuracy. | **Supported** | α = 0.2, no attack: −2.0 accuracy on every seed and bottom-10% 42.25 to 38.37 against Defended FedHEP. |
| C3 | The robust z-score's scale collapses during training, so a single round can isolate an honest client for good. | **Supported** | Logged MAD and floor per round; z down to −11.4 late in training (log, 2026-11-14 morning). |
| C4 | In-distribution attacks (ALIE, Min-Max) sit *above* the consensus; one-sided defenses miss them and a two-sided robust z catches them all. | **Supported** (2026-11-15) | One-sided: 0 of 9 isolated by any of 5 defenses at α = 0.5. Two-sided FedHEP+: 9 of 9 ALIE, 9 of 9 Min-Max at α = 0.5 (round 3), 12 of 12 Min-Max at α = 0.2. |
| C5 | Removal-based screening is far better than trust-weighting against many crude attackers. | **Supported** | 5–6 of 15 sign flippers: FedHEP+ 40–44% vs Defended FedHEP 27–32%. |
| C6 | A backdoor keeps growing after poisoning stops, even with no defense: honest training amplifies it in FedHEP. | **Supported** (2026-11-15) | Undefended FedHEP, 20 clients, 5 attackers stopping at round 10: success 4–13% then, 28–53% at round 30; stopping at 15: 56–74%. Which head carries it: pending (`followup_backdoor_heads`). |
| C7 | An influence bound (ARC, NNM, trimmed mean) limits the damage of undetected attackers without false isolations. | **Supported with a caveat** (2026-11-15) | Zero false isolations; best or equal under ALIE, Min-Max and backdoor at α = 0.5 and the best defense at α = 0.2 (+1.6 over FedHEP+ with no attack, every seed). Fails sign flip at α = 0.5 (−4.7 vs FedHEP+). |
| C8 | FedHEP-Guard improves accuracy and bottom-10% accuracy over FedHEP+, Defended FedHEP and established rules, under crude, adaptive and backdoor attacks, on held-out settings. | **Pending** | Research plan, Stages 2–4. |
| C9 | Its cost in time and memory is small and measured on two kinds of laptop GPUs. | **Pending** | Stage 1 instrumentation is in place; numbers come with the Phase 6 runs. |
| C10 | Defenses that compare whole uploads (Krum, Bulyan, FLAME, our whole-update screens) catch backdoor attackers in FedHEP mainly through the private head, which the protocol never sends and an attacker can fake for free. | **Supported at three settings, provisional** (2026-12-26) | Recorded uploads, 5 runs, cloud CPU: FLAME lets in 133 of 135 attacker uploads without the private head, 18 with it; full runs on one seed: FLAME 0.6 to 81.9%, FedHEP-Guard 0.4 to 78.9%. `acer_c32` (30 runs): the candidate, which also reads the critical layers, drops only from 10 to 9 of 12 held, but isolates 6.5 instead of 3.6 honest clients per run. `gpu_c19` (provisional, 2026-12-26, 18 runs per model at 15, 20 and 30 clients): FLAME and Bulyan 0 held (17 of 17 and 14 of 16 with it), whole-update screen 0 (11 of 15), FedHEP-Guard 11 (15 of 16). |
| C11 | A client can refuse most of a backdoor when it predicts, by reading the shared head through the subspace of its own clean features. | **Pilot** (2026-12-25) | 5 recorded runs: 44–68% to 5–12%. Not new as a principle (literature review Part 8); decided by `acer_c30a`, `acer_c31`, `gpu_c18` (P147–P157). |
| C12 | In FedHEP a backdoor is held when, and only when, its attackers are kept out of about 80% of the rounds they attack, whichever screen keeps them out. | **Supported at one setting** (2026-12-25) | Acer, 15 clients, α 0.5, 3 attackers, six screens, 8 seeds: 86 of 86 runs held at 80% or more, 0 of 48 below 70%, 5 of 10 between (`acer_c28b`). The level comes from the GPU runs (log 2026-12-21), where it is less sharp. Open: other client counts and attacker shares, and screens that do not see the private head. |
| C13 | Asking whether several clients push the same class of the shared head (shared-target test) holds colluding backdoors without isolating honest clients, and without the private head. | **Supported at three settings against attackers that do not know it, provisional** (2026-12-26) | `acer_c32`: 12 of 12 held, 0 honest isolations in 15 runs (Acer, 15 clients). `gpu_c19`, `gpu_c20` (15, 20 and 30 clients, 3 seeds): backdoor success 0.4% against 65.5% for L0 and 17.9% for FedHEP-Guard, 18 of 18 held, 0 honest isolations, 47.6% accuracy against 47.8% (L0) and 43.5%; timed and feature-copying attackers 27 of 27. **Not against attackers that know it:** 0 of 9 when they shrink the target row, 1 of 9 with copied features, 3 of 9 with 10% relabelled images. Audited (log 2026-12-26). `acer_c33` (Acer, 15 clients, seeds 1 to 5): 20 of 20 held, 60 of 60 attackers and no honest client isolated, among them 5 of 5 runs with a shrunk target row once the zero-sum check is added. Open: more than 30 rounds (the score rises with training, `acer_c34`), random patches against informed attackers (`gpu_c22`), one attacker alone, few classes, other datasets. Prior work: literature review Part 7. |
| C14 | Four questions about each client's change of the shared head (shared target, zero sum, undo, peers) remove the attackers of ten general attacks without isolating honest clients, without the private head and without knowing the number of attackers. | **Supported at three settings against attackers that do not know the tests, provisional** (2026-12-26) | `gpu_c27a`, `gpu_c27b` (15, 20 and 30 clients, CIFAR-100, rented RTX PRO 4500, 180 runs): 390 of 390 attackers and 5 honest clients isolated on the seeds used to set the tests, 310 of 312 and none on three new seeds, 72 of 72 backdoor runs held at 0.3 to 0.4%. Accuracy: first with no attack and under label flip, behind under ALIE (−1.4, a harmless setting of the attack) and behind FLTrust under Min-Max (−0.9) and noise (−0.35); FLTrust needs clean images at the server and let backdoors in at 28 to 58% in the benchmark (`gpu_c28a` repeats that without the private head). **The claim fails for `h4_np` at α 0.1 with 30 and 50 clients** (37 honest clients isolated in 6 runs with no attack); the repaired `h6_np` (undo and peer test from round 3, lower limits) isolated 32 of 32 attackers and no honest client in 7 runs there on new seeds, so the main table has to come from `h6_np` (`gpu_c30a`, `gpu_c30b`, 540 runs). **Over 100 rounds the claim fails for `h6_np`** (9 honest clients isolated in 2 of 6 runs with no attack, `acer_c34`). `h9_np`, which compares clients with their own past after round 20, isolated no honest client in 33 runs of 100 rounds and 78 of 78 attackers, also of attacks that start in round 50 (`gpu_c33`, `gpu_c35`, seeds 1 / 2 / 3, 2026-12-27; 15 of the 33 runs with `h8_np`, the version without the length check). In 108 runs of 30 rounds (nine conditions, 15 to 50 clients, the same seeds, `gpu_c34`) it isolated 551 of 552 attackers and 6 honest clients, all 36 backdoor runs held. Without the shared-target, the peer or the undo test at least one attack gets through (`gpu_c37` to `gpu_c39`); whether the zero-sum test is needed beside the undo test is open (`acer_c39`). The main table comes from `h9_np`, or from `h12_np` (a check over the first four rounds for weak backdoors: holds 7 of the 10 runs repeated with it (without it 3) and isolates no honest client) if it holds on new seeds (`acer_c38`). **Open before submission:** STAR-FL and FLDetector as baselines, an attacker that turns slowly so that its own past follows it, an attacker that knows the tests, a second dataset and network, at least five seeds, a stronger ALIE, the literature check of the three new tests. |

**If C7–C9 fail**, C1–C6 still make a measurement paper (an analysis of why distance-based defenses fail in hierarchical personalized FL, with the negative results). That is publishable at a workshop or as a journal analysis paper, but a main-track paper needs a method that works.

## 3. Closest published work and how the paper differs

| Work | What it does | What this paper adds |
|---|---|---|
| Errami and Bergou, "Tolerating Outliers: Gradient-Based Penalties for Byzantine Robustness and Inclusion", IJCAI 2024 ([PDF](https://www.ijcai.org/proceedings/2024/0435.pdf)) | Shows robust aggregators discard benign outliers under non-IID data; re-includes flagged clients with weights ∝ min(1, 1/‖g_i − g_F‖). Evidence on overall accuracy (MNIST, CIFAR-10). | Measures *which* clients are lost and *when* (per-round false isolation, bottom-10% accuracy), in a hierarchical personalized model; our soft quarantine is close to their re-inclusion idea, so it must be compared against it. |
| Ajibuwa and Odeyomi, "On the Hidden Costs of Fairness in Byzantine-Robust Decentralized FL under Data Heterogeneity", IEEE IPCCC 2025 ([record](https://profiles.ncat.edu/en/publications/on-the-hidden-costs-of-fairness-in-byzantine-robust-decentralized/)) | Six robust methods all reduce group fairness relative to weighted averaging, even without attacks; attributed to treating deviation as malice. | Same phenomenon, in centralized hierarchical personalized FL, with a defense that targets it. C1–C2 confirm their finding, so we must not claim the phenomenon as new. |
| Zhang et al., HadAGG, "Malicious or Benign?", IEEE TNSE vol. 13, 2026 ([record](https://pure.bit.edu.cn/en/publications/malicious-or-benign-enhancing-the-contribution-of-model-updates-i/)) | Cosine similarity plus federated Shapley values sort updates into benign, malicious and anomalous-but-benign; corrects malicious updates by projection. | The closest method. Differences to establish: no server-side utility evaluation (Shapley needs data and many evaluations), hierarchy-aware two-vantage trust, adaptive attacks, cost. Must read the full paper and, if code is available, run it as a baseline. |
| FedCAP, Li et al., arXiv 2410.13083 (venue not stated on the page read) ([HTML](https://arxiv.org/html/2410.13083v1)) | Personalized robust FL: similarity-weighted customized aggregation, permanent removal by an update-norm threshold. Reports 100% false negatives under LIE (ALIE). | Its blind spot is C4. A natural personalized-FL baseline. |
| Allouah et al., NNM (AISTATS 2023) and ARC (ICLR 2025) | Pre-aggregation steps with guarantees under heterogeneity. | Used as layer L0, inside a hierarchical model, with measured interaction with screening. |
| Hierarchical defenses: SHFL (arXiv 2024), PPBR (IEEE TMC 2026), TWRM (FGCS 2024), Cost-TrustFL, R-HFL | Score edges and clients level by level or as a product of trust. | A fused client score with the parent's view discounted by trust in the parent, for similarity-formed groups that can be captured. TWRM's combination rule is paywalled and arXiv 2610.24036 could not be opened from this workspace: both must be read before claiming this point. |
| Comparing a client with its own history: **STAR-FL** ([arXiv 2608.14861](https://arxiv.org/abs/2608.14861), 2026), **FLDetector** ([KDD 2022](https://doi.org/10.1145/3534678.3539231)), FLTracer ([arXiv 2310.13424](https://arxiv.org/abs/2310.13424)) | STAR-FL takes the cosine between a client's last-layer update and a running average of its earlier ones, almost our own-past score; FLDetector predicts each update from the client's history. | **The own-past score must not be claimed as new.** To claim: when the comparison with the other clients stops working (all attackers found by round 20, only honest clients after it), the switch at that point, the "new class" condition of the shared-target test, and tests with attacks that start late, with honest clients counted. STAR-FL has to be a baseline. |
| Backdoor durability: Neurotoxin (ICML 2022), Chameleon (ICML 2023) | Backdoors fade once poisoning stops; Chameleon measures lifespan, about 900 rounds for a pixel pattern on CIFAR-10 with ResNet-18 ([PDF](https://arxiv.org/pdf/2304.12961)). | C6 reports a backdoor that *grows* after its attackers are removed. If `followup_backdoor_stop` confirms it without a defense, this is a notable observation; recovery (H8) follows FedEraser and FedRecover. |

## 4. Outline (main track, about 8 pages plus appendix)

| Section | Content | Figures and tables (existing ones in bold) |
|---|---|---|
| 1 Introduction | The problem; the two failure directions; contributions | Teaser: **`followup_alpha02.png`** (false isolations) beside **`followup_adaptive.png`** (adaptive attackers missed) |
| 2 Background and threat model | FedHEP; attacker capabilities (crude, in-distribution, backdoor, defense-aware); attacker fraction; what the server sees | **`diagrams/1_model.png`**, **`diagrams/2_fedhep_round.png`** |
| 3 Why distance-based screening fails | C1–C5 as a measurement study: false isolation over rounds, scale collapse, adaptive attackers above the consensus, the many-attacker regime | **`why_z_grows.png`**, **`followup_diagnostics.png`**, **`followup_attack_rate.png`**, table of α = 0.2 per-seed differences |
| 4 FedHEP-Guard | L0 influence bound; multi-signal screen with bimodality gate; two-vantage reversible trust; soft quarantine; recovery | **`diagrams/9_proposed_round.png`**, **`diagrams/10_trust_fusion.png`**, formulas from the research plan |
| 5 Experimental setup | Datasets, partitions, clients, participation, rounds, seeds, attacks, baselines, metrics, hardware | Setup table |
| 6 Results | Main table; adaptive attacks including a defense-aware one; backdoor and recovery; ablation ladder; held-out validation; cost | Pending figures: main bar chart, ablation table, cost table |
| 7 Related work | Section 3 of this plan, condensed | – |
| 8 Limitations and ethics | Privacy (individual updates are inspected), single model family, laptop-scale clients | – |
| Appendix | Reproduction of FedHEP (Phase 1 parity), BatchNorm finding, Phase 4 negative result, full per-seed tables | **`phase1_parity.png`**, **`phase4_drilldown.png`**, **`phase5_three_seeds.png`** |

## 5. Minimum experiments before submission

In priority order. Estimates use 12.5 min per 30-round run on either machine.

| # | Experiment | Decides | Runs | About |
|---|---|---|---|---|
| E1 | `followup_backdoor_stop` (Acer) | C6 | 6 | done; `followup_backdoor_heads` (12 runs, 2.5 h) locates the backdoor |
| E2 | `phase6_l0`, `phase6_l0_a02` (Mac) | C7 | 54 | done |
| E3 | Ablation ladder on D1 and D2 (reordered, D33) | C8, design | 81 queued (`phase6_ladder_d1`, `phase6_ladder_d2`), more after | 17 h for the queued rungs |
| E4 | Baselines for the closest work: Errami and Bergou's re-inclusion (simple to implement), FedCAP, HadAGG if code exists, Ditto and FedRep under attack | Positioning | ~90 | 19 h |
| E5 | Defense-aware adaptive attack against the final method | Reviewer expectation | ~30 | 6 h |
| E6 | Second and third dataset (CIFAR-10, FEMNIST natural partition), 50 clients with 50% participation, 100 rounds for the main setting | Generality | sized after Stage 1 timings | likely needs cloud GPU time |
| E7 | Held-out validation (seeds 2027–2029, α = 0.1 / 50 clients, FEMNIST) | C8 | ~60 | depends on E6 |

E1 and E2 are already in the queue. E3 starts when E2 shows whether L0 helps.

## 6. Venue and timing

From the literature review (dates must be rechecked on official pages before relying on them): AAMAS 2027 has passed (8 October 2026). IJCAI 2027 is reported, unverified, at about 11 January 2027, which leaves too little time for E3–E7. Realistic targets: a mid-2027 conference deadline (for example NeurIPS 2027, dates not yet announced) or a journal (IEEE TIFS, IEEE TDSC, IEEE TNSE, where HadAGG appeared). A workshop version of the measurement study (C1–C6) could go earlier.

## 7. Threats to validity to state in the paper

- One dataset (CIFAR-100) and one model family so far.
- 30 rounds and full participation; the field expects 100+ rounds and partial participation (E6).
- Attacker fraction fixed at 20% in most settings; q runs vary it.
- The first held-out seed (2026) has been used once and is now a development data point; new held-out settings are reserved.
- **Until 2026-12-25 the rules and screens we added saw the clients' private heads** (C10). Defended FedHEP's own trust score does not. Every backdoor number of a whole-upload defense in the paper must come from runs with `fedhep.private_head_sent: false`.
- Results on the Mac (Apple GPU) and the Acer (Intel GPU) are never mixed within a comparison.

## 8. Sources consulted for this plan (new since the literature review)

- [Errami and Bergou, IJCAI 2024](https://www.ijcai.org/proceedings/2024/0435.pdf)
- [Ajibuwa and Odeyomi, IPCCC 2025](https://profiles.ncat.edu/en/publications/on-the-hidden-costs-of-fairness-in-byzantine-robust-decentralized/)
- [Zhang et al., HadAGG, IEEE TNSE 2026](https://pure.bit.edu.cn/en/publications/malicious-or-benign-enhancing-the-contribution-of-model-updates-i/)
- [FedCAP, arXiv 2410.13083](https://arxiv.org/html/2410.13083v1)
- [Chameleon, ICML 2023](https://arxiv.org/pdf/2304.12961)
- [ARC, arXiv 2405.14432](https://arxiv.org/html/2405.14432v5)
