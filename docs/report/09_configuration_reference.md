# 9. Configuration reference

Every setting of every experiment is one key in `src/rfl/experiment/config.py`, written as `section.key` (for example `plus.reference`). An experiment is built in three layers:
1. a **preset** in `configs/*.yaml`;
2. **overrides** from a sweep file or the command line (`--set plus.reference=median`);
3. the **defaults** below, for any key nobody set.

An unknown key is an error, so a typo cannot silently fall back to a default.

## 9.1 Top level

| Key | Default | Values | Meaning |
|---|---|---|---|
| `name` | `experiment` | text | run name; the output folder is `<output_dir>/<name>_s<seed>` |
| `method` | `fedavg` | see 9.2 | the federated algorithm (server and client) |
| `model` | `resnet9` | `resnet9`, `resnet9_multihead` | one head (FedAvg family) or three heads (FedHEP family) |

## 9.2 Methods (`method`)

| Value | Model in this report | Reads sections | Chapter |
|---|---|---|---|
| `fedavg` | FedAvg | `data`, `train`, `run`, `attack` | 1 |
| `fedprox` | FedProx: adds $\frac{\mu}{2}\lVert w - w_t\rVert^2$ to the local loss | + `baseline.fedprox_mu` | 6.2 |
| `scaffold` | SCAFFOLD: control variates correct client drift | — | 6.2 |
| `ditto` | Ditto: a personal model regularized toward the global one | + `baseline.ditto_lambda` | 6.2 |
| `fedrep` | FedRep: shared trunk, private head | + `baseline.fedrep_head_epochs` | 6.2 |
| `multikrum` | Multi-Krum | + `baseline.krum_selected` | 6.4 |
| `fedhep` | FedHEP | + `fedhep` | 2 |
| `fedhep_defended` | Defended FedHEP | + `fedhep` | 3 |
| `fedhep_plus` | FedHEP+, drill-down, R2, R3, FedHEP-Guard (the `plus` keys choose which) | + `fedhep`, `plus` | 4, 5, 7.2 |
| `fedhep_robust` | a classic rule, or L0, at FedHEP's Global step | + `fedhep`, `robust` | 5.2, 7.3 |
| `fedhep_lfighter` | LFighter (Jebreel et al., 2024) at FedHEP's Global step; no keys of its own | + `fedhep` | log of 2027-01-02 |

## 9.3 `data`

| Key | Symbol | Default | Meaning |
|---|---|---|---|
| `dataset` | — | `cifar100` | `cifar100`, or `synthetic` (tests only) |
| `root` | — | `./data` | folder holding CIFAR-100 (the presets use `../Paper_Reproduction/data`; the GPU server passes `data.root=data`) |
| `train_subset` | — | 10000 | training images drawn from CIFAR-100 (seeded) |
| `test_subset` | — | 3000 | test images drawn from CIFAR-100 (seeded) |
| `num_clients` | $n$ | 15 | number of clients |
| `alpha` | $\alpha$ | `null` | Dirichlet concentration of the label split; `null` = IID ([chapter 1.2](01_federated_learning.md)) |

## 9.4 `train` (local SGD)

| Key | Symbol | Default | Meaning |
|---|---|---|---|
| `local_epochs` | $E$ | 3 (FedHEP presets: 5) | passes over the client's data per round |
| `batch_size` | — | 32 | mini-batch size |
| `lr` | $\eta_0$ | 0.05 | learning rate in round 1 |
| `min_lr` | $\eta_{\min}$ | 0.001 | learning rate in the last round (cosine schedule) |
| `momentum` | — | 0.9 | SGD momentum |
| `nesterov` | — | true | Nesterov momentum |
| `weight_decay` | — | $10^{-4}$ | L2 weight decay |

## 9.5 `run`

| Key | Default | Meaning |
|---|---|---|
| `rounds` | 25 (Phase 1c+ presets and sweeps: 30) | number of rounds $R$ |
| `eval_every` | 5 | evaluate every this many rounds; the last round is always evaluated |
| `seed` | 42 | seed for data split, attackers, initial weights and training; sweeps set 42, 123, 7 |
| `device` | `auto` | `auto` picks `cuda`, then `xpu`, then `mps`, then `cpu` |
| `output_dir` | `outputs` | where run folders are written |
| `deterministic` | false | deterministic GPU kernels: a rerun on the same device type gives identical numbers (used on the GPU server; on the Acer from `acer_c19` on, where it costs about 8% more time and without it runs of the same seed differ, 8.2) |

## 9.6 `attack`

| Key | Symbol | Default | Meaning |
|---|---|---|---|
| `kind` | — | `null` | `null` (no attack), `sign_flip`, `gradient_ascent`, `random_noise`, `label_flip`, `backdoor`, `alie`, `min_max`, `ipm`, `min_sum`, `fang_trim`, `poisonedfl`, `xfed`, `stealth_backdoor`, `mixed`. Every kind from `alie` on needs a FedHEP-family method. Formulas in [chapter 1.4](01_federated_learning.md); `ipm` to `xfed` in `src/rfl/attacks/adaptive.py` (literature review Part 3) |
| `count` | $m$ | `null` | exactly this many attackers, chosen at random by the seed (overrides `rate`) |
| `rate` | $q$ | 0.0 | the authors' rule: each client is an attacker with probability $q$ |
| `knowledge` | — | `colluders` | ALIE and Min-Max statistics from the attackers' own updates (`colluders`) or from the honest updates (`omniscient`) |
| `alie_z` | $z$ | 1.0 | ALIE's step; set to $\Phi^{-1}((n-s)/n)$, i.e. 0.43 at D1 and 0.39 at D2 |
| `perturbation` | $p$ | `std` | Min-Max and Min-Sum direction: inverse standard deviation (`std`), inverse unit vector of the mean (`unit`) or inverse sign of the mean (`sign`) |
| `ipm_epsilon` | $\epsilon$ | 0.5 | IPM: the attackers upload $-\epsilon$ times the observed mean update |
| `start_round` | — | 0 | attackers train honestly before this round (sleeper) |
| `on_rounds`, `off_rounds` | — | 0, 0 | from `start_round`, attack `on_rounds` rounds, then train honestly `off_rounds` rounds, and repeat; counted from round 0, so 2 on and 1 off is honest in rounds 2, 5, 8, … (0 = always on) |
| `mix` | — | `[]` | with `kind: mixed`: the attacker subgroups, each a mapping with its own `kind`, `count`, optional `start_round` and any other attack key (for example `alie_z`). Attackers, sorted by id, are dealt to the subgroups in order; leave `count` unset, the total is the sum. Backdoor success uses the first subgroup with a trigger |
| `stop_round` | — | 0 | attackers train honestly after this round (0 = never); durability tests. The schedule keys (`start_round`, `on_rounds`, `off_rounds`, `stop_round`) work with the FedHEP family and, from 2026-12-03, FedAvg and Multi-Krum |
| `placement` | — | `random` | groups at the start: `random`, `concentrated` (all attackers in parent 0) or `spread` (one per parent) |
| `backdoor_target` | — | 0 | the class the trigger maps to; −1 (2027-01-01): the class with the largest share of any honest client's images, recorded as `backdoor_target` in `metrics.json` |
| `backdoor_fraction` | — | 0.5 | share of an attacker's images that are stamped and relabelled |
| `scale` | $\lambda$ | 1.0 | backdoor upload boost; above 1 is model replacement |
| `backdoor_hide` | — | `""` | an attacker that knows `plus.class_energy` (kinds `backdoor`, `stealth_backdoor`): `row`, the change of its target row in the root head is shrunk to its median row's size; `head`, the root head is sent back unchanged. Against `fedhep.private_view` (2026-12-25): `features`, two extra passes after the normal local training pull the features of stamped images onto those of the attacker's own target-class images (weight 30, a tenth of the learning rate); `both`, `features` and `row` together. Against `plus.zero_sum` (2026-12-26): `balanced`, as `row`, and what was taken from the target's row and bias is spread evenly over the other classes, so the changes still add up to the same total; `balanced_both`, `balanced` and `features` together |
| `backdoor_hide: clean_head` | — | — | 2027-01-01: the attacker trains twice, honestly for the root head it uploads, and on poisoned data with that head fixed for the trunk (12.6) |
| `repair_sum` | — | false | 2027-01-01: attackers that know `plus.exact_sum` add one vector to every row of their root head, so that the row sum is what their training would have made it, and send the true batch counter |
| `trunk_only` | — | false | 2027-01-01: the attacker leaves its root head as training made it and edits only the rest of the upload |
| `fit_length` | — | 0 | > 0 (2027-01-01): the attacker shortens its edited change to this many times the length of its own training's change, separately for trunk and root head |
| `backdoor_pattern` | — | `square` | the trigger (2026-12-26): `square`, a white 3 × 3 square in the bottom-right corner; `blend`, a fixed noise picture mixed into the whole image at 15% (Blended, Chen et al., 2017) |

## 9.7 `fedhep` (all FedHEP-family methods)

| Key | Symbol | Default | Meaning |
|---|---|---|---|
| `num_groups` | $K$ | 3 | number of parents (groups) |
| `similarity_on` | — | `full` | what FedHEP's grouping compares: `full` flat update (authors, dominated by BatchNorm counters) or `weights` only |
| `private_head_sent` | — | true | true (every run until 2026-12-25): the server's rules, screens and grouping see each client's private head. false: they see the global model's private head in its place, as in a real deployment, where it stays at the client; training and prediction do not change ([chapter 8.2](08_open_problems.md)). Run names end in `_np` |
| `exit_guard` | — | false | prediction only: also report accuracy and backdoor success with the depth-exit guard ([chapter 5.7](05_fedhep_guard.md)) |
| `head_agreement` | — | false | prediction only: also report head-agreement inference ([chapter 7.4](07_ideas_that_did_not_work.md)) |
| `random_patches` | — | 0.0 | above 0 (2026-12-26): honest clients paste one random square (side 2 to 8, any place, one random colour or noise) into this share of their training images and keep the label, so the model learns that a patch says nothing about the class. Attackers do not. No full run yet (`gpu_c22`, 0.5) |
| `private_view` | $k$ | `()` | prediction only (2026-12-25): a list of numbers of directions, for example `[16, 24, 32]`; for each, also report accuracy, bottom-10% accuracy and backdoor success with private-view prediction ([chapter 8.2](08_open_problems.md)), logged as `private_view: {"24": {pooled_acc, bottom10, asr}}` in every evaluated round. Fixed constants in `src/rfl/defense/private_view.py`: 15 neighbours, sharpness 10, vote weight 0.5 |

## 9.8 `plus` (method `fedhep_plus`: FedHEP+, drill-down, R2, R3, FedHEP-Guard)

**Signal and reference:**

| Key | Symbol | Default | Values and meaning |
|---|---|---|---|
| `signal` | $s_i$ | `root_head` | what each client is scored on: `root_head` (root-head rows of its classes, as SCCF), `weights` (whole update without BatchNorm, personal heads included), `critical` (the most disputed layers), `weights_critical` (union of the two, FedHEP-Guard), `shared` (whole update without BatchNorm and without the personal heads, Phase 8, 8.3), `shared_critical` (union of `shared` and `critical`), `sign_align` (AlignIns sign agreement), `probe_logits`, `head_gap` (predictions on server probe images), `none` (nobody is scored; only with `class_energy`) |
| `reference` | $\tilde r$ | `mean_direction` | `mean_direction` (SCCF's mean of unit vectors), `median` (coordinate-wise median) or `peer` (a per-client median over its peers, Phase 7, 7.5, refuted) |
| `peer_share` | $\kappa$ (7.5) | 0.333 | with `reference: peer` (Phase 7): each client's reference is the coordinate median of this share of the other clients, those holding the most similar classes (Jaccard of class masks) |
| `shadow_reference` | — | `""` | also score every update against this reference (`median`, `peer`, `mean_direction`) and log it as `shadow_scores`, without acting on it |
| `critical_k` | $k$ | 5 | layers scored by the critical-layer signal |
| `sign_topk` | — | 0.3 | share of largest coordinates compared by `sign_align` |
| `probe_size` | — | 200 | server probe images for `probe_logits` and `head_gap` |

**Robust z:**

| Key | Symbol | Default | Meaning |
|---|---|---|---|
| `relative_floor` | $\rho$ | 0.1 | the scale is at least $\rho\lvert\operatorname{med}(s)\rvert$ |
| `mad_floor` | $a$ | 0.0 | absolute floor of the scale (0 = off) |
| `population` | — | `kept` | z measured against the clients still kept (`kept`) or every non-banned client (`all`, Phase 3c, rejected, 7.1c) |
| `two_sided` | — | false | also flag clients far **above** the others: $z \leftarrow -\lvert z\rvert$ (R2 onward) |
| `gap_gate` | $\gamma$ | 0.0 | above 0: bad evidence only in rounds whose sorted scores split, gap ratio $g \ge \gamma$ (R3: 8) |
| `high_gate` | $\gamma_{\mathrm{high}}$ | 0.0 | two-sided only: a client far **above** the others counts only in rounds with $g \ge \gamma_{\mathrm{high}}$; 0 = same as `gap_gate` (under test: 20, 8.2) |

**Decisions:**

| Key | Symbol | Default | Meaning |
|---|---|---|---|
| `z_cut` | — | 6.3 | left out this round when $z_i < -2.5$ |
| `exclusion_patience` | — | 1 | ... in this many consecutive rounds (R2 onward: 3) |
| `evidence_decay` | — | 0.7 | $E_i \leftarrow 0.7E_i + 0.3z_i$ |
| `evidence_cut` | — | 1.5 | isolated for good when $E_i < -1.5$ |
| `isolation_patience` | — | 1 | ... and $z_i < -1.5$ in this many consecutive rounds (R2 onward: 3) |
| `readmit` | — | false | isolated clients are re-scored and return when $E_i > -0.75$ (Phase 3b, rejected: brought back attackers, 7.1a) |
| `max_excluded` | — | 1.0 | at most this fraction left out per round, the lowest evidence first (Phase 3b cap, rejected at 0.34: let attackers back in, 7.1b) |
| `isolation_window` | $W$ | 0 | above 0: isolated after `isolation_patience` bad rounds among the client's last $W$ scored rounds instead of in a row, so a clean round no longer resets the count (8.2; under test: 5) |
| `sentence` | $S$ | 0 | above 0: an isolated client comes back after $S$ rounds with its evidence reset (literature review Part 2; tested: 5, 8.2). Not with `readmit` or a rewind |
| `max_strikes` | — | 2 | with `sentence`: the isolation that makes this many is permanent |
| `probation_patience` | — | 0 | with `sentence`: the patience for a client that came back (0 = `isolation_patience`; tested: 1) |
| `sentence_single` | — | false | with `sentence` and a union signal: only clients flagged by one signal serve a sentence; a **two-signal** client (both signals' gated $z < -1.5$ in one of its last 5 scored rounds) is isolated for good (tested, not adopted, 7.7). Runs before 2026-12-25: the critical layers alone decided (bug, 7.8) |
| `regroup` | — | false | re-form groups by weight-update similarity (FedHEP+ onward: true) |

**Global step:**

| Key | Symbol | Default | Meaning |
|---|---|---|---|
| `global_rule` | — | `sccf` | `sccf` (trust-weighted, as Defended FedHEP) or `arc_nnm_tm` (L0, R2 onward) |
| `global_f` | $f_0$ | 3 | attackers L0 assumes before screening; reduced by the clients excluded |
| `global_f_fixed` | — | false | keep $f = f_0$ after exclusions (tested on ALIE, rejected; retested at 50 clients, 8.2) |
| `global_f_floor` | $\phi$ | 0.0 | $f = \max(f_0 - \lvert\text{excluded}\rvert, \lceil \phi f_0 \rceil)$: the assumed count never falls below this share of $f_0$ (under test: 0.5) |
| `isolation_budget` | $\beta$ | 0.0 | above 0: at most $\lceil \beta f_0 \rceil$ clients isolated at once; when more are due in a round, the lowest evidence goes first and the rest stay in (8.2; under test: 1.5) |
| `handover_round` | $T_h$ | 0 | above 0: after round $T_h$ the screen hands over; clients isolated so far stay isolated and everyone else starts again with zero evidence (8.2; under test: 10) |
| `handover_to` | — | `plus` | what takes over after $T_h$: `plus` is FedHEP+'s screen and Global step (root-head signal, one-sided, no gap gate, one bad round isolates, SCCF, no rewind); `exclude_only` is the same screen, but nobody new is isolated and a client is only left out of a round in which $z < -z_{cut}$; `plus_keep` is `plus` with the evidence carried on from the strict screen and the rewind kept; `union` keeps the strict screen, its Global step and its rewind, and adds FedHEP+'s screen with its own evidence (zero at the handover): a client is left out when either screen's z is below $-z_{cut}$ and isolated when either evidence falls below $-1.5$ |
| `shadow_isolated` | — | false | log only: keep scoring isolated clients against the kept clients' reference and spread, with their evidence carried on, and log it as `shadow_z` and `shadow_evidence`; nothing they send is used |
| `permanent` | — | `union` | who is isolated for good: `union` (the union evidence, as before) or `both` (2026-12-21): each signal keeps its own evidence $E^{(s)}_i \leftarrow 0.7E^{(s)}_i + 0.3z^{(s)}_i$ with the screen's cut and patience, and a client is isolated (and the rewind fires) only when both signals isolate it; the union evidence then isolates nobody. Tested, not adopted (7.8). Runs before 2026-12-25: the critical layers alone decided (bug) |
| `transient_cut` | $\tau$ | 0.0 | above 0: a scored client whose union evidence is below $-\tau$ is left out of that round (and only that round) |
| `clip_median` | — | false | the kept updates are scaled to $\Delta_i \min(1, \tilde{n} / \lVert\Delta_i\rVert)$, $\tilde{n}$ the median of their norms, before the Global step (as FLAME and AlignIns clip after filtering) |
| `cycle_defend`, `cycle_quiet` | $D$, $Q$ | 0, 0 | both above 0 (2026-12-22): rounds repeat in cycles of $D + Q$; in round $t$ the screen may isolate when $(t-1) \bmod (D+Q) < D$, and the round is quiet otherwise |
| `cycle_quiet_mode` | — | `exclude` | what the screen does in quiet rounds: `exclude`, it scores every client and leaves out those below the cut round by round, and its evidence keeps updating, but nobody new is isolated (so no rewind fires; the z trail it logs lets a later rewind reach back through these rounds); `off`, nobody is scored or left out. In both, isolated clients stay out until the next cycle starts, when every isolated client comes back (except clients banned for a non-finite upload) and every client's evidence, streak and window restart from zero. Not combined with readmission, a sentence, a handover or `permanent: both` |
| `class_energy` | $q$ | 0.0 | above 0 (2026-12-24; 4 is the calibrated value): the shared-target test (8.2). Per class $c$, $r_c = \frac{C}{n}\sum_i \max(0, s_{ic} - \mathrm{med}_j s_{jc})$ with $s_{ic} = \lVert\Delta W_{ic}\rVert^4 / \sum_{c'} \lVert\Delta W_{ic'}\rVert^4$ and $\Delta W_{ic}$ the change of class $c$'s row of client $i$'s root head. A class is caught when $r_c > q$ and $r_c > 2.5\,r_{(3)}$ (third-largest ratio); its clients with an excess of 0.15 or more are left out that round, if there are at least two of them or the class was caught before. Works beside any `signal`, or alone with `signal: none` |
| `class_energy_patience` | — | 2 | flagged rounds, in total and not in a row, after which a client is isolated for good (counts rounds flagged by any of the four tests of the shared head together) |
| `zero_sum` | $g$ | 0.0 | above 0 (2026-12-26; 0.05 is the calibrated value): the zero-sum check. Cross-entropy training changes the class rows of the root head by amounts that add up to zero, so with $g_i = \sum_c \Delta W_{ic}$ a client is flagged when $\lVert g_i - \mathrm{median}_j\, g_j\rVert / \lVert\Delta W_i\rVert > g$. Catches an attacker that shrinks its target row; blind to one that restores the sum (`attack.backdoor_hide: balanced`). Works beside any `signal`, or alone. Used in `h4_np` (`gpu_c27`): isolates every Min-Max and ALIE attacker in round 2 |
| `undo_test` | — | false | the undo test (2026-12-26): $a_i = \cos(\Delta W_i, W')$, with $W'$ the root head the round started from minus its mean row. A client is flagged while the mean of $a_i$ over the rounds since round 2 is below 0. Against uploads that reverse the training (sign flip). No constant to choose, unless `undo_cut` is set |
| `peer_test` | $\theta$ | 0.0 | above 0 (2026-12-26; 0.5 in `h4_np` from round 1, 0.3 in `h6_np` from round 3): the peer test. $u_{ic} = \max(0, \sum_k \Delta W_{ick})$ is how much client $i$ pushes class $c$, $w_{ic} = u_{ic} / \sum_{c'} u_{ic'}$, and $D_{ic}$ is the direction of its row $\Delta W_{ic}$ after subtracting the weighted mean of all pushed rows, of unit length. $p_i = \sum_c w_{ic}\cos\big(D_{ic}, \sum_{j \ne i} w_{jc} D_{jc}\big)$: do the images that $i$ teaches as $c$ look like those the others teach as $c$? A client is flagged while the mean of $p_i / \mathrm{med}_j\, p_j$ over the rounds so far is below $\theta$. Against wrong labels (label flip) |
| `undo_cut` | $\kappa$ | 0.0 | above 0 (2026-12-26; `h6_np` uses 0.15): the undo test flags a client whose mean of $a_i$ is below $\kappa\,\mathrm{med}_j\, \bar a_j$ instead of below 0. Catches sign flippers whose score stays just above zero |
| `tests_from` | $t_0$ | 1 | first round of the undo and the peer test (2026-12-26; `h6_np` uses 3); their means start there too. In rounds 1 and 2 the rows of classes with one or two images are noise, and honest clients that hold many such classes look like label flippers. The shared-target test and the zero-sum check run from round 1 |
| `undo_weighted` | $\beta_i$ | false | true (2026-12-27; `h7_np`): the undo score is the slope of the client's agreements on the group's median agreement $m_t = \mathrm{med}_j\, a_{j,t}$, over all rounds from $t_0$: $\beta_i = \sum_t a_{i,t}\, m_t \,/\, \sum_t m_t^2$; flagged below `undo_cut`. An honest client is near 1, a sign flipper near −1. Rounds in which the group itself has no direction ($m_t \approx 0$, late in training) hardly count. With a constant $m_t$ this is the same rule as before |
| `peer_from` | — | 0 | first round of the peer test alone (0: `tests_from`). The peer test gets clearer by waiting one more round, the undo test does not (log 2026-12-26, point 12) |
| `own_test` | $o_i^t$ | false | true (2026-12-27; `h8_np`): from `tests_from` on, a client is also flagged when its change of the shared head points against its own earlier ones: $o_i^t = \cos\big(\Delta W_i^t,\ \sum_{u<t} \Delta W_i^u / \lVert \Delta W_i^u \rVert\big) <$ `own_cut`, the sum running over the rounds in which it was not flagged. A client's images stay the same, so a reversal means that an attack has started |
| `own_cut` | — | 0 | limit of the own-past test, a cosine |
| `own_jump` | — | 0 | > 0 (2026-12-27; `h9_np`: 1.5): the own-past test also flags a client whose change is this many times longer than its own longest of its last 10 unflagged rounds: $\lVert \Delta W_i^t \rVert > 1.5\, \max_{10\ \mathrm{rounds}} \lVert \Delta W_i \rVert$. Training on the same images makes the change shorter over time: at most 1.23 in the 32,487 honest client-rounds the limit was read off, 1.42 in the 107,780 with the new seeds |
| `own_after` | — | 0 | > 0 (2026-12-27; `h8_np`: 20): after this round clients are compared with their own past instead of with each other. The undo and peer tests stop, and the shared-target test flags only clients whose share $s_{ic}$ of the caught class is at least 0.15 above their own highest share in their last 10 unflagged rounds |
| `first_rounds` | — | 0 | > 0 (2026-12-27; `h11_np`: 2.3): once, after round 4, the shared-target test also looks at the first four rounds together. With $\bar x_{ic}$ the average over these rounds of the excess $x_{ic}$ (above), a class is caught when $\bar r_c = \frac{C}{n} \sum_i \bar x_{ic}$ is above this cut. In it the clients with $\bar x_{ic} \ge 0.06$ are candidates $K_c$, and a candidate is isolated when its change of that class's row points the same way as the others': $\cos\big(u_{ic}, \sum_{j \in K_c, j \ne i} \bar x_{jc}\, u_{jc} / \lVert u_{jc} \rVert\big) \ge 0.4$, with $u_{ic}$ the row $c$ of $\sum_{t=2}^{4} \Delta W_i^t / \lVert \Delta W_i^t \rVert$ (in round 1 the head is untrained). The first form, `h10_np`, counted round 1 as well and used 0.35; it isolated 5 honest clients in 18 runs. For backdoors with few relabelled images, whose class leads round after round but often stays below `class_energy`. Recorded: $\bar r$ at least 2.48 in 18 runs with such a backdoor, at most 2.08 in 33 without an attack |
| `first_follow` | — | 0 | > 0 (2026-12-27; `h12_np`: 0.3): after an isolation by `first_rounds`, up to round `own_after`, a client is flagged when its excess $x_{ic}^t$ in the caught class $c$ is 0.15 or more and its change of that row agrees with those of the isolated clients $I$: $\cos\big(\Delta W_{ic}^t, \sum_{j \in I} \bar x_{jc}\, u_{jc} / \lVert u_{jc} \rVert\big)$ at least this value. Without it the attackers that the check misses can be too few for the class to stand out again (20 clients, seed 1: 2 of 4 left, success 20%) |
| `length_test` | — | 0 | > 0 (2027-01-01; `h13_np`: 5): flags clients whose change of the trunk or of the root head is this many times longer than the median client's (12.7) |
| `trunk_test` | — | 0 | > 0 (2027-01-01; `h13_np`: 0.2), rounds 1 to 10: flags clients whose change of the trunk agrees with the sum of the others' (mean cosine over the rounds so far) by less than this share of the median client's agreement (12.7) |
| `exact_sum` | — | 0 | > 0 (2027-01-01; `h13_np`: 0.2), in place of `zero_sum`: $e_i = \lVert \sum_c \Delta W_{ic} - (\varphi_i - 1)\sigma \rVert \,/\, (\lVert(\varphi_i-1)\sigma\rVert + 0.001\lVert\Delta W_i\rVert)$ above it is flagged. $\sigma$: row sum of the head sent out; $\varphi_i$: what weight decay leaves of it after the client's own number of steps (12.2) |
| `acquit` | — | false | true (`h13_np`): the shared-target test spares clients whose row of the caught class does not resemble the other accused's rows by 0.1 more than the outsiders' (12.3) |
| `own_recent` | — | false | true (`h13_np`): the own-past test also asks the client's last 10 unflagged rounds; both must object (12.4) |
| `flag_window` | — | 0 | > 0 (`h13_np`: 10): a flag that many rounds old no longer counts (12.5) |
| `release` | — | 0 | > 0 (`h13_np`: 10): isolated clients come back on trial after this many rounds, then after twice as many, and so on (12.5) |
| `trigger_scan` | — | 0 | > 0 (`h13_np`: 15): flags clients whose trunks react to the same small square on noise images with the same class, this many standard deviations above the median client (12.6) |

**Rewind:**

| Key | Default | Meaning |
|---|---|---|
| `rewind` | `none` | on isolation, restore `trunk`, `trunk_root` (FedHEP-Guard) or `all` shared coordinates to the Global model from before the first suspicious round |
| `rewind_window` | 10 | Global models kept for rewinding |
| `rewind_agree` | false | union signals only: rewind only when a newly isolated client is two-signal (see `sentence_single`); single-signal isolations are isolated without a rewind. Runs before 2026-12-25 (`guard_agree`, `guard_v2`): the critical layers alone decided (bug, 7.8), so the rule as written is untested |

**Drill-down (Phase 4, off by default):**

| Key | Default | Meaning |
|---|---|---|
| `drill_down` | false | flag parents whose mean update is out of line (permutation test) |
| `group_cut` | 2.0 | a parent is flagged when its z < −2 |
| `drill_mode` | `exclude` | `exclude` (v1: stricter member cut this round) or `evidence` (v2: member alignment feeds evidence) |
| `drill_cut` | 1.0 | v1's stricter member cut |
| `min_group` | 2 | parents with fewer eligible members are not checked (v2 runs: 3) |

## 9.9 `robust` (method `fedhep_robust`: Phase 5 rules and L0)

| Key | Symbol | Default | Meaning |
|---|---|---|---|
| `rule` | — | `median` | `median`, `trimmed_mean`, `bulyan`, `flame`, `fltrust`, `arc_nnm_tm` (L0) |
| `assumed_attackers` | $f$ | 3 | attackers the rule assumes (trimmed per side, Bulyan, L0) |
| `flame_lambda` | $\lambda$ | 0.001 | FLAME's noise factor |
| `flame_on` | — | `models` | FLAME's cosine distances on `models` (paper) or `updates` |
| `root_size` | — | 100 | FLTrust's clean server images |
| `momentum` | $\beta$ | 0.0 | worker momentum before the rule (Phase 6, rejected at 0.5) |

## 9.10 `baseline` (single-model baselines, authors' values)

| Key | Symbol | Default | Meaning |
|---|---|---|---|
| `fedprox_mu` | $\mu$ | 0.01 | FedProx proximal weight |
| `ditto_lambda` | $\lambda$ | 0.05 | Ditto regularization weight |
| `krum_selected` | $m_K$ | 3 | updates Multi-Krum averages ($f$ is the true attacker count, the authors' oracle) |
| `fedrep_head_epochs` | — | 1 | FedRep head epochs per round |

## 9.11 Presets

| File | Sets |
|---|---|
| `configs/cifar100_fedavg.yaml` | `method: fedavg`, data root, IID |
| `configs/cifar100_fedhep.yaml` | `method: fedhep`, `model: resnet9_multihead`, `local_epochs: 5`, `num_groups: 3`, IID |
| `configs/cifar100_fedhep_defended.yaml` | `method: fedhep_defended`, multi-head model, `alpha: 0.5`, `local_epochs: 5`, `rounds: 30` |

Every other model is a preset plus overrides. The exact overrides of every model in the report, with its name, are in `MODELS` in `scripts/make_benchmark.py`.

## 9.12 Sweep files and run names

A sweep (`configs/sweeps/*.yaml`) is every combination of a few labelled axes, for every seed:

```yaml
seeds: [42, 123, 7]
common: {run.rounds: 30}                         # applied to every run
axes:
  - gg15_a05: {data.num_clients: 15, data.alpha: 0.5, attack.count: 3}
  - clean: {}
    sign: {attack.kind: sign_flip}
  - fedhep: {config: configs/cifar100_fedhep.yaml}   # "config" picks the preset
    guard: {config: configs/cifar100_fedhep_defended.yaml, method: fedhep_plus, plus.signal: weights_critical}
```

- **Run names** join the labels: `gg15_a05__sign__guard_s42`. Later axes override earlier ones; command-line `--set` overrides everything.
- **Running:** `python scripts/sweep.py <file>`. Finished runs (with `metrics.json`) are skipped, so rerunning resumes.
- **On several GPUs:** `scripts/gpu_sweep.py <files...> --procs 1`.

**Prefixes used so far:**

| Prefix | Study | Machine | Chapter |
|---|---|---|---|
| `p2__` | Phase 2 benchmark | Mac | 6.4 |
| `p3__`, `p3b__`, `p3c__` | FedHEP+ and its variants | Mac | 6.5, 7.1 |
| `p4__`, `p4b__` | drill-down | Mac | 7.2 |
| `p5__` | classic rules | Mac | 7.3 |
| `ts__`, `n20__`, `n30__`, `a02__` (FedHEP+ rows) | follow-up diagnostics | Mac, Acer | 6.6 |
| `p6__`, `a02__` (rungs) | the ladder at D1 and D2 | Mac | 6.9 |
| `g1__`, `c2__` | screening signals; ALIE puzzle | GPU | 7.4 |
| `m6__` | backdoor recovery | Mac | 6.10 |
| `x6__` | 100-round durability | Acer | 6.10 |
| `g2__` | the ladder at D2 with the whole-model signals | GPU | 6.9 |
| `c5__`, `c6__` | backdoor recovery (30 rounds) and 100-round durability | GPU | 6.10 |
| `m7__` | stealth backdoor | Mac | 6.11 |
| `x8_` | mis-specified $f$ | Acer | 6.12 |
| `x9__` | FedHEP-Guard over 100 rounds against both backdoors | Acer | 6.10 |
| `x10_` | peer reference against the global median (Phase 7, refuted) | Acer | 7.5 |
| `x11_` | shared signal: union screen with the whole update minus the personal heads (Phase 8) | Acer | 7.6 |
| `x12__` | FedHEP-Guard with the shared signal, 100 rounds, both backdoors (Phase 8) | Acer | 7.6 |
| `x13_` | shared union screen against the union screen at 30 and 50 clients (Phase 8 at scale) | Acer | 8.3 |
| `x14_` | union screen with the high-side gate (`plus.high_gate: 20`) and its controls | Acer | 8.2 |
| `x15_` | union screen with the low-side gate of 6 and the high side at 20 | Acer | 8.2 |
| `x16_` | readmission: Phase 3b, a 5-round sentence, with and without probation; sleeper and on-off backdoors | Acer | 8.2 |
| `x17_` | fixes: 3 bad rounds in any 5, gate 6 / 20, both, the single-signal sentence; the rewind against late detection; a backdoor stopping after round 15 | Acer | 8.2 |
| `x18_` | reproducibility of XPU runs (`x18_det__`) and repeats of the same run on seed 7 (`x18_a05__…__rep1`–`rep4`) | Acer | 8.2 |
| `x19_` | FedHEP-Guard's rewind with the window and gate 6 / 20 against its parts; the shared signal (`guard_s*`); the isolation budget (`*_b15`); seeds 1–5 for `guard` and `guard_w5g6h20` (`acer_c23`); deterministic | Acer | 8.2 |
| `x20_` | does a backdoor grow after the attack stops: FedAvg, FedHEP, Defended FedHEP (`acer_c20`); FedAvg with 5 local epochs and FedHEP with 3 (`*_e5`, `*_e3`, `acer_c24`); deterministic | Acer | 8.2 |
| `x40_` to `x43_` | `h13`: seven conditions on new seeds; attackers that know the tests; a target owned by an honest client; 100 rounds (2027-01-01) | Acer | 12.9 |
| `gg15_`, `gg30_`, `gg50_` | large grid (10, 20 and 30% attackers, 8 models) | GPU | 6.13 |
| `gg<n>_a<α>__<condition>__<model>` | the benchmark (`bench_*.yaml`); shares the grid's names, so the grid's 20%-attacker runs are its cells | GPU | 6.1 |
| `gs_` | stealth backdoor beyond D1 | GPU | pending |
| `par__` | device parity | all three | 1.3 |

## 9.13 What a run records

Each run folder holds `config.yaml` (the full resolved configuration) and `metrics.json`:

| Field of `metrics.json` | Content |
|---|---|
| `name`, `method`, `seed`, `alpha`, `device` | what ran, and where |
| `attackers` | the attacker client ids |
| `client_label_stats`, `client_train_sizes` | each client's label mix and data size |
| `history[]` | per evaluated round: `pooled_acc`, `mean_client_acc`, `bottom10`, backdoor success `asr` (backdoor runs), per-head success `asr_heads` (where recorded), exit-guard results `guarded`, head-agreement results `head_agreement`, elapsed time |
| `final` | last-round accuracy (`pooled`), mean client accuracy, bottom-10%, per-client accuracy |
| `detection[]` | per round: flagged clients, precision, recall, F1, AUROC, false-isolation rate, isolated clients |
| `diagnostics[]` | per round (FedHEP family): scores, z, evidence, excluded and isolated clients, groups, gap ratio, rewind target |
| `resources` | seconds per round, total seconds, peak process and device memory |
