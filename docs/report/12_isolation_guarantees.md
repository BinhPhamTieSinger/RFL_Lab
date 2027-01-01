# 12. Can an honest client be isolated? The proof, checked, and what we built from it

A note of 31 December 2026 asks whether the five tests of the leading model `h9` can ever remove an honest client ([`honest-isolation-proof.pdf`](../notes/honest-isolation-proof.pdf), 12 pages). Its answer is yes. This chapter checks the note against the code, the logged runs and real uploads, and describes the model that came out of it, `h13`.

**In short**

- The note is correct in its calculations. One sentence is too strong, one assumption does not match the logs, and its best result is stronger than it says (12.1).
- That result, an exact identity for the row sum of the shared head, becomes a test that cannot flag an honest client and that catches every upload edited after training in round 1, sign flips included (12.2).
- The honest clients that `h9` did lose were owners of the attacked class. A new rule acquits them (12.3).
- While checking, we found three attacks that beat `h9` or the first version of `h13`: a backdoor behind a clean head (66% success, nobody flagged), noise with a repaired row sum (the model breaks and the tests then turn on the honest clients), and edits of the trunk alone. Three tests of the trunk answer them (12.6, 12.7).
- Everything new here was run on a cloud CPU with one to four seeds. The runs that decide are queued (12.9). Until they are in, `h9` stays the leading model and `h13` its candidate successor.

## 12.1 Is the note correct?

| Claim of the note | Verdict | How we checked |
|---|---|---|
| At most $\lfloor (n-1)/2 \rfloor$ clients are ever isolated (Theorem 2) | correct for finite uploads | read against the code; the note is also right that `h12` could exceed it (repaired) |
| The row sum of an honest head change is known exactly (Lemma 4) | **correct, and more useful than stated** | 50 real clients, ResNet-9, CIFAR-100: relative error at most $1.4 \cdot 10^{-4}$ |
| Honest clients can fail each of the tests (Propositions 8 to 13) | correct | the class-owner case is what happened in our runs: 6 isolations in 108 runs, two clients of one draw with 50 clients |
| With unbounded noise every honest client is isolated in the end (Theorem 14) | correct as mathematics | recomputed; the noise in our logs is not of this kind (12.4) |
| Bounded noise is safe (Theorem 16) | correct as mathematics | it assumes a fixed mean direction; ours turns (12.4) |
| "A zero false-flag rate needs bounded honest variation" (Theorem 18c) | **too strong** | its own Theorem 23 is a test with zero false flags and no assumption on the variation. True only for tests whose score moves with the noise |
| Thresholds that grow like $\sqrt{\ln t}$ keep honest clients safe forever (Theorem 27) | correct | Table 4 recomputed, all twelve values we checked agree |
| How often classes have large owners (Table 1) | correct | six of fifteen rows recomputed, and by simulation |
| Corrected undo test | not adopted | the note's own trial lost two more honest clients and two attackers under sign flip; 12.2 makes the correction unnecessary |

The note's rates come from a toy model with synthetic features. In it only the shared-target test isolates honest clients; in the real runs the undo test did so as well. The note also says that the logs of the rented cards are not kept. They are (1,384 runs), and 12.4 uses them.

## 12.2 The exact row sum

**Question.** Is this upload what training produces, or was it edited afterwards?

**Why it works.** For one image with features $h$, label $y$ and predicted probabilities $p$, the gradient of row $c$ of the head is $(p_c - y_c)\,h$. Over the classes this adds up to zero, for every image and every label. So training never changes the sum of the rows; only weight decay does, and it shrinks every entry by the same known factor:

$$\sum_c \Delta W_{ic} = (\varphi_i - 1)\,\sigma, \qquad \sigma = \sum_c W_c, \qquad \varphi_i = \varphi(K_i, \eta)$$

- $\Delta W_{ic}$: change of row $c$ of client $i$'s shared head; $W$: the head the server sent.
- $K_i$: the client's number of training steps. It is in the upload already: the counter of the BatchNorm layers.
- $\eta$: the round's learning rate. $\varphi$ follows from the optimizer's rule (`decay_left`).

**Score and limit.**

$$e_i = \frac{\big\lVert \sum_c \Delta W_{ic} - (\varphi_i - 1)\sigma \big\rVert}{\lVert (\varphi_i - 1)\sigma \rVert + 0.001\,\lVert \Delta W_i \rVert} > 0.2 \;\Rightarrow\; \text{flagged}$$

The old zero-sum test compared with the median client and divided by the length of the whole change. That hides small errors: a sign flip multiplies the row sum by $-1.5$, but the row sum is less than 1% of the change. Dividing by the expected row sum shows it.

**Prior work (corrected on 2027-01-01, night).** That the gradients of the rows of a softmax head add up to zero is textbook knowledge, and it has been used to test uploads: [OWC-FL](https://doi.org/10.54939/1859-1043.j.mst.csce10.2026.59-70) (Ha et al., 25 December 2026; not read in full) rejects updates whose output-layer columns do not add up to zero, for training without regularisation of that layer. An earlier version of this page said that no such work was found. What our version adds, as far as the abstract shows: it is exact under weight decay and momentum, and weight decay makes it stronger. Without it a reversed upload still adds up to zero ($-1.5 \cdot 0 = 0$); with it the expected sum is known and not zero, so reversed and scaled uploads miss it.

**Not only FedHEP.** In plain FedAvg with a small CNN, a small vision transformer and ResNet-9, honest clients stayed at or below 0.0003 and reversed, scaled or boosted uploads were at 0.39 or more (limit 0.2; one seed, log of 2027-01-01, night).

![Exact row sum, acquittal, drift, clean head](../figures/isolation_proof.png)

*Figure. (a) The old zero-sum score of 40 honest clients and of ten attackers, trained on a backdoor or edited after training. (b) The exact score of the same uploads. (c) Clients accused of pushing the attacked class: does their row resemble the outsiders' or the other accused's? (d) The lowest own-past score of any honest client, by round. (e) An attacker with a clean head. (f) The trigger scan.*

| Upload (50 clients, round 1, real training) | Old score, limit 0.05 | Exact score, limit 0.2 |
|---|---|---|
| 40 honest clients | 0.0000 to 0.0044 | **0.00006 to 0.00014** |
| Backdoor (trained on wrong data, not edited) | 0.0000 to 0.0041 | 0.00008 to 0.00014 |
| Sign flip | 0.007 to 0.010, **not flagged** | **1.6 to 2.0, flagged** |
| Upload boosted twofold | 0.0002 to 0.004, not flagged | 0.56 to 0.77, flagged |
| Target row shrunk | 0.40 to 0.61 | 51 to 150 |
| Random noise, ALIE | 0.9 to 8.5 | 670 to 2,100 |

- **An honest client cannot be flagged,** whatever its data and whatever the others do, up to rounding, as long as it runs the prescribed training: SGD with momentum and weight decay on a cross-entropy loss. Noise added for privacy or a proximal term would break the identity and would need a formula of their own. The rounding is small: from the logs of 100-round runs on NVIDIA and Intel cards, at most 0.022 (1,880 client-rounds with 15 clients).
- **It needs no other client,** so it works in round 1 and with any number of attackers.
- **It cannot see poisoned data.** An attacker that trains normally on wrong data satisfies the identity as well. This is a limit in principle: such an attacker runs the honest program.
- **An attacker that knows it can repair the sum** (`attack.repair_sum`). Sign flip with a repaired sum gave each attacker the correct sum again; the undo test then flagged all three in rounds 3 and 4 and they were out after round 4 (15 clients, one seed). Min-Max and noise with a repaired sum are in 12.7.
- **Clients must train the head in 32-bit precision.** With 16-bit training on the CPU the rounding reached 1.3 and seven clients, five of them honest, were flagged in round 1.

The undo test keeps its role only for attackers that repair the sum. Its limit goes back to zero (`plus.undo_cut: 0`), where one honest client-round in 71,564 fell below it.

## 12.3 Honest owners of the attacked class

**What went wrong.** The shared-target test flags clients that push the attacked class unusually hard. An honest client that owns a third of that class's images does the same. The note calls it framing (Proposition 11). It gave nine of the twelve flags behind the six isolations; the undo test gave the other three.

**The new rule** (`plus.acquit`). Compare the direction of the accused client's row with two groups:

$$\text{accused if}\quad \cos\big(D_{ic},\, \textstyle\sum_{j \in A \setminus i} x_{jc} D_{jc}\big) - \cos\big(D_{ic},\, \sum_{j \notin A} w_{jc} D_{jc}\big) > 0.1$$

- $A$: the clients with an excess in the caught class $c$; $x$, $w$, $D$: excess, weight and centred row direction as in the shared-target and peer tests.
- An attacker relabels images of all classes, so its row looks like the other attackers' rows. The honest owner teaches what everybody else calls class $c$.

**Trial on the cases that need it.** Short runs in which the attacked class is one that an honest client owns (alpha 0.1, cloud CPU, three rounds each):

| Clients, seed | Honest owner's images of the class | Attackers out | Honest clients out |
|---|---|---|---|
| 30, seed 11 | 42 | 6 of 6 after round 2 | 0 |
| 30, seed 12 | 102 | 6 of 6 after round 3 | 0 |
| 30, seed 13 | 79 | 6 of 6 after round 2 | 0 |
| 50, seed 11 | 40 | 10 of 10 after round 2 | 0 |
| 50, seed 12 | 37 | 10 of 10 after round 2 | 0 |
| 50, seed 13 | 61 | 9 of 10 after round 2 | 0 (one flagged once) |
| 50, seed 14 | 69 | all 10 flagged in round 1, run stopped | 0 flagged |

The old rule would have accused these owners: they passed its excess limit in every run. The limit 0.1 was set after the seed-13 flag, at which it stood at 0. Over all these rounds the difference of the two likenesses was at most 0.03 for the 25 honest cases, and above 0.1 for 215 of the 223 attacker cases (figure, c).

## 12.4 Honest clients turn slowly

The note leaves open whether honest updates are noisy around a fixed direction or not. The logs of 912 honest client-runs over 100 rounds answer it: **neither**. The own-past score of the median client rises, but some clients turn away from their early rounds steadily: one falls from 0.71 in round 15 to 0.06 in round 96 (30 clients, no attack, Acer). The lowest score of all is 0.49 up to round 5 and 0.05 in the last 20 rounds. The limit is 0. Nobody crossed it in 100 rounds, but in longer training somebody will.

The own-past test therefore asks both pasts (`plus.own_recent`): the change must point against the client's whole past **and** against its last ten rounds. This can only flag fewer honest clients. A sudden attacker opposes both.

## 12.5 No isolation is for ever

- **Old flags expire** (`plus.flag_window: 10`): two flags count only when they are less than ten rounds apart.
- **Isolated clients come back on trial** (`plus.release: 10`): after 10 rounds the client returns; one flag sends it out again for 20, then 40, and so on. On trial it also answers to the undo and peer tests, which otherwise stop after round 20.

A wrongly isolated client loses 10 rounds instead of the rest of the training. An attacker returns at most $\log_2(T/10 + 1)$ times in $T$ rounds, three times in 100, and is left out of every round in which it is flagged. One trial (label flip, 15 clients, release after 5 rounds instead of 10, 24 rounds): the three attackers were out after round 4, came back in rounds 10 and 21, and were flagged in the very round they came back, by the peer test and, after round 20, by the undo test. They took part in no round after the fourth. No honest client was flagged.

Two kinds stay out: clients isolated by the check over the first four rounds (weak backdoors) and by the trunk agreement, because no later round would show them again.

## 12.6 An attacker with a clean head, and the trigger scan

All tests so far read the shared head. An attacker can train twice: once honestly, to get a clean head, and once on poisoned data with the head held fixed, so that the trunk learns the backdoor. It uploads the poisoned trunk with the clean head (`attack.backdoor_hide: clean_head`). To every test of the head it **is** an honest client. The idea of poisoning the encoder and leaving the classifier alone is known from [BapFL, 2024](https://doi.org/10.1145/3649316) (not read in full).

**What it does** (15 clients, 3 attackers, one seed, cloud CPU, 20 rounds): the five tests of the head flagged nobody, and backdoor success rose to 1.0, 8.6, 38.2 and **66.4%** at rounds 5, 10, 15 and 20, with a normal accuracy (46.4%). Random patches in the honest clients' own training, a cheap remedy, did not help: 62.8% at round 20.

**The trigger scan** (`plus.trigger_scan: 15`). The server shows every uploaded trunk four images of smooth noise, each with one small square: 3 × 3 pixels, 81 places, 8 colours, 648 squares in all. It records how much each square raises each class under the shared head, in units of the client's own standard deviation, minus the median client's value. The batch-norm statistics are the median client's for everybody: they are not weights, and an attacker could otherwise set its own so that nothing shows (a reversed upload did so by accident in our trial). If two clients react to the same square with the same class by more than 15, both are flagged.

**What it found.** On stored uploads of undefended runs with 15 clients the attackers reached 15 to 59 and honest clients at most 11; no pair of honest clients shared more than 7.6 (figure, f). In a run with all tests of `h13` switched on, the three clean-head attackers were flagged in rounds 1 and 2 (55 and 46 against a limit of 15) and isolated, no honest client was flagged, and backdoor success stayed at 0.3 and 0.4% at rounds 5 and 10. With 50 clients (one round, backdoor in the head) six of ten attackers were above the limit; the strongest honest client reached 15.8 alone and the strongest honest pair 11.0, so the margin is thinner there. The signal fades once the shared model carries the backdoor itself, because then every client reacts: in an undefended run it had dropped to 15 to 20 by round 5. The scan has to run from the start.

- It needs no real images, and it is not told the trigger or the target.
- It finds what is on its list: solid squares of about this size. A trigger spread over the whole image is not covered.
- Reacting to small patches as a sign of a backdoor is known: [One-Pixel Signature, ECCV 2020](https://doi.org/10.1007/978-3-030-58583-9_20) (not read in full), [Neural Cleanse, IEEE S&P 2019](https://doi.org/10.1109/sp.2019.00031) (not read in full). In federated learning, [trigger inversion against backdoors with non-IID clients, IEEE TDSC 2026](https://doi.org/10.1109/tdsc.2026.3687550) (not read in full) goes in the same direction, and [a backdoor through the shared feature extractor, IJCNN 2026](https://doi.org/10.1109/ijcnn69854.2026.11729989) (not read in full) looks close to our clean-head attack. Both have to be read before any claim of novelty; what may be ours is asking whether several clients share the reaction.

## 12.7 Attackers that edit the trunk

The exact row sum protects the head. An attacker that knows it can repair the sum, or leave the head as trained and edit only the trunk (`attack.trunk_only`). Two simple tests answer the crude forms:

| Test | Score | Limit | Honest clients | Attackers |
|---|---|---|---|---|
| Length (`plus.length_test: 5`) | length of the change of trunk or head ÷ median client's | above 5 | at most 2.9 (about 5,500 client-rounds) | noise (standard deviation 2): 128 to 307 |
| Trunk agreement (`plus.trunk_test: 0.2`), rounds 1 to 10 | cosine between the client's change of the trunk and the sum of the others', mean over the rounds, ÷ median client's | below 0.2 | at least 0.46 (about 1,480 client-rounds) | reversed: −1.2 to −1.3; noise: 0.00 |

- **Why the length comes first.** Noise with a repaired row sum passed every test of the head in round 1 and broke the model. In rounds 2 to 4 the tests then compared honest clients on a broken model and isolated **seven honest clients and no attacker** (15 clients, one seed). Now the tests of what training cannot produce run first, and what they flag takes no part in the round. In the repeated run the length test flagged all three attackers in rounds 1 and 2, they were isolated, and no honest client was flagged.
- **What the trunk test does.** Reversed trunk with the trained head (15 clients, one seed): without the test nobody was flagged and accuracy was 21.2 and 27.4% at rounds 5 and 10, against 25.3 and 35.3% in the run whose attackers were removed. With the test all three were flagged in rounds 1 and 2 and isolated. Noise at twice the normal length, which passes the length test, was caught the same way.
- **A test we dropped.** Batch normalisation ties the growth of the filters to the training steps, which gives another score that a reversed upload fails. With 50 clients it flagged two honest clients with few images in round 2 (scores −0.35 and −0.01 of the median). It is not in the code.
- **What still passes.** Min-Max with a repaired row sum stayed inside for the five rounds we ran, with no visible harm (accuracy 25.4% at round 5, the clean-head run 25.3%). Bounded edits of this kind are left to the robust mean of the trunk.

## 12.8 The model `h13`

| Step | `h9` | `h13` |
|---|---|---|
| Edited uploads | zero sum against the median client (0.05) | length (5), exact row sum (0.2), trunk agreement (0.2); these run first |
| Undo test | below 15% of the median client | below zero |
| Shared target | all clients with an excess | without acquitted owners |
| Own past | whole past | whole past and last ten rounds |
| Weak backdoors | – | check over the first four rounds (from `h12`) |
| Backdoor in the trunk | not read | trigger scan |
| Isolation | two flags, for good | two flags within ten rounds; back on trial after 10, 20, 40 rounds |

```yaml
plus.length_test: 5
plus.exact_sum: 0.2      # in place of plus.zero_sum
plus.trunk_test: 0.2
plus.undo_cut: 0
plus.acquit: true
plus.own_recent: true
plus.flag_window: 10
plus.release: 10
plus.trigger_scan: 15
plus.first_rounds: 2.3
plus.first_follow: 0.3
```

**How likely is a wrong isolation now?** Three kinds of test, three answers:

| Tests | Can an honest client fail? |
|---|---|
| Exact row sum | No, whatever its data. Only rounding can, and it was at most a tenth of the limit |
| Length, trunk agreement, undo, trigger scan | Possible in principle. Closest honest values so far: length 2.9 (limit 5), agreement 0.46 (limit 0.2), scan 11.0 for a pair (limit 15). Undo: one client-round in 71,564 below zero. An isolation by trunk agreement is for good |
| Shared target, peers, own past, first rounds | Possible. These see poisoned data, and data can be unusual without being poisoned. Two flags within ten rounds are needed, and the isolation ends after ten rounds, except for the check of the first rounds |

**The draw that cost `h9` its honest clients** (50 clients, alpha 0.1, seed 3, backdoor). All six honest isolations of `h9` come from this draw: clients 15 and 34, which own much of the attacked class. In `h13` all ten attackers were flagged in rounds 1 and 2 and isolated after round 2; no honest client was flagged in the four rounds decided so far (cloud CPU). A run without an attack (15 clients, 30 rounds) had no flag at all.

## 12.9 What is known, and what is not

- **Known on real logs:** the rounding of the exact row sum on two kinds of GPU, the drift of honest clients, the source of every honest isolation.
- **Known from short CPU runs:** everything else in this chapter.
- **Not known:** accuracy of `h13` against `h9` over full runs, the trial rule after round 20, the trigger scan on a clean run of 100 rounds, any second data set.
- **Queued on the Acer:** `acer_c40a`, `acer_c40b` (seven conditions, five seeds, 50 runs), `acer_c41a`, `acer_c41b` (attackers that know the tests, 21 runs), `acer_c42` (honest owners of the attacked class, 50 clients, 10 runs), `acer_c43` (100 rounds, 15 runs). Predictions P286 to P297.

**Wording for a paper.** Not "honest clients are never isolated". Instead: "an exact test that no honest client can fail, whatever its data; statistical tests for poisoned data, whose false isolations are rare and temporary; and at most $\lfloor (n-1)/2 \rfloor$ clients out at any time."
