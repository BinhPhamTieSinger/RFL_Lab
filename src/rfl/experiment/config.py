"""The single place where experiment settings and their defaults are declared.

A YAML file overrides any subset. Unknown keys are an error, so a typo can't silently fall back to a default.
Defaults match the authors' CIFAR-100 Table 2 setup; the source of each is noted beside it."""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

from rfl.client.sgd import SGDSettings


@dataclass(frozen=True)
class DataConfig:
    dataset: str = "cifar100"            # "cifar100" or "synthetic" (tests only)
    root: str = "./data"
    train_subset: int | None = 10000     # authors' CIFAR100_DEFAULTS
    test_subset: int | None = 3000       # authors' CIFAR100_DEFAULTS
    num_clients: int = 15                # paper and code
    alpha: float | None = None           # Dirichlet alpha; None = IID. Paper regimes: None, 1.0, 0.5, 0.1, 0.05


@dataclass(frozen=True)
class RunConfig:
    rounds: int = 25                     # authors' recorded Table 2 runs (their runner's default is 20)
    eval_every: int = 5                  # authors' eval_interval; the last round is always evaluated
    seed: int = 42
    device: str = "auto"                 # auto: cuda, then xpu, then mps, then cpu
    output_dir: str = "outputs"
    deterministic: bool = False          # deterministic GPU kernels: a rerun on the same device type gives the
                                         # same numbers (cuDNN and atomics otherwise reorder float additions)


@dataclass(frozen=True)
class AttackConfig:
    kind: str | None = None              # None, "label_flip", "sign_flip", "gradient_ascent", "random_noise",
                                         # "backdoor", "alie", "min_max", "ipm", "min_sum", "fang_trim",
                                         # "poisonedfl", "xfed", "stealth_backdoor" (FedHEP servers; the last is
                                         # the backdoor blended toward the honest mean; rfl.attacks.adaptive),
                                         # "mixed" (several subgroups, see `mix`; FedHEP servers)
    knowledge: str = "colluders"       # coordinated attacks: colluders | omniscient
    alie_z: float = 1.0
    perturbation: str = "std"            # Min-Max direction: "std" (inverse std), "unit" (inverse unit vector of
                                         # the mean) or "sign" (inverse sign of the mean), Shejwalkar & Houmansadr
    ipm_epsilon: float = 0.5             # IPM (Xie et al.): attackers send -epsilon x the observed mean update
    rate: float = 0.0                    # each client is an attacker with this probability (authors' rule)
    count: int | None = None             # exactly this many attackers instead (overrides rate)
    stop_round: int = 0                  # FedHEP family: attackers train honestly after this round (0 = never)
    start_round: int = 0                 # FedHEP family: attackers train honestly before this round (sleeper)
    on_rounds: int = 0                   # FedHEP family, from start_round: attack on_rounds rounds, then train
    off_rounds: int = 0                  # honestly off_rounds rounds, and repeat (on-off attack; 0 = always on)
    placement: str = "random"            # grouped methods' initial groups: "random" (as drawn), "concentrated"
                                         # (all attackers in parent 0) or "spread" (attackers dealt round-robin)
    backdoor_target: int = 0             # class the stamped images are relabelled to; -1 (2027-01-01): the
                                         # class with the largest share of any honest client's images (owned_class)
    backdoor_fraction: float = 0.5       # share of an attacker's training images stamped and relabelled
    scale: float = 1.0                   # backdoor upload boost; > 1 is model replacement
    backdoor_hide: str = ""              # attacker adaptive to plus.class_energy (backdoor, stealth_backdoor):
                                         # "row" (shrinks its target row's change to its median row) | "head"
                                         # (sends the root head back unchanged) | "features" (adaptive to
                                         # fedhep.private_view: stamped images get the target class's features)
                                         # | "both" ("row" and "features" together) | "balanced" (adaptive to
                                         # plus.zero_sum too: as "row", and the other rows take what the target's
                                         # row lost) | "balanced_both" ("balanced" and "features" together) |
                                         # "clean_head" (adaptive to every test of the shared head: the root head
                                         # of an honest run, on a trunk that learned the backdoor under a fixed
                                         # head)
    repair_sum: bool = False             # attackers adaptive to plus.exact_sum (any attack that edits the upload):
                                         # they add one vector to every row of the root head so that its row sum is
                                         # what their training would have made it, and send the true batch counter
    trunk_only: bool = False             # the same attackers: the root head goes out as trained, only the rest of
                                         # the upload is edited (adaptive to every test of the shared head)
    fit_length: float = 0.0              # > 0, the same attackers: the edited trunk and root head are shortened to
                                         # this many times the length that training gave them (plus.length_test)
    backdoor_pattern: str = "square"     # trigger: "square" (white 3 x 3 corner) | "blend" (a fixed noise picture
                                         # mixed into the whole image at 15%; Blended, Chen et al., 2017)
    mix: tuple = ()                      # kind "mixed": attacker subgroups, each a dict of attack keys with its
                                         # own "kind", "count" and optional "start_round" (rfl.attacks.mixed);
                                         # the run's attacker count is the sum of the counts


@dataclass(frozen=True)
class FedHEPConfig:
    num_groups: int = 3                  # authors' num_clusters (parents)
    similarity_on: str = "full"          # what grouping compares: "full" flat update (authors) or "weights" only
    private_head_sent: bool = True       # True (every run until 2026-12-25): the server's rules and screens see
                                         # each client's private head. False: they do not (FedHEP keeps it at the
                                         # client); training and prediction are otherwise the same
    random_patches: float = 0.0          # > 0 (2026-12-26): honest clients paste a random square (any place, side
                                         # 2 to 8, random colour or noise) into this share of their training images
                                         # and keep the label (rfl.client.fedhep.paste_random_patches)
    exit_guard: bool = False             # evaluation only: also score with the depth-exit guard (rfl.defense.
                                         # exit_guard); the main metrics stay the unguarded ones
    head_agreement: bool = False         # evaluation only: also score with head-agreement inference (idea 9:
                                         # the personal heads overrule the ensemble when they agree against it)
    private_view: tuple = ()             # evaluation only: also score with private-view prediction: the root head
                                         # read through the first k principal directions of the client's own clean
                                         # features, plus its nearest images' vote, once for every k listed, e.g.
                                         # [24] (rfl.defense.private_view)


@dataclass(frozen=True)
class PlusConfig:
    """FedHEP+ (Phase 3); see rfl.defense.screening."""
    signal: str = "root_head"            # "root_head" (SCCF's signal) | "weights" (whole update minus BatchNorm)
                                         # | "critical" (most disputed layers) | "sign_align" (AlignIns MPSA)
                                         # | "probe_logits" | "head_gap" (outputs on a server probe set)
                                         # | "weights_critical" (either screen can flag: lower of the two z)
                                         # | "shared" (whole update without the personal heads, Phase 8)
                                         # | "shared_critical" (union of "shared" and "critical")
    probe_size: int = 200                # probe images for the output signals (FLTrust-style root set)
    critical_k: int = 5                  # "critical" signal: most disputed shared layers screened per round
    sign_topk: float = 0.3               # "sign_align" signal: share of largest coordinates compared (AlignIns)
    reference: str = "mean_direction"    # "mean_direction" (SCCF's) | "median" | "peer" (Phase 7: each client
                                         # against the median of the clients holding the most similar classes)
    peer_share: float = 0.333            # "peer": share of the other clients used as a client's peers
    shadow_reference: str = ""           # also score against this reference and log it, without acting
    high_gate: float = 0.0               # two-sided: z far ABOVE the others counts only in rounds whose gap ratio
                                         # reaches this (0: same as gap_gate). Report 8.2: backdoor attackers sit
                                         # low; colluding ALIE / Min-Max high, in rounds with gap ratios of 30-130
    z_cut: float = 2.5                   # leave a client out this round when its robust z < -z_cut
    evidence_cut: float = 1.5            # isolate for good when its running z falls below -evidence_cut
    evidence_decay: float = 0.7
    regroup: bool = False                # regroup clients by weight-update similarity (else random groups)
    readmit: bool = False                # keep scoring isolated clients; readmit when evidence > -evidence_cut/2
    sentence: int = 0                    # > 0: an isolated client comes back after this many rounds, evidence
                                         # reset (literature review Part 2, experiment 4); not with readmit/rewind
    max_strikes: int = 2                 # with sentence: the isolation that makes this many is permanent
    probation_patience: int = 0          # with sentence: patience for a returned client (0: isolation_patience)
    sentence_single: bool = False        # with sentence and a union signal: only clients flagged by one signal
                                         # serve a sentence; two-signal clients (both signals below
                                         # -evidence_cut in one of their last 5 rounds) are isolated for good
    isolation_window: int = 0            # > 0: isolate after isolation_patience bad rounds within the client's
                                         # last isolation_window rounds, not in a row (8.2: on-off attacks)
    max_excluded: float = 1.0            # never leave out more than this fraction of clients in a round
    population: str = "kept"             # yardstick for z: "kept" clients or "all" not banned (isolated too)
    drill_down: bool = False             # Phase 4: flag parents whose mean update is out of line, then check
    group_cut: float = 2.0               # (parent z vs random same-size groups); members then face drill_cut
    drill_cut: float = 1.0
    drill_mode: str = "exclude"          # "exclude" (Phase 4 v1) | "evidence" (4b: member alignment -> evidence)
    min_group: int = 2                   # parents with fewer eligible members are not checked
    mad_floor: float = 0.0             # absolute cosine-score scale floor; 0 preserves previous runs
    relative_floor: float = 0.1
    isolation_patience: int = 1        # consecutive z < -evidence_cut, also requiring EMA below cut
    exclusion_patience: int = 1        # consecutive z < -z_cut before temporary exclusion
    two_sided: bool = False            # also act on z far above the others (colluders too close to the reference)
    gap_gate: float = 0.0              # > 0: bad evidence only in rounds whose scores split (max gap / median gap)
    global_rule: str = "sccf"          # Global step over kept clients: "sccf" (trust-weighted mean) | "arc_nnm_tm"
    global_f: int = 3                  # f for arc_nnm_tm before screening; reduced by the clients excluded
    global_f_fixed: bool = False       # keep f at global_f after exclusions (ALIE puzzle, candidate c)
    global_f_floor: float = 0.0        # f never falls below ceil(global_f_floor * global_f) after exclusions
    isolation_budget: float = 0.0      # > 0: at most ceil(isolation_budget * global_f) clients isolated at once;
                                       # when more are due, the lowest evidence goes first (report 8.2)
    rewind: str = "none"               # H8: when a client is isolated, rewind the shared model to before its first
                                       # suspicious round: "none" | "trunk" | "trunk_root" (trunk and root head) |
                                       # "all" (every shared coordinate, personal heads included)
    rewind_window: int = 10            # Global models kept for the rewind (one per round)
    rewind_agree: bool = False         # union signals: rewind only for newly isolated two-signal clients (8.2)
    handover_round: int = 0            # > 0: after this round the screen hands over (2026-12-17); clients isolated
                                       # so far stay isolated, everyone else starts again with zero evidence
    handover_to: str = "plus"          # "plus": FedHEP+'s screen and Global step from then on (root-head
                                       # signal, one-sided, no gate, patience 1, SCCF, no rewind) | "exclude_only":
                                       # the same screen, but nobody new is isolated; a client is left out of any
                                       # round where its z < -z_cut | "plus_keep": as "plus", but the evidence
                                       # carries on and the rewind stays | "union": the strict screen goes on and
                                       # FedHEP+'s screen is added with its own evidence; either can act
    shadow_isolated: bool = False      # log only (2026-12-17): keep scoring isolated clients after isolation,
                                       # against the kept clients' reference and spread and this round's gates,
                                       # with their evidence carried on; nothing they send is used
    permanent: str = "union"           # who is isolated for good: "union" (the union evidence, as before) |
                                       # "both" (2026-12-21): only clients each signal's own evidence isolates;
                                       # the union evidence then only leaves clients out round by round
    transient_cut: float = 0.0         # > 0: also leave out this round any client whose union evidence is below
                                       # -transient_cut (2026-12-21: attackers out of about 80% of their rounds)
    clip_median: bool = False          # scale the kept updates down to their median norm before the Global step
                                       # (FLAME's and AlignIns's clipping after filtering)
    cycle_defend: int = 0              # > 0 (2026-12-22): a cycle of cycle_defend rounds in which the screen may
    cycle_quiet: int = 0               # isolate, then cycle_quiet rounds in which it may not; then every isolated
                                       # client comes back and everyone's evidence restarts from zero
    cycle_quiet_mode: str = "exclude"  # quiet rounds: "exclude" (the screen still scores and leaves clients out
                                       # round by round; its z trail feeds a later rewind) | "off" (nobody scored)
    class_energy: float = 0.0          # > 0 (2026-12-24; 4 is the calibrated cut): the shared-target test flags
                                       # the clients that push the same class row of the root head, when its ratio
                                       # is above this (rfl.defense.shared_target); flagged clients are left out
                                       # that round. Works beside any signal, or alone with signal "none"
    class_energy_patience: int = 2     # flagged rounds (in total, not in a row) after which a client is isolated
    zero_sum: float = 0.0              # > 0 (2026-12-26; 0.05 is the calibrated cut): also flag clients whose root
                                       # head changes do not add up over the classes as cross-entropy training
                                       # makes them (rfl.defense.shared_target.zero_sum_gap); same patience, needs
                                       # nothing else, works beside any signal or alone
    undo_test: bool = False            # True (2026-12-26): from round 2 on, also flag clients whose root-head
                                       # change points against the head the round started from (cosine below 0 on
                                       # average so far), as reversed updates do; no constant, same patience
                                       # (rfl.defense.shared_target.head_agreement)
    peer_test: float = 0.0             # > 0 (2026-12-26; 0.5 is the calibrated cut): also flag clients whose
                                       # images do not look like those of the other clients that teach the same
                                       # classes, on average over the rounds so far below this share of the median
                                       # client; same patience (rfl.defense.shared_target.peer_agreement)
    undo_cut: float = 0.0              # the undo test's cut as a share of the median client's mean (0: below zero)
    tests_from: int = 1                # first round of the undo and peer tests (undo never before round 2): in the
                                       # first rounds the rows of classes with one or two images are noise, and
                                       # honest clients with many of them look like label flippers (2026-12-26)
    peer_from: int = 0                 # first round of the peer test alone (0: tests_from)
    undo_weighted: bool = False        # the undo test's score is the slope of the client's agreements on the
                                       # group's median agreement over all rounds (honest: near 1, sign flip: near
                                       # -1): late rounds in which the group itself has no direction hardly count
                                       # (2026-12-27); undo_cut is then the limit itself
    own_test: bool = False             # True (2026-12-27): from tests_from on, also flag clients whose change of
                                       # the root head points against their own earlier ones (cosine to the sum of
                                       # their unflagged changes, each of length 1, below own_cut): a client's
                                       # images stay the same, so a reversal is an attack that has started
    own_cut: float = 0.0
    own_jump: float = 0.0              # > 0 (2026-12-27; 1.5): the own-past test also flags a client whose change
                                       # is this many times longer than the longest of its last 10 unflagged ones;
                                       # training on the same images makes it shorter over time (honest clients:
                                       # at most 1.42 in 107,780 client-rounds of 100-round runs)
    own_after: int = 0                 # > 0 (2026-12-27; 20): after this round clients are compared with their own
                                       # past instead of with each other: the undo and peer tests stop, and the
                                       # shared-target test flags only clients whose share of the class is new
                                       # (0.15 above their own highest of their last 10 unflagged rounds). In 252
                                       # logged runs those tests isolated 920 attackers up to round 20 and only
                                       # honest clients (13) after it
    first_rounds: float = 0.0          # > 0 (2026-12-27; 2.3): once, after round 4, the shared-target test also
                                       # looks at the first four rounds together. In a class whose average ratio is
                                       # above this cut it isolates the clients with an average excess of 0.06 or
                                       # more whose changes of that class's row agree (cosine 0.4 or more). For
                                       # backdoors with few relabelled images. Recorded average ratios: 18 weak
                                       # backdoors 2.48 or more, 33 runs without an attack 2.08 or less
    first_follow: float = 0.0          # > 0 (2026-12-27; 0.3): after such an isolation, up to round own_after, a
                                       # client with an excess of 0.15 or more in the caught class is flagged if
                                       # its change of that row agrees by this cosine with those of the isolated
                                       # clients. Without it the attackers that the check misses can be too few
                                       # for class_energy to see
    exact_sum: float = 0.0             # > 0 (2026-12-31; 0.2): the exact form of zero_sum, in its place. The row
                                       # sum of an upload that comes out of training is known in advance: weight
                                       # decay over its own number of steps (from its batch counter). Flags an
                                       # upload that is off by more than this share of the expected change; honest
                                       # clients: at most 0.02 (rounding; they must train the head in float32), a
                                       # sign flip: 2 or more (rfl.defense.shared_target.sum_error)
    acquit: bool = False               # True (2026-12-31): class_energy does not flag a client whose row of the
                                       # caught class looks more like the outsiders' rows than like the other
                                       # accused: an honest owner of the attacked class (split_members)
    own_recent: bool = False           # True (2026-12-31): own_test's direction must oppose the client's last 10
                                       # unflagged rounds as well as its whole past: honest clients turn slowly
    flag_window: int = 0               # > 0 (2026-12-31; 10): a flag that many rounds old no longer counts
    release: int = 0                   # > 0 (2026-12-31; 10): a client isolated by the tests of the shared head
                                       # comes back after this many rounds, on trial: the next flag isolates it for
                                       # twice as long, the undo and peer tests stay on for it after own_after, and
                                       # no class counts as its usual one. Not for those isolated by first_rounds
    trigger_scan: float = 0.0          # > 0 (2027-01-01; 10): also flag clients whose trunk reacts to the same
                                       # small square on noise images with the same class, both this many standard
                                       # deviations above the median client (rfl.defense.trigger_scan). Reads the
                                       # trunk, needs no data; for attackers that send a clean root head
    length_test: float = 0.0           # > 0 (2027-01-01; 5): also flag clients whose change of the trunk or of the
                                       # root head is this many times longer than the median client's (honest: at
                                       # most 2.9; rfl.defense.trunk_tests)
    trunk_test: float = 0.0            # > 0 (2027-01-01; 0.2): rounds 1 to 10, also flag clients whose change of
                                       # the trunk agrees with the others' (mean cosine) by less than this share
                                       # of the median client's agreement (rfl.defense.trunk_tests)


@dataclass(frozen=True)
class RobustConfig:
    """Phase 5: an established rule in FedHEP's Global step; see rfl.server.robust_fedhep_server."""
    rule: str = "median"                # "median" | "trimmed_mean" | "bulyan" | "flame" | "fltrust" | "arc_nnm_tm"
    assumed_attackers: int = 3           # f for trimmed mean (trimmed per side) and Bulyan
    flame_lambda: float = 0.001          # FLAME's noise factor for image classification
    flame_on: str = "models"             # FLAME's cosine distances on "models" (paper's equations) or "updates"
    root_size: int = 100                 # FLTrust's root set (paper default)
    momentum: float = 0.0                # worker momentum beta over rounds, applied before the rule (0 = off)


@dataclass(frozen=True)
class BaselineConfig:                    # authors' METHODS params in src/baselines/experiment_configs.py
    fedprox_mu: float = 0.01
    ditto_lambda: float = 0.05
    krum_selected: int = 3               # m: updates Multi-Krum averages
    fedrep_head_epochs: int = 1


@dataclass(frozen=True)
class ExperimentConfig:
    name: str = "experiment"
    method: str = "fedavg"               # key in rfl.experiment.registry.METHODS
    model: str = "resnet9"
    data: DataConfig = field(default_factory=DataConfig)
    train: SGDSettings = field(default_factory=SGDSettings)
    run: RunConfig = field(default_factory=RunConfig)
    fedhep: FedHEPConfig = field(default_factory=FedHEPConfig)  # read by "fedhep" and "fedhep_defended"
    attack: AttackConfig = field(default_factory=AttackConfig)
    plus: PlusConfig = field(default_factory=PlusConfig)          # read only by "fedhep_plus"
    robust: RobustConfig = field(default_factory=RobustConfig)    # read only by "fedhep_robust"
    baseline: BaselineConfig = field(default_factory=BaselineConfig)


_SECTIONS: dict[str, type] = {"data": DataConfig, "train": SGDSettings, "run": RunConfig, "fedhep": FedHEPConfig,
                              "attack": AttackConfig, "baseline": BaselineConfig, "plus": PlusConfig,
                              "robust": RobustConfig}


def _build(cls: type, values: dict[str, Any], where: str) -> Any:
    known = {f.name for f in fields(cls)}
    unknown = set(values) - known
    if unknown:
        raise ValueError(f"Unknown setting(s) in {where}: {sorted(unknown)}. Allowed: {sorted(known)}")
    kwargs = {
        k: _build(_SECTIONS[k], v or {}, f"{where}.{k}") if cls is ExperimentConfig and k in _SECTIONS else v
        for k, v in values.items()
    }
    defaults = {f.name: f.default for f in fields(cls)}
    for k, v in kwargs.items():
        if isinstance(defaults[k], int | float) and not isinstance(defaults[k], bool) and isinstance(v, str):
            raise ValueError(f"{where}.{k} must be a number, got the text {v!r} (YAML reads 1e9 as text; "
                             "write 1.0e+9)")
    return cls(**kwargs)


def load_config(path: str | Path | None = None, overrides: dict[str, Any] | None = None) -> ExperimentConfig:
    raw: dict[str, Any] = {}
    if path is not None:
        raw = yaml.safe_load(Path(path).read_text()) or {}
    for dotted, value in (overrides or {}).items():
        node = raw
        *parents, last = dotted.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[last] = value
    return _build(ExperimentConfig, raw, "config")


def to_dict(cfg: ExperimentConfig) -> dict[str, Any]:
    return dataclasses.asdict(cfg)
