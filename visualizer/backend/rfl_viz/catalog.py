import math
from pathlib import Path

from rfl.experiment.config import load_config, to_dict
from rfl.experiment.registry import METHODS

LAB = Path(__file__).resolve().parents[3]
DEFAULTS = {
    "data.root": str(LAB.parent / "Paper_Reproduction/data"),
    "data.train_subset": 600,
    "data.test_subset": 300,
    "data.num_clients": 6,
    "train.local_epochs": 1,
    "run.rounds": 1,
    "run.eval_every": 1,
    "run.device": "cpu",
}
OPTIONS = {
    "data.dataset": ["cifar100", "synthetic"],
    "run.device": ["cpu", "auto", "mps", "cuda", "xpu"],
    "attack.kind": [
        None,
        "label_flip",
        "sign_flip",
        "gradient_ascent",
        "random_noise",
        "backdoor",
        "alie",
        "min_max",
        "ipm",
        "min_sum",
        "fang_trim",
        "poisonedfl",
        "xfed",
        "stealth_backdoor",
    ],
    "attack.perturbation": ["std", "unit", "sign"],
    "attack.placement": ["random", "concentrated", "spread"],
    "attack.knowledge": ["colluders", "omniscient"],
    "plus.signal": ["root_head", "weights", "critical", "sign_align", "probe_logits", "head_gap",
                    "weights_critical", "shared", "shared_critical"],
    "plus.reference": ["mean_direction", "median", "peer"],
    "plus.shadow_reference": ["", "mean_direction", "median", "peer"],
    "plus.handover_to": ["plus", "exclude_only"],
    "plus.population": ["kept", "all"],
    "plus.drill_mode": ["exclude", "evidence"],
    "plus.global_rule": ["sccf", "arc_nnm_tm"],
    "plus.rewind": ["none", "trunk", "trunk_root", "all"],
    "fedhep.similarity_on": ["full", "weights"],
    "robust.rule": ["median", "trimmed_mean", "bulyan", "flame", "fltrust", "arc_nnm_tm"],
    "robust.flame_on": ["models", "updates"],
}
FEDHEP_ONLY_ATTACKS = {"alie", "min_max", "ipm", "min_sum", "fang_trim", "poisonedfl", "xfed", "stealth_backdoor"}
BASELINES = {
    "fedprox": ["fedprox_mu"],
    "ditto": ["ditto_lambda"],
    "multikrum": ["krum_selected"],
    "fedrep": ["fedrep_head_epochs"],
}


def schema(method):
    if method not in METHODS:
        raise ValueError("Unknown method")
    cfg = to_dict(load_config(overrides=DEFAULTS))
    sections = ["data", "train", "run", "attack"]
    if method.startswith("fedhep"):
        sections.append("fedhep")
    if method == "fedhep_plus":
        sections.append("plus")
    if method == "fedhep_robust":
        sections.append("robust")
    if method in BASELINES:
        sections.append("baseline")
    out = []
    for section in sections:
        for key, value in cfg[section].items():
            path = f"{section}.{key}"
            if path in ("data.root", "run.output_dir", "attack.mix"):   # mix is a list of subgroups: sweep files only
                continue
            if method == "scaffold" and path in ("train.momentum", "train.nesterov"):
                continue
            if path == "fedhep.similarity_on" and method != "fedhep":
                continue
            if section == "baseline" and key not in BASELINES[method]:
                continue
            if not method.startswith("fedhep") and path in ("attack.placement", "attack.stop_round"):
                continue
            opts = OPTIONS.get(path)
            if path == "attack.kind" and not method.startswith("fedhep"):
                opts = [k for k in opts if k not in FEDHEP_ONLY_ATTACKS]   # these need a FedHEP server
            out.append(
                {
                    "key": path,
                    "default": value,
                    "options": opts,
                    "type": "boolean"
                    if isinstance(value, bool)
                    else "number"
                    if isinstance(value, (int, float)) or value is None and path not in OPTIONS
                    else "string",
                }
            )
    return out


def validate(method, overrides):
    allowed = {f["key"] for f in schema(method)}
    if set(overrides) - allowed:
        raise ValueError(f"Unsupported fields: {sorted(set(overrides) - allowed)}")
    settings = {
        **DEFAULTS,
        **overrides,
        "method": method,
        "model": "resnet9_multihead" if method.startswith("fedhep") else "resnet9",
    }
    for f in schema(method):
        v = settings.get(f["key"], f["default"])
        if f["options"] is not None and v not in f["options"]:
            raise ValueError(f"Invalid {f['key']}")
        if f["type"] == "boolean" and not isinstance(v, bool):
            raise ValueError(f"Invalid {f['key']}")
        if f["type"] == "number" and v is not None:
            if isinstance(v, bool) or not isinstance(v, (float, int)) or not math.isfinite(v):
                raise ValueError(f"Invalid {f['key']}")
            if isinstance(f["default"], int) and not isinstance(v, int):
                raise ValueError(f"Integer required for {f['key']}")
            if v < 0:
                raise ValueError(f"Negative {f['key']}")
    c = load_config(overrides=settings)
    for key, v, low, high in [
        ("clients", c.data.num_clients, 2, 100),
        ("rounds", c.run.rounds, 1, 1000),
        ("epochs", c.train.local_epochs, 1, 100),
        ("batch size", c.train.batch_size, 1, 4096),
        ("train subset", c.data.train_subset, 1, 50000),
        ("test subset", c.data.test_subset, 1, 10000),
        ("eval interval", c.run.eval_every, 1, 1000),
        ("parents", c.fedhep.num_groups, 1, c.data.num_clients),
    ]:
        if v is None or not low <= v <= high:
            raise ValueError(f"{key} must be between {low} and {high}")
    if c.data.alpha is not None and c.data.alpha <= 0:
        raise ValueError("alpha must be positive or null for IID")
    if c.train.lr <= 0 or not 0 <= c.train.momentum < 1:
        raise ValueError("Invalid optimizer settings")
    if c.train.nesterov and c.train.momentum == 0:
        raise ValueError("Nesterov requires momentum")
    if not 0 <= c.attack.rate <= 1 or not 0 <= c.attack.backdoor_fraction <= 1:
        raise ValueError("Invalid attack fraction")
    if c.attack.count is not None and not 0 <= c.attack.count < c.data.num_clients:
        raise ValueError("Attack count must leave an honest client")
    if not 0 <= c.plus.evidence_decay < 1 or not 0 <= c.plus.max_excluded <= 1:
        raise ValueError("Invalid evidence decay or cap")
    if min(c.plus.exclusion_patience, c.plus.isolation_patience) < 1:
        raise ValueError("Patience must be positive")
    if not 0 <= c.robust.momentum < 1:
        raise ValueError("Invalid worker momentum")
    if method == "fedhep_robust":
        f, n = c.robust.assumed_attackers, c.data.num_clients
        if c.robust.rule == "bulyan" and n < 4 * f + 3:
            raise ValueError("Bulyan requires n >= 4f + 3")
        if c.robust.rule in ("trimmed_mean", "arc_nnm_tm") and n <= 2 * f:
            raise ValueError("Rule requires n > 2f")
    if c.attack.count is not None and not isinstance(c.attack.count, int):
        raise ValueError("Attack count must be an integer")
    if c.run.seed > 2**32 - 1:
        raise ValueError("Seed must fit a NumPy uint32")
    if c.attack.kind and c.attack.count is None and c.attack.rate == 1:
        raise ValueError("Leave at least one honest client for evaluation")
    if c.data.test_subset < c.data.num_clients:
        raise ValueError("Test subset must contain at least as many examples as clients")
    if c.attack.placement == "concentrated" and c.fedhep.num_groups == 1:
        raise ValueError("Concentrated placement requires at least two parents")
    if c.attack.backdoor_target >= (100 if c.data.dataset == "cifar100" else 10):
        raise ValueError("Backdoor target exceeds dataset class range")
    if c.plus.global_rule == "arc_nnm_tm" and c.data.num_clients <= 2 * c.plus.global_f:
        raise ValueError("ARC/NNM trimmed mean requires n > 2f")
    if c.plus.rewind != "none" and c.plus.rewind_window < 1:
        raise ValueError("Rewind window must be at least one round")
    if (c.fedhep.exit_guard or c.fedhep.head_agreement) and not method.startswith("fedhep"):
        raise ValueError("Exit guard and head-agreement inference need a FedHEP-family method")
    return c


FORMULAS = [
    {
        "name": "Screening scale",
        "method": "fedhep_plus",
        "latex": (
            r"z_i=\frac{s_i-\operatorname{median}(s)}"
            r"{\max(1.4826\operatorname{MAD}(s),\rho|\operatorname{median}(s)|,a)}"
        ),
        "explanation": (
            "s is the cosine score. rho is relative_floor and a is mad_floor. Fewer "
            "than five reference senders produce zero z. Runtime inputs appear in round diagnostics."
        ),
        "source": "defense/screening.py",
    },
    {
        "name": "Temporal evidence",
        "method": "fedhep_plus",
        "latex": r"E_{i,t}=d E_{i,t-1}+(1-d)z_{i,t}",
        "explanation": (
            "d is evidence_decay. Isolation also depends on evidence_cut, persistence, "
            "readmission and configured gates."
        ),
        "source": "defense/screening.py",
    },
    {
        "name": "Sample-weighted mean",
        "method": "fedavg",
        "latex": r"\Delta=\frac{\sum_i n_i\Delta_i}{\sum_i n_i}",
        "explanation": (
            "n is client training sample count. Applied by FedAvg. Other aggregation rules have different weights."
        ),
        "source": "aggregation/fedavg.py",
    },
    {
        "name": "Label distribution",
        "method": "fedhep",
        "latex": r"r_{skew}=\frac{\exp(-\sum_c p_c\log p_c)-1}{C-1}",
        "explanation": (
            "p is the true training-label frequency. Smaller values mean more "
            "concentrated labels. Client memory records the actual result."
        ),
        "source": "client/fedhep.py",
    },
    {
        "name": "Learning rate",
        "method": "all",
        "latex": r"\eta_r=\eta_{min}+\frac{\eta_0-\eta_{min}}2(1+\cos(\pi(r-1)/(R-1)))",
        "explanation": (
            "r is the round and R the configured number of rounds. For R=1 the implementation returns eta_0."
        ),
        "source": "client/sgd.py",
    },
]

FORMULAS.extend(
    [
        {
            "name": "Proximal objective",
            "method": "fedprox",
            "latex": r"\mathcal L=\mathrm{CE}(f_w(x),y)+\frac\mu2\|w-w_{received}\|_2^2",
            "explanation": (
                "The anchor contains model parameters. Weight decay and Nesterov remain optimizer settings."
            ),
            "source": "client/fedprox.py",
        },
        {
            "name": "Personal objective",
            "method": "ditto",
            "latex": r"\mathcal L_p=\mathrm{CE}(f_{w_p}(x),y)+\frac\lambda2\|w_p-w_{received}\|_2^2",
            "explanation": (
                "Ditto first trains and uploads the shared model, then trains its personal model "
                "against the received anchor."
            ),
            "source": "client/ditto.py",
        },
        {
            "name": "Control variate update",
            "method": "scaffold",
            "latex": r"g_i\leftarrow g_i+c-c_i,\quad \Delta c_i=-c+\frac{w_{start}-w_{end}}{K\eta}",
            "explanation": (
                "K counts actual optimizer steps. The code uses max(1,K) and a small-step guard. Momentum is zero."
            ),
            "source": "client/scaffold.py",
        },
        {
            "name": "Private classifier upload",
            "method": "fedrep",
            "latex": r"u_{head}=0,\quad \Delta=u-w_{start}",
            "explanation": (
                "The full flat state is uploaded with classifier coordinates zeroed. Personal "
                "evaluation uses the trained head."
            ),
            "source": "client/fedrep.py",
        },
        {
            "name": "Krum selection",
            "method": "multikrum",
            "latex": r"s_i=\sum_{j\in N_i}\|\Delta_i-\Delta_j\|_2^2",
            "explanation": (
                "N_i contains the nearest other updates with k clamped by krum_scores. The m lowest "
                "scores are averaged. At most two senders are simply averaged."
            ),
            "source": "aggregation/multikrum.py",
        },
        {
            "name": "Three-head objective",
            "method": "fedhep",
            "latex": r"\mathcal L=m_r\mathrm{CE}_r+m_p\mathrm{CE}_p+m_l\mathrm{CE}_{l,w}",
            "explanation": (
                "Parent and local logits mask absent classes. Local CE uses inverse-square-root class "
                "weights. Head weights are normalized binomial_head_weights."
            ),
            "source": "client/fedhep.py",
        },
        {
            "name": "SCCF aggregation",
            "method": "fedhep",
            "latex": r"\Delta_{parameters}=\sum_i t_i\,\mathrm{bound}(\Delta_i),\quad t=\mathrm{softmax}(s/T)",
            "explanation": (
                "Applies to SCCF calls in defended variants. T adapts to valid-score variance. Weak "
                "consensus and all-rejected cases use uniform trust. Buffers use coordinate median."
            ),
            "source": "defense/soft_cosine.py",
        },
        {
            "name": "Robust aggregation rules",
            "method": "fedhep_robust",
            "latex": r"\mathrm{TM}_f(X)_j=\frac{1}{n-2f}\sum_{i=f+1}^{n-f}X_{(i),j}",
            "explanation": (
                "Shown for the trimmed-mean rule. ARC/NNM applies clipping and nearest-neighbour "
                "mixing first. Median, Bulyan, FLAME and FLTrust are separately implemented in the "
                "linked source. The runtime event names the selected rule."
            ),
            "source": "defense/classic.py",
        },
    ]
)

FORMULAS.append(
    {
        "name": "Ensemble mixing update",
        "method": "fedhep",
        "latex": (
            r"w=\mathrm{softmax}(\alpha),\quad p=\mathrm{softmax}(\sum_h w_h z_h),"
            r"\quad g_h=\sum_{b,c}\frac{p_{bc}-y_{bc}}{B}\frac{z_{h,bc}}{\max(\mathrm{mean}|z_l|,10^{-4})},"
            r"\quad \alpha'=\log(\beta\mathrm{softmax}(\alpha-\eta a g)+(1-\beta)\pi+10^{-8})"
        ),
        "explanation": (
            "Implemented _alpha_step. Head order is local, parent, root. z contains pre-optimizer logits. "
            "B is batch size, y is one-hot labels, pi is the heterogeneity prior, a is alpha_lr_scale "
            "and beta is prior_mix. First-batch inputs and outputs are captured. "
            "The source does not name this operation ASML."
        ),
        "source": "client/fedhep.py",
    }
)

FORMULAS.extend(
    [
        {
            "name": "ACLM · active-class logit masking",
            "method": "fedhep",
            "latex": (
                r"\widetilde z_{h,c}=\begin{cases}z_{h,c}&c\in Y_i\\-10^9&c\notin Y_i\end{cases},"
                r"\quad h\in\{parent,local\}"
            ),
            "explanation": (
                "The true client labels define Y_i. Parent and local cross-entropy receive masked logits. "
                "The root loss uses every class. The adapter captures actual pre-mask and post-mask logits "
                "for the first sample of the first batch."
            ),
            "source": "client/fedhep.py",
        },
        {
            "name": "TTT · temporal trust tracking",
            "method": "fedhep_defended",
            "latex": r"q_i' = 0.85 q_i + 0.15\min(1,n t_i),\quad q_i'<0.25\Rightarrow i\in I",
            "explanation": (
                "Defended FedHEP starts q_i at 1. Each parent and Global aggregation updates the ledger "
                "using its sender count n and SCCF weight t_i. Isolation persists. FedHEP+ replaces this "
                "ledger with its screening evidence rule."
            ),
            "source": "defense/trust_ledger.py",
        },
    ]
)

FORMULAS.extend(
    [
        {
            "name": "Two-sided screen and gap gate",
            "method": "fedhep_plus",
            "latex": (
                r"z_i^{\pm}=-|z_i|\ \text{(two\_sided)},\qquad "
                r"g=\frac{\max_k(s_{(k+1)}-s_{(k)})}{\operatorname{median}_k(s_{(k+1)}-s_{(k)})},\quad "
                r"g<\gamma\Rightarrow z_i\leftarrow\max(z_i,0)"
            ),
            "explanation": (
                "s_(k) are the sorted cosine scores. With two_sided, a client far above the others (ALIE, Min-Max "
                "colluders sitting on the reference) is treated like one far below. The gap gate gamma is "
                "gap_gate: unless the largest gap between neighbouring scores is gamma times the median gap, "
                "the round's scores do not split and nobody collects bad evidence. gap_ratio is logged in "
                "score_stats of every round. Fewer than four scores give zero. A zero median gap gives infinity "
                "when any gap is positive, and zero when all gaps are zero."
            ),
            "source": "defense/screening.py",
        },
        {
            "name": "L0 · influence bound (ARC, NNM, trimmed mean)",
            "method": "fedhep_plus",
            "latex": (
                r"k=\lfloor 2\tfrac{f}{n}(n-f)\rfloor,\quad "
                r"\mathrm{ARC}:\ \text{clip the }k\text{ largest updates to the }(k{+}1)\text{-th norm},\quad "
                r"\mathrm{NNM}:\ \tilde\Delta_i=\tfrac{1}{n-f}\sum_{j\in N_{n-f}(i)}\Delta_j,\quad "
                r"\Delta=\mathrm{TM}_f(\tilde\Delta)"
            ),
            "explanation": (
                "global_rule arc_nnm_tm. f is global_f minus the clients already excluded this round (or global_f "
                "itself with global_f_fixed), never more than (n-1)/2. "
                "N_{n-f}(i) are the n-f nearest neighbours of "
                "update i. Every kept client then has equal Global trust 1/n. Robust FedHEP applies the same rule "
                "without the screen."
            ),
            "source": "defense/classic.py",
        },
        {
            "name": "Critical-layer and sign-alignment signals",
            "method": "fedhep_plus",
            "latex": (
                r"\text{critical: } L^*=\operatorname{top}_k\ "
                r"\mathrm{Var}_i\cos(\Delta_i^{(\ell)},\bar\Delta^{(\ell)}),"
                r"\ s_i=\tfrac1k\sum_{\ell\in L^*}\cos(\Delta_i^{(\ell)},\bar\Delta^{(\ell)});\qquad "
                r"\text{sign\_align: } s_i=\tfrac{1}{|T_i|}\sum_{j\in T_i}\mathbb 1[\operatorname{sgn}\Delta_{ij}"
                r"=\operatorname{sgn}\bar\Delta_j]"
            ),
            "explanation": (
                "plus.signal critical scores each client on the critical_k shared layers where clients disagree "
                "most this round (after FedSurrogate); the personal heads are never screened layer by layer. "
                "sign_align is AlignIns' MPSA: the share of the client's top "
                "sign_topk coordinates whose sign agrees "
                "with the reference. The two output-space signals (probe_logits, head_gap) compare each uploaded "
                "model's predictions on probe_size server images with the median prediction."
            ),
            "source": "defense/screening.py",
        },
        {
            "name": "Stealth backdoor (adaptive)",
            "method": "fedhep",
            "latex": (
                r"\tilde u_a=\bar h+\lambda^\star(u_a-\bar h),\quad \lambda^\star=\max\Bigl\{\lambda\in[0,1]:"
                r"\max_i\|\bar h+\lambda(u_a-\bar h)-h_i\|^2\le\max_{i,j}\|h_i-h_j\|^2\Bigr\}"
            ),
            "explanation": (
                "attack.kind stealth_backdoor: each attacker trains on stamped, relabelled images (BadNets), then "
                "pulls its update u_a toward the honest mean h-bar just far enough to sit inside Min-Max's bound: no "
                "farther from any honest update than the farthest honest pair. Omniscient (it sees the honest "
                "updates); it does not read the screen's own statistic. BatchNorm buffers are kept."
            ),
            "source": "attacks/adaptive.py",
        },
        {
            "name": "Union screen (weights_critical)",
            "method": "fedhep_plus",
            "latex": (
                r"z_i=\min\bigl(\tilde z_i^{\,\mathrm{weights}},\ \tilde z_i^{\,\mathrm{critical}}\bigr),\qquad "
                r"\tilde z_i^{\,s}=\begin{cases}\max(-|z_i^{s}|,0)&\mathrm{gap}^{s}<\mathrm{gate}\\-|z_i^{s}|"
                r"&\text{otherwise}\end{cases}"
            ),
            "explanation": (
                "plus.signal weights_critical runs the whole-update and the critical-layer screens side by side. Each "
                "signal is z-scored against the kept clients and gap-gated on its own scores (two-sided: z folded to "
                "-|z|), and the client's z is the lower of the two, so either screen alone can exclude or isolate "
                "it. In GPU batch 1 each signal missed the backdoor on a different seed."
            ),
            "source": "server/fedhep_plus_server.py",
        },
        {
            "name": "Head-agreement inference",
            "method": "fedhep",
            "latex": (
                r"\hat y=\begin{cases}\arg\max(z_{parent}+z_{local})&\arg\max z_{parent}=\arg\max z_{local}"
                r"\neq\arg\max z_{ens}\\\arg\max z_{ens}&\text{otherwise}\end{cases}"
            ),
            "explanation": (
                "fedhep.head_agreement, evaluation only. A backdoor is "
                "learned by the shared trunk and mapped to its "
                "target by the shared root head, while the parent and local "
                "heads, trained on clean data, keep the "
                "true label; where the two personal heads agree against the "
                "ensemble, they decide. Each evaluation "
                "records pooled accuracy, bottom-10%, backdoor success and the share of inputs overruled under "
                "history[].head_agreement; the main metrics are unchanged."
            ),
            "source": "client/fedhep.py",
        },
        {
            "name": "Rewind on isolation",
            "method": "fedhep_plus",
            "latex": (
                r"t^*=\min_{c\in I_{new}}\ \text{first } t\le r\text{ with "
                r"} z_{c,t'}<-z_{cut}\ \forall t'\in[t,r),"
                r"\qquad w_r\leftarrow M\odot w_{t^*}+(1-M)\odot w_r"
            ),
            "explanation": (
                "plus.rewind (H8, variant a). When clients I_new are "
                "isolated in round r, the Global model and every "
                "parent return, on the coordinates selected by M (trunk, "
                "trunk and root head, or all), to the stored "
                "model from the start of t*, the earliest round in their preceding unbroken suspicious trail within "
                "rewind_window rounds, defaulting to the current round. The target is clamped to retained snapshots. "
                "Parent aggregation precedes this restoration. The Global aggregation step is skipped. "
                "rewind_target is logged in the round's "
                "diagnostics."
            ),
            "source": "server/fedhep_plus_server.py",
        },
        {
            "name": "Depth-exit guard",
            "method": "fedhep",
            "latex": (
                r"u_d=\frac{\mathrm{pool}(h_d(x))-\mu_d}{\max(\sigma_d,10^{-6})},\quad "
                r"e_d=\operatorname{softmax}(\operatorname{mask}_{C_i}(W_du_d+b_d)),\quad "
                r"s(x)=1-\tfrac13\sum_d e_d[\hat y],\quad "
                r"\tau_i=Q_{0.95}(s(x_{cal})),\quad \text{flag if }s(x)>\tau_i"
            ),
            "explanation": (
                "fedhep.exit_guard, evaluation only (after Orion, IJCAI "
                "2023). Each honest client fits three linear "
                "exits at res1, layer2 and layer3 using pooled, standardized features of its own training images. "
                "mu and sigma are fitted feature statistics. C_i is the active-class mask, assigning -1e9 "
                "to inactive logits. The threshold is the 95th percentile of the disagreement score s on "
                "the 20% held-out split. A flagged input takes the exits' vote. history[].guarded records the "
                "guarded accuracy, bottom-10%, backdoor success and the clean flag rate."
            ),
            "source": "defense/exit_guard.py",
        },
    ]
)

# Mechanisms added since 2026-11-26: isolation rules, gates, readmission, budgets, references, signals, attacks.
FORMULAS.extend(
    [
        {
            "name": "Exclusion, isolation, patience and the window",
            "method": "fedhep_plus",
            "latex": (
                r"\text{left out at }t\iff z_{i,t'}<-z_{cut}\ \text{for the last }P_x\text{ rounds},\qquad "
                r"\text{isolated}\iff E_i<-c\ \wedge\ \begin{cases}\text{streak}_i\ge P&W=0\\"
                r"\sum_{t'\in T_i}\mathbb 1[z_{i,t'}<-c]\ge P&W>0\end{cases}"
            ),
            "explanation": (
                "z_cut (2.5) and c = evidence_cut (1.5); P_x = exclusion_patience, P = isolation_patience, "
                "W = isolation_window and T_i the client's last W scored rounds. With W = 0 a clean round resets the "
                "count (patience: P bad rounds in a row); with W > 0 any P bad rounds among the last W count, so an "
                "attack 2 rounds on and 1 off is still caught (the candidate uses P = 3, W = 5). The isolation test "
                "runs first. With P_x = P = 3 (FedHEP-Guard) a client that reaches the exclusion test has also "
                "passed the isolation test, since three rounds at z < -2.5 bring E to about -1.64: temporary "
                "exclusion was never observed in FedHEP-Guard runs (report 5.5)."
            ),
            "source": "defense/screening.py",
        },
        {
            "name": "Separate gates for the low and the high side",
            "method": "fedhep_plus",
            "latex": (
                r"\tilde z_i=\begin{cases}-|z_i|&z_i<0,\ g\ge\gamma\\-|z_i|&z_i>0,\ g\ge\gamma_{high}\\"
                r"\max(z_i,0)\ \text{(no evidence)}&\text{otherwise}\end{cases}"
            ),
            "explanation": (
                "plus.gap_gate (gamma) and plus.high_gate (gamma_high; 0 = the same as gap_gate) with two_sided. "
                "g is the round's gap ratio. A client far above the others (ALIE, Min-Max) counts only when the "
                "scores split very clearly; one far below (sign flip, backdoors) at the lower gate. The candidate "
                "uses gamma = 6, gamma_high = 20 (report 5.9)."
            ),
            "source": "defense/screening.py",
        },
        {
            "name": "Isolation budget",
            "method": "fedhep_plus",
            "latex": r"|I_t|\le\lceil\beta f_0\rceil,\qquad \text{due clients isolated in increasing order of }E_i",
            "explanation": (
                "plus.isolation_budget (beta; 0 = off) with f_0 = plus.global_f. When more clients are due than the "
                "budget allows, the lowest evidence go first and the rest stay in that round. Tested with beta = 1.5 "
                "(report 8.2): halves honest isolations under attack, but honest clients isolated first can use up "
                "the budget before the last attacker."
            ),
            "source": "defense/screening.py",
        },
        {
            "name": "Sentence, probation and strikes",
            "method": "fedhep_plus",
            "latex": (
                r"r-r_i^{iso}\ge S\ \wedge\ \text{strikes}_i<K\Rightarrow i\text{ back},\ E_i\leftarrow0;"
                r"\qquad \text{returned clients: }P\leftarrow P_{prob}"
            ),
            "explanation": (
                "plus.sentence (S rounds; 0 = permanent isolation), plus.max_strikes (K: the isolation that reaches "
                "K is permanent) and plus.probation_patience (P_prob, the patience for a client that came back). "
                "With plus.sentence_single only clients isolated on one signal serve a sentence; two-signal clients "
                "stay out. Rejected (report 7.7): returning attackers bring the backdoor back."
            ),
            "source": "defense/screening.py",
        },
        {
            "name": "Two-signal agreement (rewind_agree, sentence_single)",
            "method": "fedhep_plus",
            "latex": (
                r"i\in\mathcal T\iff\exists\,t\in\text{last 5 scored rounds}:\ "
                r"\tilde z^{\,w}_{i,t}<-c\ \wedge\ \tilde z^{\,c}_{i,t}<-c"
            ),
            "explanation": (
                "With a union signal, a client is two-signal when both gated z-scores (whole update and critical "
                "layers) were below -evidence_cut in the same round, in one of its last 5 scored rounds. "
                "plus.rewind_agree rewinds only for newly isolated two-signal clients; plus.sentence_single gives "
                "a sentence only to the others."
            ),
            "source": "server/fedhep_plus_server.py",
        },
        {
            "name": "Assumed attackers in the Global step",
            "method": "fedhep_plus",
            "latex": (
                r"f=\min\Bigl(\max\bigl(f_0-|X|,\ \lceil\phi f_0\rceil\bigr),\ \Bigl\lfloor\tfrac{n_{kept}-1}{2}"
                r"\Bigr\rfloor\Bigr)"
            ),
            "explanation": (
                "f_0 = plus.global_f, X the clients excluded this round, phi = plus.global_f_floor (0 = off). "
                "plus.global_f_fixed keeps f = f_0. At 50 clients f fell to 0 within rounds 6-12 because honest "
                "isolations count against it, turning the trimmed mean into a plain mean (report 8.2)."
            ),
            "source": "server/fedhep_plus_server.py",
        },
        {
            "name": "Peer reference",
            "method": "fedhep_plus",
            "latex": (
                r"J_{ij}=\frac{|Y_i\cap Y_j|}{|Y_i\cup Y_j|},\quad P_i=\operatorname{top}_{\lceil\kappa(m-1)\rceil}"
                r"J_{i\cdot},\quad \tilde r_i=\operatorname{med}_{j\in P_i}v_j,\quad s_i=\cos(v_i,\tilde r_i)"
            ),
            "explanation": (
                "plus.reference peer with plus.peer_share kappa (1/3). Each client is judged against the clients whose "
                "class sets are most like its own (BoBa). plus.shadow_reference scores a second reference and logs "
                "it without acting. Rejected (report 7.5): five peers give a noisier yardstick."
            ),
            "source": "defense/screening.py",
        },
        {
            "name": "Shared signal",
            "method": "fedhep_plus",
            "latex": r"v_i=\Delta_i\big|_{\text{trunk}\,\cup\,W_r},\qquad s_i=\cos(v_i,\operatorname{med}_k v_k)",
            "explanation": (
                "plus.signal shared (and shared_critical, its union with the critical layers): the whole update "
                "without the parent and local heads, which carry the parent-group signature behind whole-group "
                "honest isolations. Rejected (report 7.6): the heads also carry part of the backdoor signature."
            ),
            "source": "defense/screening.py",
        },
        {
            "name": "FedHEP+ variants: readmission, cap, full population",
            "method": "fedhep_plus",
            "latex": (
                r"\text{readmit: }E_i>-\tfrac{c}{2};\quad \text{cap: }|X_t|\le\lfloor\text{max\_excluded}\cdot n"
                r"\rfloor;\quad \text{population all: }\operatorname{med},\operatorname{MAD}\text{ over }\mathcal A"
            ),
            "explanation": (
                "plus.readmit lets an isolated client back once its evidence recovers above half the cut; "
                "plus.max_excluded keeps at most that share of clients out per round (lowest evidence first); "
                "plus.population all takes the median reference, median and MAD over every client not banned. All "
                "three were rejected in Phase 3 (report 7.1)."
            ),
            "source": "defense/screening.py",
        },
        {
            "name": "Drill-down: groups first, then members",
            "method": "fedhep_plus",
            "latex": (
                r"z_g=\frac{\cos(\bar v_g,\tilde r)-\operatorname{med}(\text{null})}{1.4826\,\operatorname{MAD}"
                r"(\text{null})},\quad a_i=\cos\Bigl(u_i,\tfrac{1}{|g|-1}\sum_{j\ne i}u_j\Bigr),\ u_i=v_i-\tilde r"
            ),
            "explanation": (
                "plus.drill_down. The null is 64 random groups of the same size. A parent with z_g < -group_cut is "
                "flagged; drill_mode exclude (v1) cuts its members at z < -drill_cut for the round, evidence (v2) "
                "feeds min(z_i, -alignment z_i) into their evidence. Both rejected (report 7.2)."
            ),
            "source": "server/fedhep_plus_server.py",
        },
        {
            "name": "Handover after round K",
            "method": "fedhep_plus",
            "latex": (
                r"t\le K:\ \text{FedHEP-Guard's screen};\qquad t=K+1:\ E_i\leftarrow0\ (i\notin I_K);\qquad "
                r"t>K:\ \begin{cases}\text{FedHEP+'s screen and SCCF}&\text{plus}\\ I_t=I_K,\ "
                r"\text{left out if }z_{i,t}<-z_{cut}&\text{exclude\_only}\end{cases}"
            ),
            "explanation": (
                "plus.handover_round (K; 0 = off) and plus.handover_to. Clients isolated by round K (I_K) stay "
                "isolated; everyone else starts round K+1 with zero evidence. FedHEP-Guard isolates nearly every "
                "attacker by round 5, and most honest isolations come after round 10 (log 2026-12-17). An attacker "
                "that starts after round K meets only the later screen. Queued in acer_c25_handover (P96-P101)."
            ),
            "source": "server/fedhep_plus_server.py",
        },
        {
            "name": "Shadow scoring of isolated clients (log only)",
            "method": "fedhep_plus",
            "latex": (
                r"z^{sh}_{i,t}=\min_{\text{signals}}\operatorname{gate}_t\Bigl(\operatorname{fold}\Bigl(\frac{s_{i,t}-"
                r"\operatorname{med}_{K_t}s}{\text{scale}_{K_t}}\Bigr)\Bigr),\qquad E^{sh}_{i,t}=0.7\,E^{sh}_{i,t-1}"
                r"+0.3\,z^{sh}_{i,t},\quad E^{sh}_{i,t_0}=E_{i,t_0}"
            ),
            "explanation": (
                "plus.shadow_isolated. Each client isolated before round t is scored as one extra row next to the "
                "kept clients K_t, who alone give the median and scale; the round's own gates and the two-sided fold "
                "apply, and its evidence carries on from its value at isolation (t_0). Nothing it sends is used and no "
                "decision changes. Logged as shadow_z, shadow_z_logged, shadow_z_signals and shadow_evidence, so "
                "readmission rules can be judged offline (gpu_c15_shadow, P102-P105)."
            ),
            "source": "server/fedhep_plus_server.py",
        },
        {
            "name": "Timed attacks: sleeper, on-off, stop",
            "method": "fedhep",
            "latex": (
                r"\text{attacks at }t\iff t\ge t_{start}\ \wedge\ (t_{stop}=0\vee t\le t_{stop})\ \wedge\ "
                r"\bigl(\text{on}=0\vee (t-t_{start})\bmod(\text{on}+\text{off})<\text{on}\bigr)"
            ),
            "explanation": (
                "attack.start_round (sleeper), attack.stop_round, attack.on_rounds and attack.off_rounds. Outside "
                "its attack rounds an attacker trains honestly. The on-off schedule exploits patience: 2 rounds on and "
                "1 off never makes 3 bad rounds in a row. Mixed attacker subgroups (attack.kind mixed, attack.mix) "
                "are set in sweep files only."
            ),
            "source": "server/fedhep_server.py",
        },
        {
            "name": "More coordinated attacks: IPM, Min-Sum, Fang, PoisonedFL, XFED",
            "method": "fedhep",
            "latex": (
                r"\text{IPM: }-\epsilon\bar\Delta;\quad \text{Min-Sum: }\bar\Delta-\gamma p,\ "
                r"\textstyle\sum_j\|\cdot-\Delta_j\|^2\le\min_i\sum_j\|\Delta_i-\Delta_j\|^2;\quad "
                r"\text{PoisonedFL: }c\,|g|\odot s"
            ),
            "explanation": (
                "IPM sends -epsilon times the observed mean (attack.ipm_epsilon). Min-Sum is Min-Max with a summed "
                "distance bound. Fang's trimmed-mean attack samples just past the honest extreme opposite to the "
                "honest direction. PoisonedFL sends c|g| s with g the last global update and s a fixed random sign "
                "vector; XFED moves each attacker's update against its direction by the median plus 4 MAD of the last "
                "8 global update norms. attack.perturbation sets Min-Max's direction (std, unit, sign)."
            ),
            "source": "attacks/adaptive.py",
        },
    ]
)
