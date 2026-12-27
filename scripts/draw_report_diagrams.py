"""Flow diagrams of the report (docs/report/figures/diagrams/*.png), with every label typeset in LaTeX.

  python scripts/draw_report_diagrams.py            # writes docs/report/diagrams/*.mmd and renders them (mmdc)
  python scripts/draw_report_diagrams.py 22_l0_round 23_r2_round   # only these

Labels are lists of lines. In a line, $...$ is inline math and everything else is text; a line that starts with
$$ is a displayed formula. Mermaid typesets the whole label with KaTeX (mermaid 11; `<` must be written \\lt).
Colours mark what a model changes against the previous one: green new, yellow changed, red dashed removed, grey
unchanged."""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "docs" / "report" / "diagrams"
OUT = ROOT / "docs" / "report" / "figures" / "diagrams"

STYLE = """  classDef same fill:#f2f1ee,stroke:#9a9893,color:#0b0b0b
  classDef new fill:#d5f2e6,stroke:#1baf7a,stroke-width:2px,color:#0b0b0b
  classDef changed fill:#fdefc8,stroke:#eda100,stroke-width:2px,color:#0b0b0b
  classDef gone fill:#fde3d9,stroke:#eb6834,stroke-dasharray:4 3,color:#0b0b0b
  classDef trunk fill:#e8eef9,stroke:#2a78d6,color:#0b0b0b
  classDef head fill:#fdefc8,stroke:#eda100,color:#0b0b0b
  classDef k fill:#d5f2e6,stroke:#1baf7a,color:#0b0b0b
  classDef x fill:#fde3d9,stroke:#eb6834,color:#0b0b0b
  classDef w fill:#fdefc8,stroke:#eda100,color:#0b0b0b"""

_TEXT_ESC = {"&": r"\&", "%": r"\%", "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}", "<": r"\textless{}",
             ">": r"\textgreater{}"}


def _text(s: str) -> str:
    return r"\text{" + "".join(_TEXT_ESC.get(ch, ch) for ch in s) + "}" if s else ""


def _math(s: str) -> str:
    return s.replace("<", r"\lt ").replace(">", r"\gt ")


def _line(line: str) -> str:
    if line.startswith("$$"):
        return r"\displaystyle " + _math(line.strip("$"))
    parts = re.split(r"\$([^$]+)\$", line)
    return "".join(_math(p) if i % 2 else _text(p) for i, p in enumerate(parts))


def tex(*lines: str) -> str:
    """A node or edge label: the lines centred one under another, typeset by KaTeX."""
    return '"$$' + r"\begin{array}{c}" + r" \cr ".join(_line(x) for x in lines) + r"\end{array}$$" + '"'


def node(name: str, lines: tuple[str, ...] | list[str], cls: str, shape: str = "box") -> str:
    open_, close = {"box": ("[", "]"), "decision": ("{", "}")}[shape]
    return f"  {name}{open_}{tex(*lines)}{close}:::{cls}"


def edge(a: str, b: str, *label: str, dotted: bool = False) -> str:
    arrow = "-.->" if dotted else "-->"
    return f"  {a} {arrow}|{tex(*label)}| {b}" if label else f"  {a} {arrow} {b}"


def legend(*rows: tuple[str, str]) -> str:
    lines = ['  subgraph LEG[" "]', "    direction LR"]
    lines += [f"    l{i}[{tex(text)}]:::{cls}" for i, (text, cls) in enumerate(rows)]
    lines += ["  end", "  style LEG fill:#fcfcfb,stroke:#e4e3df"]
    return "\n".join(lines)


CHANGE_LEGEND = legend(("unchanged", "same"), ("new in this model", "new"), ("changed in this model", "changed"),
                       ("removed in this model", "gone"))


def fedavg() -> str:
    return "\n".join([
        "flowchart LR",
        node("S", ["Server", "global model $w_t$"], "same"),
        node("C", ["Client $i$ copies $w_t$ and trains", "$E$ epochs of SGD on its data $D_i$"], "same"),
        node("U", ["upload the update", "$$\\Delta_i = w_t^i - w_t$$"], "same"),
        node("A", ["Server: weighted mean", "$$w_{t+1} = w_t + \\sum_i \\frac{n_i}{N}\\,\\Delta_i$$"], "same"),
        node("M", ["Malicious client $a$", "uploads any vector $\\Delta_a$"], "gone"),
        edge("S", "C", "send $w_t$"), edge("C", "U"), edge("U", "A"), edge("A", "S", "$w_{t+1}$"),
        edge("M", "A", "poisoned update", dotted=True),
        STYLE])


def fedhep_model() -> str:
    trunk = [("PREP", "prep, conv 3 to 32"), ("L1", "layer1, conv 32 to 64, pool"), ("R1", "res1, 2 convs + skip"),
             ("L2", "layer2, conv 64 to 128, pool"), ("L3", "layer3, conv 128 to 256, pool"),
             ("R2", "res2, 2 convs + skip"), ("GAP", "average pool: features $h(x) \\in \\mathbb{R}^{256}$")]
    lines = ["flowchart TD", node("X", ["image $x$", "32 by 32 by 3"], "same"),
             '  subgraph TRUNK["Shared trunk"]']
    lines += ["  " + node(n, [t], "trunk") for n, t in trunk]
    lines += ["  end"]
    lines += [edge("X", "PREP")] + [edge(a, b) for (a, _), (b, _) in zip(trunk, trunk[1:], strict=False)]
    lines += [
        node("HR", ["root head $W_r$", "shared by all clients"], "head"),
        node("HP", ["parent head $W_p$", "shared within a group"], "head"),
        node("HL", ["local head $W_l$", "private, never shared"], "head"),
        node("ENS", ["ensemble with class mask (ACLM)",
                     "$$p(y \\mid x) = \\mathrm{softmax}\\Big(\\sum_{h} \\pi_h\\, \\tilde z_h(x)\\Big)$$"], "same"),
        edge("GAP", "HR", "$z_r$"), edge("GAP", "HP", "$z_p$"), edge("GAP", "HL", "$z_l$"),
        edge("HR", "ENS"), edge("HP", "ENS"), edge("HL", "ENS"),
        "  style TRUNK fill:#fcfcfb,stroke:#2a78d6", STYLE]
    return "\n".join(lines)


def fedhep_round() -> str:
    return "\n".join([
        "flowchart TD",
        node("G", ["Global: trunk and root head $W_r$", "parent heads $W_p^{(g)}$, one per group"], "same"),
        node("C", ["Client $i$ trains $E = 5$ epochs on three losses",
                   "$$\\mathcal{L}_i = m_r\\,\\mathrm{CE}(z_r) + m_p\\,\\mathrm{CE}(\\tilde z_p) + "
                   "m_l\\,\\mathrm{CE}(\\tilde z_l)$$", "weights $m_h$ from the label-skew score $r_i$"], "changed"),
        node("LH", ["local head $W_l$ stays on the client"], "new"),
        node("UP", ["upload $\\Delta_i$"], "same"),
        node("GA", ["Global: FedAvg over all clients", "$$w \\leftarrow w + \\sum_i \\frac{n_i}{N}\\,\\Delta_i$$"],
             "same"),
        node("PA", ["Parent $g$ copies Global if its members agree",
                    "$$\\overline{\\cos}(\\Delta_i, \\Delta_j)_{i,j \\in g} > 0.5$$",
                    "otherwise it averages them; adaptive momentum"], "new"),
        node("GR", ["Grouping: k-means on random projections of $\\Delta_i$", "regroup when groups drift"], "new"),
        node("PR", ["Prediction: ensemble of the three heads",
                    "$$p(y \\mid x) = \\mathrm{softmax}\\Big(\\sum_h \\pi_h\\, \\tilde z_h(x)\\Big)$$"], "new"),
        edge("G", "C", "trunk, $W_r$, own group's $W_p$, own $W_l$"),
        edge("C", "UP"), edge("C", "LH"), edge("UP", "GA"), edge("UP", "PA"), edge("UP", "GR"), edge("GR", "PA"),
        edge("GA", "G"), edge("PA", "G"), edge("C", "PR"),
        CHANGE_LEGEND, STYLE])


def defended_round() -> str:
    return "\n".join([
        "flowchart TD",
        node("UP", ["updates $\\Delta_i$ from clients trained as in FedHEP"], "same"),
        node("NB", ["[a] norm bound",
                    "$$\\Delta_i \\leftarrow \\Delta_i \\cdot \\min\\Big(1,\\ "
                    "\\frac{k\\,Q_{0.25}(\\|\\Delta\\|)}{\\|\\Delta_i\\|}\\Big)$$",
                    "$k = 2$ at parents, $k = 3$ at Global"], "new"),
        node("SIG", ["[b] signal: root-head rows of client $i$'s classes",
                     "$$v_i = \\mathrm{rows}_{Y_i}(\\Delta W_r)$$"], "new"),
        node("REF", ["[c] reference: mean of unit vectors", "$$r = \\frac{1}{n}\\sum_i \\frac{v_i}{\\|v_i\\|}$$"],
             "new"),
        node("CON", ["consensus?", "$$\\|r\\| \\ge 0.2\\ ?$$"], "new", "decision"),
        node("EQ", ["no consensus: [d] skipped", "$$t_i = 1/n \\text{ for every sender}$$"], "new"),
        node("TW", ["[d] trust weight", "$$t_i = \\mathrm{softmax}_i\\big(\\cos(v_i, r) / T\\big)$$",
                    "Global: $t_i = 0$ if $\\cos(v_i, r) < -0.1$",
                    "(all rejected: $t_i = 1/n$)"], "new"),
        node("AGG", ["[e] SCCF step", "$$\\Delta = \\sum_i t_i\\,\\Delta_i$$",
                     "BatchNorm buffers: coordinate median"], "changed"),
        node("TL", ["[f] trust ledger", "$$q_i \\leftarrow 0.85\\,q_i + 0.15\\,\\min(1,\\ n\\,t_i)$$",
                    "isolated for good if $q_i < 0.25$"], "new"),
        node("PAR", ["parents and Global both aggregate with SCCF"], "changed"),
        node("GRP", ["groups: random, fixed for the whole run"], "changed"),
        node("OLD", ["FedAvg mean; similarity grouping"], "gone"),
        edge("UP", "NB"), edge("NB", "SIG"), edge("SIG", "REF"), edge("REF", "CON"), edge("CON", "TW", "yes"),
        edge("CON", "EQ", "no"), edge("TW", "AGG"), edge("EQ", "AGG"), edge("TW", "TL"), edge("EQ", "TL"),
        edge("AGG", "PAR"), edge("GRP", "PAR"),
        CHANGE_LEGEND, STYLE])


def plus_round() -> str:
    return "\n".join([
        "flowchart TD",
        node("UP", ["updates $\\Delta_i$ of clients not isolated"], "same"),
        node("S", ["[1] score against the coordinate-wise median",
                   "$$s_i = \\cos(v_i, \\tilde r), \\quad \\tilde r_j = \\mathrm{med}_k\\, v_{k,j}$$"], "changed"),
        node("Z", ["[2] robust z-score",
                   "$$z_i = \\frac{s_i - \\mathrm{med}(s)}{\\max\\big(1.4826\\,\\mathrm{MAD}(s),\\ "
                   "0.1\\,|\\mathrm{med}(s)|\\big)}$$"], "new"),
        node("EX", ["[3]", "$$z_i < -2.5\\ ?$$"], "new", "decision"),
        node("OUT", ["left out this round"], "new"),
        node("KEEP", ["kept"], "same"),
        node("EV", ["[4] evidence", "$$E_i \\leftarrow 0.7\\,E_i + 0.3\\,z_i$$"], "new"),
        node("ISO", ["$$E_i < -1.5\\ ?$$"], "new", "decision"),
        node("PERM", ["isolated for good"], "new"),
        node("RG", ["[5] regroup kept clients by weight similarity", "BatchNorm buffers left out"], "changed"),
        node("AG", ["parents and Global: SCCF over kept clients only"], "same"),
        node("TL", ["trust ledger"], "gone"),
        edge("UP", "S"), edge("S", "Z"), edge("Z", "EX"), edge("EX", "OUT", "yes"), edge("EX", "KEEP", "no"),
        edge("Z", "EV"), edge("EV", "ISO"), edge("ISO", "PERM", "yes"), edge("KEEP", "RG"), edge("RG", "AG"),
        CHANGE_LEGEND, STYLE])


def drill_down() -> str:
    return "\n".join([
        "flowchart TD",
        node("P", ["FedHEP+ screening, unchanged"], "same"),
        node("G", ["each parent $g$ with at least 3 eligible members"], "new"),
        node("GS", ["parent score", "$$c_g = \\cos(\\bar v_g, \\tilde r)$$"], "new"),
        node("NULL", ["permutation test against 64 random groups of the same size",
                      "$$z_g = \\frac{c_g - \\mathrm{med}(\\mathrm{null})}{1.4826\\,\\mathrm{MAD}(\\mathrm{null})}$$"],
             "new"),
        node("F", ["$$z_g < -2\\ ?$$"], "new", "decision"),
        node("V1", ["v1, Phase 4: stricter member cut this round", "$$z_i < -1$$"], "new"),
        node("V2", ["v2, Phase 4b: alignment with the other members",
                    "$$a_i = \\cos\\Big(u_i,\\ \\frac{1}{|g| - 1}\\sum_{j \\neq i} u_j\\Big), \\quad "
                    "u_i = v_i - \\tilde r$$"], "new"),
        node("E2", ["evidence update uses", "$$\\min\\big(z_i,\\ -z_i^{\\mathrm{align}}\\big)$$"], "new"),
        edge("P", "G"), edge("G", "GS"), edge("GS", "NULL"), edge("NULL", "F"), edge("F", "V1", "v1"),
        edge("F", "V2", "v2"), edge("V2", "E2"),
        CHANGE_LEGEND, STYLE])


def phase5_rules() -> str:
    return "\n".join([
        "flowchart LR",
        node("UP", ["updates $\\Delta_i$ from clients trained as in FedHEP"], "same"),
        node("PAR", ["parents: SCCF over the clients the rule accepts"], "same"),
        node("RULE", ["Global step replaced by one rule",
                      "Median: $\\mathrm{med}_i\\,\\Delta_{i,j}$ per coordinate",
                      "$$\\text{Trimmed mean: } \\mathrm{TM}_f(X)_j = \\frac{1}{n - 2f}\\sum_{i=f+1}^{n-f} "
                      "X_{(i),j}$$",
                      "Bulyan: Krum selection, then a trimmed mean",
                      "FLAME: HDBSCAN cluster, clip to median norm, add noise",
                      "FLTrust: $\\mathrm{ReLU}(\\cos(\\Delta_i, \\Delta_0))$ with server root data"], "changed"),
        node("GLOB", ["Global model"], "same"),
        node("TL", ["trust ledger"], "gone"),
        edge("UP", "PAR"), edge("UP", "RULE"), edge("RULE", "GLOB"),
        CHANGE_LEGEND, STYLE])


def guard_round() -> str:
    return "\n".join([
        "flowchart TD",
        node("C", ["clients train as in FedHEP", "three heads, $E = 5$ epochs"], "same"),
        node("UP", ["updates $\\Delta_i$ of clients not isolated"], "same"),
        node("SW", ["[1a] whole-update signal",
                    "$$s_i^{\\mathrm{w}} = \\cos\\big(\\Delta_i^{\\setminus \\mathrm{BN}},\\ "
                    "\\mathrm{med}_k\\,\\Delta_k^{\\setminus \\mathrm{BN}}\\big)$$"], "new"),
        node("SC", ["[1b] critical-layer signal",
                    "$$s_i^{\\mathrm{c}} = \\frac{1}{k}\\sum_{\\ell \\in L^\\star} "
                    "\\cos\\big(\\Delta_i^{(\\ell)}, \\tilde r^{(\\ell)}\\big)$$",
                    "$L^\\star$: the $k = 5$ most disputed layers"], "new"),
        node("ZW", ["[2] robust z, two-sided", "$$z_i^{\\mathrm{w}} \\leftarrow -|z_i^{\\mathrm{w}}|$$"], "changed"),
        node("ZC", ["[2] robust z, two-sided", "$$z_i^{\\mathrm{c}} \\leftarrow -|z_i^{\\mathrm{c}}|$$"], "changed"),
        node("GW", ["[3] gap gate", "$$g = \\frac{\\max_k \\delta_k}{\\mathrm{med}_k\\,\\delta_k} \\ge 8\\ ?$$"],
             "new", "decision"),
        node("GC", ["[3] gap gate", "$$g = \\frac{\\max_k \\delta_k}{\\mathrm{med}_k\\,\\delta_k} \\ge 8\\ ?$$"],
             "new", "decision"),
        node("U", ["[1c] union of the two screens",
                   "$$z_i = \\min\\big(z_i^{\\mathrm{w}},\\ z_i^{\\mathrm{c}}\\big)$$"], "new"),
        node("EX", ["[4] $z_i < -2.5$", "in 3 rounds in a row?"], "changed", "decision"),
        node("OUT", ["left out this round", "never observed: the isolation test passes", "in the same round"],
             "same"),
        node("KEEP", ["kept clients"], "same"),
        node("EV", ["evidence", "$$E_i \\leftarrow 0.7\\,E_i + 0.3\\,z_i$$"], "same"),
        node("ISO", ["[4] $E_i < -1.5$ and $z_i < -1.5$", "in 3 rounds in a row?"], "changed", "decision"),
        node("PERM", ["isolated for good"], "same"),
        node("RW", ["[6] rewind trunk and root head",
                    "$$w \\leftarrow M \\odot w_{t^\\star} + (1 - M) \\odot w$$",
                    "$t^\\star$: before the first suspicious round"], "new"),
        node("RG", ["regroup by weight similarity"], "same"),
        node("PAR", ["parents: SCCF over kept members"], "same"),
        node("L0", ["[5] Global step: L0, replaces SCCF",
                    "$$\\Delta = \\mathrm{TM}_f\\Big(\\mathrm{NNM}_f\\big(\\mathrm{ARC}_f(\\Delta_1, \\dots, "
                    "\\Delta_n)\\big)\\Big)$$"], "new"),
        node("GLOB", ["Global model"], "same"),
        node("INF", ["[7] optional, at prediction: depth-exit guard",
                     "$$s(x) = 1 - \\tfrac{1}{3}\\sum_d e_d[\\hat y] > \\tau_i \\ \\Rightarrow\\ \\text{exits vote}$$"],
             "new"),
        edge("C", "UP"), edge("UP", "SW"), edge("UP", "SC"), edge("SW", "ZW"), edge("SC", "ZC"),
        edge("ZW", "GW"), edge("ZC", "GC"),
        edge("GW", "U", "no: $z \\leftarrow \\max(z, 0)$"), edge("GW", "U", "yes"),
        edge("GC", "U", "no: $z \\leftarrow \\max(z, 0)$"), edge("GC", "U", "yes"),
        edge("U", "EX"), edge("EX", "OUT", "yes"), edge("EX", "KEEP", "no"),
        edge("U", "EV"), edge("EV", "ISO"), edge("ISO", "PERM", "yes"), edge("PERM", "RW"),
        edge("KEEP", "RG"), edge("RG", "PAR"), edge("KEEP", "L0"), edge("L0", "GLOB"), edge("RW", "GLOB"),
        edge("GLOB", "INF"),
        CHANGE_LEGEND, STYLE])


DROPPED_LEGEND = legend(("unchanged part of the model", "same"), ("the tested component", "new"),
                        ("what it replaces or changes", "changed"))


def dropped_momentum() -> str:
    return "\n".join([
        "flowchart LR",
        node("UP", ["round-$t$ updates $\\Delta_i^{(t)}$", "(L0 alone, no screen)"], "same"),
        node("M", ["worker momentum, kept by the server",
                   "$$m_i^{(t)} = \\beta\\, m_i^{(t-1)} + (1-\\beta)\\,\\Delta_i^{(t)}, \\quad \\beta = 0.5$$"], "new"),
        node("L0", ["L0 on the momenta instead of the updates",
                    "$$\\Delta = \\mathrm{TM}_f\\Big(\\mathrm{NNM}_f\\big(\\mathrm{ARC}_f(m_1, \\dots, m_n)\\big)\\Big)$$"],
             "changed"),
        node("G", ["Global model $w \\leftarrow w + \\Delta$"], "same"),
        edge("UP", "M"), edge("M", "L0"), edge("L0", "G"),
        DROPPED_LEGEND, STYLE])


def dropped_output_signals() -> str:
    return "\n".join([
        "flowchart LR",
        node("UP", ["uploaded model $\\theta_i$ of client $i$"], "same"),
        node("PR", ["server runs $\\theta_i$ on 200 probe images $x_1..x_P$", "(FLTrust root set, no labels)"], "new"),
        node("PL", ["probe logits", "$$p_i = \\mathrm{vec}\\big(z_r(x_1), \\dots, z_r(x_P)\\big)$$",
                    "$$s_i = \\cos\\big(p_i,\\ \\mathrm{med}_k\\, p_k\\big)$$"], "new"),
        node("HG", ["head gap", "$$s_i = \\frac{1}{P}\\sum_{x} \\big[\\mathrm{KL}(q_r \\| q_l) + "
                    "\\mathrm{KL}(q_r \\| q_p)\\big]$$"], "new"),
        node("SIG", ["[1] screening signal (replaced)", "root head, whole update"], "changed"),
        node("Z", ["[2]-[4] robust z, two-sided, gap gate, patience, evidence", "unchanged (R3)"], "same"),
        edge("UP", "PR"), edge("PR", "PL"), edge("PR", "HG"), edge("PL", "Z", "or"), edge("HG", "Z", "or"),
        edge("SIG", "Z", "instead of", dotted=True),
        DROPPED_LEGEND, STYLE])


def dropped_sign_align() -> str:
    return "\n".join([
        "flowchart LR",
        node("UP", ["updates $\\Delta_i$ (weights only)"], "same"),
        node("P", ["principal sign over the reference clients",
                   "$$\\pi = \\mathrm{sgn}\\Big(\\sum_k \\mathrm{sgn}(\\Delta_k)\\Big)$$"], "new"),
        node("T", ["each client's top 30% coordinates by size", "$$T_i = \\mathrm{top}_{0.3d}\\,|\\Delta_i|$$"],
             "new"),
        node("R", ["share of them that agree with $\\pi$",
                   "$$s_i = \\frac{1}{|T_i|}\\sum_{j \\in T_i} \\mathbb{1}\\big[\\mathrm{sgn}(\\Delta_{i,j}) = \\pi_j\\big]$$"],
             "new"),
        node("Z", ["[2]-[4] unchanged (R3)"], "same"),
        node("SIG", ["[1] screening signal (replaced)"], "changed"),
        edge("UP", "P"), edge("UP", "T"), edge("P", "R"), edge("T", "R"), edge("R", "Z"),
        edge("SIG", "Z", "instead of", dotted=True),
        DROPPED_LEGEND, STYLE])


def dropped_critical() -> str:
    return "\n".join([
        "flowchart LR",
        node("UP", ["updates $\\Delta_i$, shared layers $\\ell$", "(personal heads left out)"], "same"),
        node("C", ["per layer: cosine to the layer's median",
                   "$$c_{i\\ell} = \\cos\\big(\\Delta_i^{(\\ell)},\\ \\mathrm{med}_k\\,\\Delta_k^{(\\ell)}\\big)$$"], "new"),
        node("D", ["the $k = 5$ most disputed layers", "$$L^\\star = \\mathrm{top}_5\\ \\mathrm{std}_i\\, c_{i\\ell}$$"],
             "new"),
        node("S", ["score", "$$s_i = \\frac{1}{5}\\sum_{\\ell \\in L^\\star} c_{i\\ell}$$"], "new"),
        node("Z", ["[2]-[4] unchanged (R3)"], "same"),
        node("SIG", ["[1] screening signal (replaced)"], "changed"),
        edge("UP", "C"), edge("C", "D"), edge("D", "S"), edge("S", "Z"), edge("SIG", "Z", "instead of", dotted=True),
        DROPPED_LEGEND, STYLE])


def dropped_head_agreement() -> str:
    return "\n".join([
        "flowchart LR",
        node("X", ["test input $x$ of client $i$", "(prediction time only)"], "same"),
        node("H", ["three heads on the shared trunk", "root $z_r$, parent $z_p$, local $z_l$"], "same"),
        node("E", ["FedHEP ensemble", "$$\\hat y_{\\mathrm{ens}} = \\arg\\max \\sum_h \\pi_h \\tilde z_h$$"], "same"),
        node("Q", ["personal heads agree", "and disagree with the ensemble?",
                   "$$\\hat y_p = \\hat y_l \\ne \\hat y_{\\mathrm{ens}}$$"], "new", "decision"),
        node("P", ["predict with the personal heads",
                   "$$z = \\frac{z_l}{\\sigma(z_l)} + \\frac{z_p}{\\sigma(z_p)}$$"], "new"),
        node("K", ["keep the ensemble"], "same"),
        edge("X", "H"), edge("H", "E"), edge("E", "Q"), edge("Q", "P", "yes"), edge("Q", "K", "no"),
        DROPPED_LEGEND, STYLE])


def dropped_f_fixed() -> str:
    return "\n".join([
        "flowchart LR",
        node("S", ["screen: excluded set $X$ this round", "(attackers caught so far)"], "same"),
        node("NOW", ["FedHEP-Guard: $f$ shrinks with the exclusions",
                     "$$f = \\max\\big(0, \\min(f_0 - |X|,\\ \\lfloor (n_{\\mathrm{kept}}-1)/2 \\rfloor)\\big)$$"],
             "changed"),
        node("FIX", ["tested: $f$ held at the assumed count",
                     "$$f = \\min\\big(f_0,\\ \\lfloor (n_{\\mathrm{kept}}-1)/2 \\rfloor\\big)$$"], "new"),
        node("L0", ["L0 over kept clients: ARC, NNM, TM", "TM drops $f$ values per side, per coordinate"], "same"),
        edge("S", "NOW"), edge("S", "FIX"), edge("NOW", "L0", "current"), edge("FIX", "L0", "tested"),
        DROPPED_LEGEND, STYLE])


def dropped_rewind_all() -> str:
    return "\n".join([
        "flowchart LR",
        node("I", ["client $i$ isolated in round $t$"], "same"),
        node("T", ["target round $t^\\star$", "first round of its evidence trail (at most 10 back)"], "same"),
        node("TR", ["FedHEP-Guard: restore trunk and root head",
                    "$$M_j = 1 \\text{ for trunk and } W_r, \\ 0 \\text{ for } W_p, W_l$$"], "changed"),
        node("ALL", ["tested: restore every shared coordinate",
                     "$$M_j = 1 \\text{ for all } j \\text{ (parent and local heads too)}$$"], "new"),
        node("W", ["Global model and every parent", "$$w \\leftarrow M \\odot w_{t^\\star} + (1 - M) \\odot w$$"], "same"),
        edge("I", "T"), edge("T", "TR"), edge("T", "ALL"), edge("TR", "W", "current"), edge("ALL", "W", "tested"),
        DROPPED_LEGEND, STYLE])


def shared_signal() -> str:
    return "\n".join([
        "flowchart LR",
        node("UP", ["client $i$'s update $\\Delta_i$ (weights; BatchNorm buffers left out)"], "same"),
        node("TR", ["trunk and root head", "shared by every client"], "same"),
        node("PH", ["parent head $W_p$", "shared inside a parent group only"], "gone"),
        node("LH", ["local head $W_l$", "one client only"], "gone"),
        node("W", ["whole update (FedHEP-Guard now)",
                   "$$v_i = \\Delta_i$$", "groups split by their parent heads"], "changed"),
        node("S", ["shared signal (Phase 8)", "$$v_i = \\Delta_i \\text{ restricted to trunk and } W_r$$"], "new"),
        node("U", ["union with the critical layers", "[1] of FedHEP-Guard, rest unchanged"], "same"),
        edge("UP", "TR"), edge("UP", "PH"), edge("UP", "LH"),
        edge("TR", "S"), edge("TR", "W"), edge("PH", "W"), edge("LH", "W"),
        edge("S", "U", "tested"), edge("W", "U", "now", dotted=True),
        legend(("unchanged", "same"), ("Phase 8: what is scored", "new"), ("FedHEP-Guard's whole-update signal", "changed"),
               ("left out of the shared signal", "gone")), STYLE])


def research_path() -> str:
    return "\n".join([
        "flowchart LR",
        node("P1", ["Phase 1", "reproduce FedAvg, FedHEP,", "Defended FedHEP", "matches the paper"], "k"),
        node("P2", ["Phase 2", "fair benchmark: attacks,", "backdoor, detection", "Defended never isolates;",
                    "backdoor 79%"], "k"),
        node("P3", ["Phase 3", "FedHEP+: robust z screen,", "permanent isolation, regroup",
                    "sign flip +8.3; backdoor 21%"], "k"),
        node("P4", ["Phase 4", "drill-down by parent", "failed: members alike"], "x"),
        node("P5", ["Phase 5", "classic rules in FedHEP", "none better overall"], "x"),
        node("FU", ["Follow-up diagnostics", "FedHEP+ fails at $\\alpha = 0.2$,", "misses ALIE and Min-Max,",
                    "backdoor persists"], "w"),
        node("P6", ["Phase 6", "FedHEP-Guard: L0, two-sided,", "gap gate, union screen, rewind"], "k"),
        node("B", ["Canonical benchmark", "every model, one machine"], "k"),
        edge("P1", "P2"), edge("P2", "P3"), edge("P3", "P4"), edge("P3", "P5"), edge("P4", "FU"),
        edge("P5", "FU"), edge("FU", "P6"), edge("P6", "B"),
        legend(("result carried forward", "k"), ("idea rejected", "x"), ("diagnosis of a failure", "w")),
        STYLE])



# ---- One diagram per step of the research path (docs/journey). Colours compare each model with the model the step
# is measured against on the path: green new, yellow changed, red dashed removed, grey unchanged.
Z_FORMULA = ("$$z_i = \\frac{s_i - \\mathrm{med}(s)}{\\max\\big(1.4826\\,\\mathrm{MAD}(s),\\ "
             "0.1\\,|\\mathrm{med}(s)|\\big)}$$")
EV_FORMULA = "$$E_i \\leftarrow 0.7\\,E_i + 0.3\\,z_i$$"
L0_FORMULA = ("$$\\Delta = \\mathrm{TM}_f\\Big(\\mathrm{NNM}_f\\big(\\mathrm{ARC}_f(\\Delta_1, \\dots, "
              "\\Delta_n)\\big)\\Big)$$")
GAP_FORMULA = "$$g = \\frac{\\max_k \\delta_k}{\\mathrm{med}_k\\,\\delta_k}$$"
FINDING_LEGEND = legend(("measured", "k"), ("cause or failure", "x"), ("what it points to", "w"))


def plus_screen(cls: str = "same") -> list[str]:
    """FedHEP+'s screen as the shared start of the variant diagrams."""
    return [
        node("UP", ["updates $\\Delta_i$ of clients not isolated"], "same"),
        node("S", ["score against the coordinate-wise median", "$$s_i = \\cos(v_i, \\tilde r)$$"], cls),
        node("Z", ["robust z-score", Z_FORMULA], cls),
        node("EV", ["evidence", EV_FORMULA], cls),
    ]


def readmission() -> str:
    return "\n".join([
        "flowchart TD", *plus_screen(),
        node("ISO", ["$$E_i < -1.5\\ ?$$"], "same", "decision"),
        node("PERM", ["isolated, but still scored every round", "against the kept clients' median and MAD"],
             "changed"),
        node("RA", ["$$E_i > -0.75\\ ?$$"], "new", "decision"),
        node("BACK", ["readmitted: in the next aggregation again"], "new"),
        node("AG", ["regroup, then parents and Global: SCCF over kept clients"], "same"),
        edge("UP", "S"), edge("S", "Z"), edge("Z", "EV"), edge("EV", "ISO"), edge("ISO", "PERM", "yes"),
        edge("PERM", "RA"), edge("RA", "BACK", "yes"), edge("RA", "PERM", "no"), edge("BACK", "AG"),
        CHANGE_LEGEND, STYLE])


def cap() -> str:
    return "\n".join([
        "flowchart TD", *plus_screen(),
        node("OUT", ["left out ($z_i < -2.5$) or isolated ($E_i < -1.5$)"], "same"),
        node("RA", ["readmission when $E_i > -0.75$"], "new"),
        node("CAP", ["more than $\\lfloor 0.34\\, n \\rfloor$ out?"], "new", "decision"),
        node("KEEP", ["keep out only the $\\lfloor 0.34\\, n \\rfloor$ lowest evidence", "the rest are put back"],
             "new"),
        node("AG", ["regroup, then parents and Global: SCCF over kept clients"], "same"),
        edge("UP", "S"), edge("S", "Z"), edge("Z", "EV"), edge("EV", "OUT"), edge("OUT", "RA"),
        edge("RA", "CAP"), edge("CAP", "KEEP", "yes"), edge("CAP", "AG", "no"), edge("KEEP", "AG"),
        CHANGE_LEGEND, STYLE])


def full_population() -> str:
    return "\n".join([
        "flowchart TD",
        node("UP", ["updates of every client not banned", "isolated ones included"], "changed"),
        node("S", ["score against the median over $\\mathcal{A}$",
                   "$$s_i = \\cos\\big(v_i,\\ \\mathrm{med}_{k \\in \\mathcal{A}}\\, v_k\\big)$$"], "changed"),
        node("Z", ["robust z over the same population",
                   "$$z_i = \\frac{s_i - \\mathrm{med}_{\\mathcal{A}}(s)}{\\max\\big(1.4826\\,"
                   "\\mathrm{MAD}_{\\mathcal{A}}(s),\\ 0.1\\,|\\mathrm{med}_{\\mathcal{A}}(s)|\\big)}$$",
                   "$\\mathcal{A}$: every client not banned, so the yardstick never shrinks"], "changed"),
        node("EV", ["evidence", EV_FORMULA], "same"),
        node("ISO", ["$$E_i < -1.5\\ ?$$"], "same", "decision"),
        node("PERM", ["isolated for good"], "same"),
        node("AG", ["parents and Global: SCCF over kept clients"], "same"),
        edge("UP", "S"), edge("S", "Z"), edge("Z", "EV"), edge("EV", "ISO"), edge("ISO", "PERM", "yes"),
        edge("ISO", "AG", "no"),
        CHANGE_LEGEND, STYLE])


def l0_round() -> str:
    return "\n".join([
        "flowchart TD",
        node("UP", ["updates $\\Delta_i$ from clients trained as in FedHEP"], "same"),
        node("PAR", ["parents: SCCF, norm bound $k = 2$"], "same"),
        node("ARC", ["ARC: clip the $k$ largest updates to the $(k{+}1)$-th norm",
                     "$$k = \\Big\\lfloor 2\\,\\frac{f}{n}\\,(n - f) \\Big\\rfloor$$"], "new"),
        node("NNM", ["NNM: replace each update by the mean of its $n - f$ nearest",
                     "$$\\tilde\\Delta_i = \\frac{1}{n - f}\\sum_{j \\in N_{n-f}(i)} \\Delta_j$$"], "new"),
        node("TM", ["trimmed mean: drop $f$ values per side, per coordinate", L0_FORMULA], "new"),
        node("G", ["Global model $w \\leftarrow w + \\Delta$"], "same"),
        node("OLD", ["Global SCCF trust weights and the trust ledger"], "gone"),
        node("NB", ["nobody is removed: every update is bounded instead"], "same"),
        edge("UP", "PAR"), edge("UP", "ARC"), edge("ARC", "NNM"), edge("NNM", "TM"), edge("TM", "G"),
        edge("OLD", "ARC", "replaced by", dotted=True), edge("TM", "NB", dotted=True),
        CHANGE_LEGEND, STYLE])


def r2_round() -> str:
    return "\n".join([
        "flowchart TD",
        node("UP", ["updates $\\Delta_i$ of clients not isolated"], "same"),
        node("S", ["FedHEP+'s score: root-head rows against the median", "$$s_i = \\cos(v_i, \\tilde r)$$"],
             "new"),
        node("Z", ["robust z-score", Z_FORMULA], "new"),
        node("TS", ["two-sided: a client far above the others counts too", "$$z_i \\leftarrow -|z_i|$$"], "new"),
        node("EV", ["evidence", EV_FORMULA], "new"),
        node("EX", ["$z_i < -2.5$ in 3 rounds in a row?"], "new", "decision"),
        node("ISO", ["$E_i < -1.5$ and $z_i < -1.5$ in 3 rounds in a row?"], "new", "decision"),
        node("OUT", ["left out this round", "never observed: with patience 3 the isolation test",
                     "passes in the same round, so the client is isolated instead"], "new"),
        node("PERM", ["isolated for good"], "new"),
        node("RG", ["regroup kept clients by weight similarity"], "new"),
        node("L0", ["Global step: L0 over kept clients", L0_FORMULA], "same"),
        edge("UP", "S"), edge("S", "Z"), edge("Z", "TS"), edge("TS", "EV"), edge("TS", "EX"),
        edge("EX", "OUT", "yes"), edge("EV", "ISO"), edge("ISO", "PERM", "yes"), edge("EX", "RG", "no"),
        edge("RG", "L0"),
        CHANGE_LEGEND, STYLE])


def r3_round() -> str:
    return "\n".join([
        "flowchart TD",
        node("UP", ["updates $\\Delta_i$ of clients not isolated"], "same"),
        node("Z", ["root-head score, robust z, two-sided", "$$z_i \\leftarrow -|z_i|$$"], "same"),
        node("D", ["sorted scores $s_{(1)} \\le \\dots \\le s_{(m)}$",
                   "neighbour gaps $\\delta_k = s_{(k+1)} - s_{(k)}$"], "new"),
        node("G", ["gap gate", GAP_FORMULA, "$$g \\ge 8\\ ?$$"], "new", "decision"),
        node("ON", ["the scores split: z counts this round"], "new"),
        node("OFF", ["one group only: nobody collects bad evidence", "$$z_i \\leftarrow \\max(z_i, 0)$$"], "new"),
        node("P", ["patience, evidence, isolation, L0: as in R2"], "same"),
        edge("UP", "Z"), edge("Z", "D"), edge("D", "G"), edge("G", "ON", "yes"), edge("G", "OFF", "no"),
        edge("ON", "P"), edge("OFF", "P"),
        CHANGE_LEGEND, STYLE])


def whole_update() -> str:
    return "\n".join([
        "flowchart LR",
        node("UP", ["client $i$'s update $\\Delta_i$"], "same"),
        node("RH", ["root-head rows of the client's classes", "1.5% of the weights"], "gone"),
        node("W", ["the whole weight update, BatchNorm buffers left out",
                   "$$s_i = \\cos\\big(\\Delta_i^{\\setminus \\mathrm{BN}},\\ "
                   "\\mathrm{med}_k\\,\\Delta_k^{\\setminus \\mathrm{BN}}\\big)$$"], "changed"),
        node("R", ["robust z, two-sided, gap gate 8, patience, evidence, L0", "unchanged (R3)"], "same"),
        edge("UP", "RH"), edge("UP", "W"), edge("W", "R"), edge("RH", "R", "before", dotted=True),
        CHANGE_LEGEND, STYLE])


def union_screen() -> str:
    return "\n".join([
        "flowchart TD",
        node("UP", ["updates $\\Delta_i$ of clients not isolated"], "same"),
        node("SW", ["whole-update signal $s_i^{\\mathrm{w}}$", "robust z, two-sided, gap gate 8"], "same"),
        node("SC", ["critical-layer signal",
                    "$$s_i^{\\mathrm{c}} = \\frac{1}{5}\\sum_{\\ell \\in L^\\star} "
                    "\\cos\\big(\\Delta_i^{(\\ell)}, \\mathrm{med}_k\\,\\Delta_k^{(\\ell)}\\big)$$",
                    "$L^\\star$: the 5 shared layers where clients disagree most this round",
                    "robust z, two-sided, its own gap gate"], "new"),
        node("U", ["union: either signal can flag the client",
                   "$$z_i = \\min\\big(z_i^{\\mathrm{w}},\\ z_i^{\\mathrm{c}}\\big)$$"], "new"),
        node("P", ["patience, evidence, isolation, regroup, L0", "unchanged"], "same"),
        edge("UP", "SW"), edge("UP", "SC"), edge("SW", "U"), edge("SC", "U"), edge("U", "P"),
        CHANGE_LEGEND, STYLE])


def rewind() -> str:
    return "\n".join([
        "flowchart TD",
        node("U", ["union screen: client $i$ isolated in round $t$"], "same"),
        node("B", ["the server keeps the Global model of the last 10 rounds"], "new"),
        node("T", ["target round $t^\\star$: the first round of the unbroken run of",
                   "$z_i < -2.5$ that ends now (at most 10 rounds back)"], "new"),
        node("M", ["restore the trunk and the root head of the Global model and of every parent",
                   "$$w \\leftarrow M \\odot w_{t^\\star} + (1 - M) \\odot w$$",
                   "$M = 1$ on trunk and $W_r$, $0$ on $W_p$ and $W_l$"], "new"),
        node("C", ["training continues without the isolated client"], "same"),
        node("NOTE", ["fires after every isolation, honest ones too"], "new"),
        edge("U", "T"), edge("B", "T"), edge("T", "M"), edge("M", "C"), edge("M", "NOTE", dotted=True),
        CHANGE_LEGEND, STYLE])


def exit_guard() -> str:
    return "\n".join([
        "flowchart TD",
        node("X", ["test input $x$ of client $i$ (prediction time only)"], "same"),
        node("E", ["FedHEP ensemble prediction $\\hat y$"], "same"),
        node("D", ["linear exits on early trunk layers $d = 1, 2, 3$",
                   "trained on the client's own clean data"], "new"),
        node("S", ["disagreement of the exits with $\\hat y$",
                   "$$s(x) = 1 - \\frac{1}{3}\\sum_d e_d[\\hat y]$$"], "new"),
        node("Q", ["$$s(x) > \\tau_i\\ ?$$", "$\\tau_i$ from the client's held-out split"], "new", "decision"),
        node("V", ["the exits vote"], "new"),
        node("K", ["keep $\\hat y$"], "same"),
        edge("X", "E"), edge("X", "D"), edge("E", "S"), edge("D", "S"), edge("S", "Q"), edge("Q", "V", "yes"),
        edge("Q", "K", "no"),
        CHANGE_LEGEND, STYLE])


def honest_isolation_causes() -> str:
    return "\n".join([
        "flowchart TD",
        node("M", ["honest clients isolated per run, no attack (GPU)",
                   "15 clients: 4.3; 30 clients: 14.7; 50 clients: 22.0"], "k"),
        node("C1", ["cause 1: the gap gate opens by chance",
                    "chance that $g \\ge 8$ with no attacker:", "13% at 12 clients, 51% at 30, 81% at 50"], "x"),
        node("C2", ["cause 2: the smaller parent groups drift away together",
                    "the whole-update signal includes the parent head $W_p$",
                    "parent membership explains about 64% of the z variance (Acer)"], "x"),
        node("F1", ["a threshold that grows with the number of clients;",
                    "calibrated per client count"], "w"),
        node("F2", ["shared signal (heads left out): removes cause 2,", "but misses backdoor attackers"], "w"),
        edge("M", "C1"), edge("M", "C2"), edge("C1", "F1"), edge("C2", "F2"),
        FINDING_LEGEND, STYLE])


def plus_failures() -> str:
    return "\n".join([
        "flowchart TD",
        node("P", ["FedHEP+: one-sided root-head screen, permanent isolation"], "k"),
        node("F1", ["1. honest but unusual clients isolated", "27 in 3 runs at D2 with no attack (Mac)"], "x"),
        node("F2", ["2. adaptive attackers not seen",
                    "ALIE and Min-Max sit closer to the median than honest clients", "0 of 9 caught (GPU, D1)"],
             "x"),
        node("F3", ["3. a backdoor that got in stays", "13.9% after 100 rounds, attackers isolated (GPU)"], "x"),
        node("G1", ["gap gate: act only when scores split"], "w"),
        node("G2", ["two-sided screen, whole-update and critical-layer signals"], "w"),
        node("G3", ["rewind on isolation"], "w"),
        edge("P", "F1"), edge("P", "F2"), edge("P", "F3"), edge("F1", "G1"), edge("F2", "G2"), edge("F3", "G3"),
        legend(("the model", "k"), ("failure", "x"), ("FedHEP-Guard's answer", "w")), STYLE])


def peer_reference() -> str:
    return "\n".join([
        "flowchart TD",
        node("Y", ["class set $Y_i$ of each client (its class mask)"], "same"),
        node("J", ["Jaccard similarity of class sets",
                   "$$J_{ij} = \\frac{|Y_i \\cap Y_j|}{|Y_i \\cup Y_j|}$$"], "new"),
        node("P", ["peers $P_i$: the $\\lceil \\kappa\\,(m - 1) \\rceil$ others with the largest $J_{ij}$",
                   "$\\kappa = 1/3$"], "new"),
        node("R", ["each client's own reference",
                   "$$\\tilde r_i = \\mathrm{med}_{j \\in P_i}\\, v_j, \\qquad s_i = \\cos(v_i, \\tilde r_i)$$"],
             "changed"),
        node("G", ["one global median reference $\\tilde r$"], "gone"),
        node("Z", ["robust z, two-sided, gap gates, union, patience, evidence", "unchanged"], "same"),
        edge("Y", "J"), edge("J", "P"), edge("P", "R"), edge("R", "Z"), edge("G", "R", "replaced by", dotted=True),
        CHANGE_LEGEND, STYLE])


def two_gates(low: str, cls_low: str) -> str:
    return "\n".join([
        "flowchart TD",
        node("Z", ["two-sided z per signal (whole update, critical layers)"], "same"),
        node("G", ["gap ratio of the round", GAP_FORMULA], "same"),
        node("LO", [f"low side ($z_i < 0$): counts if $g \\ge {low}$"], cls_low, "decision"),
        node("HI", ["high side ($z_i > 0$, folded to $-|z_i|$):", "counts only if $g \\ge 20$"], "new",
             "decision"),
        node("U", ["union, patience, evidence, isolation", "unchanged"], "same"),
        edge("Z", "G"), edge("G", "LO"), edge("G", "HI"), edge("LO", "U"), edge("HI", "U"),
        CHANGE_LEGEND, STYLE])


def high_gate() -> str:
    return two_gates("8", "same")


def low_gate() -> str:
    return two_gates("6", "changed")


def sentence() -> str:
    return "\n".join([
        "flowchart TD",
        node("I", ["union screen isolates client $i$"], "same"),
        node("S", ["sentence: out for 5 rounds"], "new"),
        node("B", ["comes back with its evidence reset", "$$E_i \\leftarrow 0$$"], "new"),
        node("P", ["probation (variant): isolated again", "after 1 bad round instead of 3"], "new"),
        node("Q", ["isolated a second time?"], "new", "decision"),
        node("PERM", ["isolated for good"], "changed"),
        node("OLD", ["permanent at the first isolation"], "gone"),
        edge("I", "S"), edge("S", "B"), edge("B", "P", dotted=True), edge("B", "Q"), edge("Q", "PERM", "yes"),
        edge("OLD", "I", "before", dotted=True),
        CHANGE_LEGEND, STYLE])


def single_signal_sentence() -> str:
    return "\n".join([
        "flowchart TD",
        node("I", ["union screen isolates client $i$"], "same"),
        node("T", ["two-signal: both signals' gated $z < -1.5$", "in one of its last 5 scored rounds?"], "new",
             "decision"),
        node("PERM", ["isolated for good"], "same"),
        node("S", ["sentence: back after 5 rounds, evidence reset;", "second isolation permanent"], "new"),
        edge("I", "T"), edge("T", "PERM", "yes"), edge("T", "S", "no: one signal only"),
        CHANGE_LEGEND, STYLE])


def candidate() -> str:
    return "\n".join([
        "flowchart TD",
        node("U", ["union screen: two signals, two-sided"], "same"),
        node("G", ["gap gate: low side 6, high side 20", "(FedHEP-Guard: 8 on both sides)"], "changed"),
        node("B", ["bad round: $b_i(t) = 1$ when the gated $z_i < -1.5$"], "same"),
        node("W", ["window: 3 bad rounds among the last 5 scored rounds",
                   "$$\\sum_{t' \\in T_i} b_i(t') \\ge 3 \\ \\text{and}\\ E_i < -1.5$$",
                   "(FedHEP-Guard: 3 in a row; a clean round resets the count)"], "changed"),
        node("PERM", ["isolated for good"], "same"),
        node("RW", ["rewind trunk and root head; L0 Global step"], "same"),
        edge("U", "G"), edge("G", "B"), edge("B", "W"), edge("W", "PERM", "yes"), edge("PERM", "RW"),
        CHANGE_LEGEND, STYLE])


def budget() -> str:
    return "\n".join([
        "flowchart TD",
        node("D", ["clients due for isolation this round", "(the candidate's window rule)"], "same"),
        node("O", ["sorted by evidence, lowest first"], "new"),
        node("Q", ["isolated so far $< \\lceil 1.5\\, f_0 \\rceil$ ?"], "new", "decision"),
        node("I", ["isolated for good; rewind"], "same"),
        node("K", ["stays in this round", "(the budget is spent)"], "new"),
        edge("D", "O"), edge("O", "Q"), edge("Q", "I", "yes"), edge("Q", "K", "no"),
        CHANGE_LEGEND, STYLE])


def backdoor_growth() -> str:
    return "\n".join([
        "flowchart TD",
        node("A", ["rounds 1-15: 3 attackers train the backdoor", "rounds 16-30: they train honestly"], "k"),
        node("FA", ["FedAvg: one shared model",
                    "lower at round 30 in 5 of 6 runs", "e.g. 68.6% to 58.7%"], "k"),
        node("FH", ["FedHEP and Defended FedHEP: three heads",
                    "higher at round 30 in all 12 runs", "22-33% at the stop to 54-75%", "most in the root head"],
             "x"),
        node("H", ["candidate causes, not yet tested:",
                   "the root head is trained by every client and clean data never contain the trigger;",
                   "the class mask; heads trained only on each client's own classes"], "w"),
        node("E", ["ruled out (Acer c24): the local epochs", "FedAvg with 5 still holds or loses it;",
                   "FedHEP with 3 still grows it in all 6 runs"], "k"),
        edge("A", "FA"), edge("A", "FH"), edge("FH", "H"), edge("FH", "E"),
        legend(("measured (Acer c20, c24)", "k"), ("the surprise", "x"), ("open question", "w")), STYLE])


def guard_v2() -> str:
    return "\n".join([
        "flowchart TD",
        node("C", ["the candidate: union screen, gates 6 / 20,", "3 bad rounds in any 5"], "same"),
        node("I", ["client newly isolated this round"], "same"),
        node("Q", ["flagged by both signals (whole update and critical layers)",
                   "in one of its last 5 scored rounds?"], "new", "decision"),
        node("RW", ["rewind trunk and root head"], "same"),
        node("NR", ["no rewind: isolated only"], "new"),
        node("F", ["Global step: assumed attackers", "$$f = \\max(f_0 - |X|,\\ \\lceil 0.5 f_0 \\rceil)$$",
                   "(the candidate: f can fall to 0)"], "changed"),
        edge("C", "I"), edge("I", "Q"), edge("Q", "RW", "yes"), edge("Q", "NR", "no"), edge("RW", "F"),
        edge("NR", "F"), CHANGE_LEGEND, STYLE])


def handover() -> str:
    return "\n".join([
        "flowchart TD",
        node("E", ["rounds 1-10: FedHEP-Guard or the candidate", "(gated union screen, rewind, L0)"], "same"),
        node("K", ["after round 10: clients isolated so far stay isolated;", "everyone else restarts with E = 0"],
             "new"),
        node("P", ["rounds 11-30: FedHEP+'s screen", "root-head rows against the median, one-sided,",
                   "no gate, one bad round counts, SCCF; no rewind"], "new"),
        node("X", ["alternative tested: the same screen, nobody new isolated;",
                   "a flagged client sits out that round"], "changed"),
        edge("E", "K"), edge("K", "P", "plus"), edge("K", "X", "exclude_only"), CHANGE_LEGEND, STYLE])


def shared_target() -> str:
    return "\n".join([
        "flowchart TD",
        node("UP", ["uploads of the clients not isolated so far", "(the private head is not sent)"], "same"),
        node("S", ["share of client $i$'s root-head change that sits in class $c$",
                   "$$s_{ic} = \\frac{\\|\\Delta W_{ic}\\|^4}{\\sum_{c'} \\|\\Delta W_{ic'}\\|^4}$$"], "new"),
        node("R", ["what clients push beyond the median client, added up",
                   "$$r_c = \\frac{C}{n} \\sum_i \\max(0,\\ s_{ic} - \\mathrm{median}_j\\, s_{jc})$$"], "new"),
        node("Q", ["some class with $r_c > 4$ and", "$r_c > 2.5$ times the third-largest ratio?"], "new",
             "decision"),
        node("F", ["the clients behind it (excess of 0.15 or more,", "two of them or a class caught before)",
                   "are left out this round"], "new"),
        node("I", ["flagged in two rounds: isolated for good"], "new"),
        node("L0", ["L0: ARC clip, nearest-neighbour mix, trimmed mean", "over the clients that are left"], "same"),
        node("G", ["Global model"], "same"),
        edge("UP", "S"), edge("S", "R"), edge("R", "Q"), edge("Q", "F", "yes"), edge("Q", "L0", "no: nobody is touched"),
        edge("F", "I"), edge("F", "L0"), edge("L0", "G"), CHANGE_LEGEND, STYLE])


def head_tests() -> str:
    return "\n".join([
        "flowchart TD",
        node("UP", ["change $\\Delta W_i$ of the shared root head, one row per class,", "from every client not isolated so far"],
             "same"),
        node("T", ["1. Shared target", "do several clients push the same class?", "$$r_c > 4$$", "finds: backdoors"], "same"),
        node("Z", ["2. Zero sum", "do the rows add up to zero, as training makes them?",
                   "$$\\frac{\\|g_i - \\mathrm{median}_j\\, g_j\\|}{\\|\\Delta W_i\\|} > 0.05,\\quad g_i = \\sum_c \\Delta W_{ic}$$",
                   "finds: Min-Max, ALIE, noise"], "new"),
        node("U", ["3. Undo", "does it reverse what the head has learned?",
                   "$$\\mathrm{mean}_t\\,\\cos(\\Delta W_i,\\ W') < 0$$", "finds: sign flip"], "new"),
        node("P", ["4. Peers", "do its classes look like the others' same classes?",
                   "$$\\mathrm{mean}_t\\,\\frac{p_i}{\\mathrm{median}_j\\, p_j} < 0.5$$", "finds: label flip, noise"], "new"),
        node("F", ["any test says yes: left out this round", "in two rounds: isolated for good"], "changed"),
        node("M", ["plain mean of the clients that pass", "(no attacker count is assumed)"], "changed"),
        node("G", ["Global model"], "same"),
        *[edge("UP", x) for x in "TZUP"], *[edge(x, "F") for x in "TZUP"], edge("F", "M"), edge("M", "G"),
        legend(("as in L0 with the shared-target test", "same"), ("new", "new"), ("changed", "changed")),
        "  G ~~~ LEG", STYLE])


def head_tests_round3() -> str:
    return "\n".join([
        "flowchart TD",
        node("UP", ["change $\\Delta W_i$ of the shared root head, one row per class,", "from every client not isolated so far"],
             "same"),
        node("T", ["1. Shared target, every round", "do several clients push the same class?", "$$r_c > 4$$",
                   "finds: backdoors"], "same"),
        node("Z", ["2. Zero sum, every round", "do the rows add up to zero, as training makes them?",
                   "$$\\frac{\\|g_i - \\mathrm{median}_j\\, g_j\\|}{\\|\\Delta W_i\\|} > 0.05,\\quad g_i = \\sum_c \\Delta W_{ic}$$",
                   "finds: Min-Max, ALIE, noise"], "same"),
        node("U", ["3. Undo, from round 3", "does it reverse what the head has learned?",
                   "$$a_i = \\mathrm{mean}_{t \\geq 3}\\,\\cos(\\Delta W_i,\\ W')$$", "$$a_i < 0.15\\,\\mathrm{median}_j\\, a_j$$",
                   "finds: sign flip"], "changed"),
        node("P", ["4. Peers, from round 3", "do its classes look like the others' same classes?",
                   "$$\\mathrm{mean}_{t \\geq 3}\\,\\frac{p_i}{\\mathrm{median}_j\\, p_j} < 0.3$$", "finds: label flip"], "changed"),
        node("F", ["any test says yes: left out this round", "in two rounds: isolated for good"], "same"),
        node("M", ["plain mean of the clients that pass", "(no attacker count is assumed)"], "same"),
        node("G", ["Global model"], "same"),
        *[edge("UP", x) for x in "TZUP"], *[edge(x, "F") for x in "TZUP"], edge("F", "M"), edge("M", "G"),
        legend(("as in the first four tests (h4)", "same"), ("changed: starts at round 3, new limit", "changed")),
        "  G ~~~ LEG", STYLE])


def own_past() -> str:
    return "\n".join([
        "flowchart TD",
        node("UP", ["change $\\Delta W_i^t$ of the shared root head, one row per class,",
                    "from every client not isolated so far"], "same"),
        node("Q", ["round $t \\leq 20$?"], "same", "decision"),
        node("E", ["Compared with the other clients", "1. shared target ($r_c > 4$)",
                   "3. undo and 4. peers, from round 3", "as in h6"], "same"),
        node("L", ["Compared with its own past", "1. shared target, and the class must be new for the client:",
                   "$$s_{ic}^t - \\max_{10\\ \\mathrm{rounds}} s_{ic} \\geq 0.15$$",
                   "3. undo and 4. peers have stopped"], "new"),
        node("O", ["2. zero sum, every round, as in h6", "5. own past, from round 3:",
                   "$$o_i^t = \\cos\\Big(\\Delta W_i^t,\\ \\sum_{u<t} \\frac{\\Delta W_i^u}{\\|\\Delta W_i^u\\|}\\Big) < 0$$",
                   "over the rounds in which it was not flagged,", "or its change is suddenly longer:",
                   "$$\\|\\Delta W_i^t\\| > 1.5\\,\\max_{10\\ \\mathrm{rounds}} \\|\\Delta W_i\\|$$"], "new"),
        node("F", ["any test says yes: left out this round", "in two rounds: isolated for good"], "same"),
        node("M", ["plain mean of the clients that pass", "(no attacker count is assumed)"], "same"),
        node("G", ["Global model"], "same"),
        edge("UP", "Q"), edge("Q", "E", "yes"), edge("Q", "L", "no"), edge("UP", "O"),
        *[edge(x, "F") for x in "ELO"], edge("F", "M"), edge("M", "G"),
        legend(("as in h6", "same"), ("new in h9", "new")), "  G ~~~ LEG", STYLE])


def first_rounds() -> str:
    return "\n".join([
        "flowchart TD",
        node("UP", ["rounds 1 to 4: excess $x_{ic}^t$ of client $i$ in class $c$,",
                    "and its change $\\Delta W_i^t$ of the shared root head", "both are only added up"], "new"),
        node("R", ["after round 4: average ratio of every class", "($C$ classes, $n$ clients)",
                   "$$\\bar r_c = \\frac{C}{n} \\sum_i \\bar x_{ic},\\quad \\bar x_{ic} = \\frac{1}{4} \\sum_{t \\leq 4} x_{ic}^t$$"],
             "new"),
        node("Q", ["$\\bar r_c > 2.3$?"], "new", "decision"),
        node("K", ["candidates: clients with $\\bar x_{ic} \\geq 0.06$", "do their changes of row $c$ point the same way?",
                   "$$\\cos\\Big(u_{ic},\\ \\sum_{j \\neq i} \\bar x_{jc} \\frac{u_{jc}}{\\|u_{jc}\\|}\\Big) \\geq 0.4$$",
                   "$u_{ic}$: row $c$ of the changes of client $i$ in rounds 2 to 4, added up"], "new"),
        node("I", ["isolated at once; until round 20 a client whose", "change of row $c$ points their way (0.3) follows"], "new"),
        node("H", ["honest clients who own the class: they stay"], "new"),
        node("N", ["nothing happens"], "same"),
        node("G", ["all tests of h9 go on as before, in every round"], "same"),
        edge("UP", "R"), edge("R", "Q"), edge("Q", "K", "yes"), edge("Q", "N", "no"), edge("K", "I", "yes"),
        edge("K", "H", "no"), *[edge(x, "G") for x in "IHN"],
        legend(("as in h9", "same"), ("new in h11 and h12", "new")), "  G ~~~ LEG", STYLE])


DIAGRAMS = {
    "01_fedavg_round": fedavg, "02_fedhep_model": fedhep_model, "03_fedhep_round": fedhep_round,
    "04_defended_round": defended_round, "05_fedhep_plus_round": plus_round, "06_drill_down": drill_down,
    "07_phase5_rules": phase5_rules, "08_fedhep_guard_round": guard_round, "10_research_path": research_path,
    "11_dropped_momentum": dropped_momentum, "12_dropped_output_signals": dropped_output_signals,
    "13_dropped_sign_align": dropped_sign_align, "14_dropped_critical": dropped_critical,
    "15_dropped_head_agreement": dropped_head_agreement, "16_dropped_f_fixed": dropped_f_fixed,
    "17_dropped_rewind_all": dropped_rewind_all, "18_shared_signal": shared_signal,
    "19_readmission": readmission, "20_cap": cap, "21_full_population": full_population, "22_l0_round": l0_round,
    "23_r2_round": r2_round, "24_r3_gap_gate": r3_round, "25_whole_update": whole_update,
    "26_union_screen": union_screen, "27_rewind": rewind, "28_exit_guard": exit_guard,
    "29_honest_isolation_causes": honest_isolation_causes, "30_fedhep_plus_failures": plus_failures,
    "31_peer_reference": peer_reference, "32_high_gate": high_gate, "33_low_gate": low_gate,
    "34_sentence": sentence, "35_single_signal_sentence": single_signal_sentence, "36_candidate": candidate,
    "39_guard_v2": guard_v2, "40_handover": handover, "41_shared_target": shared_target,
    "42_head_tests": head_tests, "43_head_tests_round3": head_tests_round3,
    "44_own_past": own_past, "45_first_rounds": first_rounds,
    "37_isolation_budget": budget, "38_backdoor_growth": backdoor_growth,
}


def main() -> None:
    SRC.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    only = set(sys.argv[1:])
    for name, build in DIAGRAMS.items():
        if only and name not in only:
            continue
        source = SRC / f"{name}.mmd"
        source.write_text(build() + "\n")
        subprocess.run(["mmdc", "-i", str(source), "-o", str(OUT / f"{name}.png"), "-b", "#fcfcfb", "-s", "3",
                        "-w", "1600"], check=True, capture_output=True)
        print(f"wrote docs/report/figures/diagrams/{name}.png")


if __name__ == "__main__":
    main()
