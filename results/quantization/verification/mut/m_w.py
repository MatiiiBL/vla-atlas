"""Simulated integer quantisation of the SmolVLA policy, for the quantisation-robustness study.

Apple Silicon has no int8/int4 matmul path that PyTorch's MPS backend exposes, so this simulates one
("fake quantisation"): every quantised weight and activation is rounded to the integer grid it would
have on an integer accelerator (an FPGA, say) and multiplied back by its scale, and the matmul then runs
in float32. Integer arithmetic accumulates exactly and float32 rounds the products of grid values far
below one grid step, so the result is what the integer layer would compute, to float32 precision. The
memory and speed of a real integer kernel are not simulated: measured latency and memory are those of
the simulation, and storage at the arm's bit width is reported separately (`report["storage_mb"]`).

Arms (`--quant` in scripts/run_sweep.py, QUANT in scripts/overnight.sh):

  fp32     the reference: the checkpoint exactly as lerobot loads it; `quantize_policy` returns without
           touching the policy. "fp32" names the unquantised arm, not a dtype: SmolVLA-LIBERO's VLM
           (vision encoder, connector, LLM) and action expert are stored and run in bfloat16; only the
           five small heads and the expert's 32 cross-attention k/v projections (16 layers x k, v) are
           float32.
  w8       int8 weights, activations unchanged (weight-only)
  w4       int4 weights, activations unchanged (weight-only)
  w8a8     int8 weights and int8 inputs to every quantised layer
  w4a8     int4 weights and int8 inputs

  Variants (same grammar, for the fidelity check and ablations):
  fp32lin  control: the quantised layers' code path (float32 matmul of the upcast weights) with no
           rounding at all, which separates "bf16 matmul -> float32 matmul" from quantisation
  ...gN    weights in groups of N inputs, one scale per (output channel, group): w4g32. For a Linear a
           group is N consecutive input features; for the patch Conv2d, N consecutive entries of the
           flattened (input channel, kernel row, kernel column) axis
  ...a8t   one activation scale per tensor instead of per token: w8a8t
  ...p2    power-of-two scales (fixed point: a shift instead of a multiply): w8a8p2
  ...:c+c  quantise only these components (vision, connector, llm, expert, heads): w4:expert

  Grammar: fp32 | fp32lin | w(8|4)[g<N>][a8[t]][p2][:<component>[+<component>...]]

What is quantised (`COMPONENTS`): the weight of every nn.Linear and nn.Conv2d that runs at inference:

  vision     SigLIP encoder: patch-embedding Conv2d, 12 layers x (q, k, v, out_proj, fc1, fc2)
  connector  the pixel-shuffle projection (one Linear)
  llm        SmolVLM2 text model: 32 layers x (q, k, v, o, gate, up, down)
  expert     action expert: 32 layers x (q, k, v, o, gate, up, down)
  heads      state_proj, action_in_proj, action_out_proj, action_time_mlp_in, action_time_mlp_out

What stays as loaded (bf16/fp32): token and vision-position embeddings (lookups, not matmuls), every
LayerNorm and RMSNorm, all biases (an integer layer keeps its bias in int32 at the product scale, which
is exact; here it is added in float32), rotary embeddings, attention scores, softmax and the
probability-value product (activation x activation), the KV cache, residual additions, the
sinusoidal time embedding, the flow-matching noise and Euler steps, state/action (un)normalisation,
and lm_head (in the checkpoint but never executed by SmolVLA). Any other Linear/Conv2d raises, so a
model with a different layout is not quantised silently in part.

Weights: symmetric, restricted range, no zero point, one scale per output channel (per (channel,
group) with gN): s = max|w| / qmax, q = clamp(round(w / s), -qmax, qmax), qmax = 2^(bits-1) - 1
(127 for int8, 7 for int4; so at most 255 or 15 distinct values per channel). round() is
round-half-to-even. A channel that is all zero keeps scale 1 (its codes are 0). With p2 the scale is
rounded up to a power of two, so nothing clips. Computed once, on the CPU in float32 (deterministic),
then moved to the policy's device. A bf16 layer's `.weight` is overwritten with the bf16 rounding of
the quantised values (so code that reads `.weight` still sees quantised weights), and its matmul uses
the exact float32 values (`_qr_weight`); a float32 layer's `.weight` holds the quantised values.

Activations (a8): the input of every quantised layer, dynamic (scale computed from each input, no
calibration data, so nothing is fitted to the evaluation frames): per token, one scale per row
(max |x| over the feature dimension), or per tensor with `t`. The patch-embedding Conv2d's input (the
pixels, in [-1, 1]) always gets one scale per tensor (one image at a time). Same symmetric
round-and-clamp as the weights, with qmax = 127. Layer outputs are not quantised (an integer layer
dequantises its int32 accumulator before the next float op); they are cast back to the layer's dtype.

Every quantised layer computes `F.linear(Q(x).float(), Q(W) in float32, bias.float()).to(x.dtype)`
(Conv2d likewise) via a per-instance `forward`; the modules keep their type, parameter names and
dtypes, so SmolVLA's own dtype casts (it casts inputs to `q_proj.weight.dtype`) behave as before.
"""
from __future__ import annotations

import re
import types
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import nn

COMPONENT_PREFIXES = {
    "vision": ("model.vlm_with_expert.vlm.model.vision_model.",),
    "connector": ("model.vlm_with_expert.vlm.model.connector.",),
    "llm": ("model.vlm_with_expert.vlm.model.text_model.",),
    "expert": ("model.vlm_with_expert.lm_expert.",),
}
HEADS = ("model.state_proj", "model.action_in_proj", "model.action_out_proj", "model.action_time_mlp_in",
         "model.action_time_mlp_out")
COMPONENTS = ("vision", "connector", "llm", "expert", "heads")
NOT_EXECUTED = ("model.vlm_with_expert.vlm.lm_head",)  # in the checkpoint, never called by SmolVLA
WEIGHT_TYPES = (nn.Linear, nn.Conv2d)

_ARM = re.compile(r"^w(?P<w>8|4)(?:g(?P<g>[1-9]\d*))?(?P<a>a8(?P<at>t)?)?(?P<p2>p2)?"
                  r"(?::(?P<comps>[a-z]+(?:\+[a-z]+)*))?$")


@dataclass(frozen=True)
class QuantSpec:
    name: str
    w_bits: int | None = None  # None: weights keep their values
    a_bits: int | None = None  # None: activations keep their values
    w_group: int | None = None  # None: one scale per output channel
    a_per_tensor: bool = False  # False: one activation scale per token
    pow2: bool = False  # power-of-two scales
    components: tuple[str, ...] = COMPONENTS
    reference: bool = False  # fp32: nothing is touched


def parse_arm(name: str) -> QuantSpec:
    """An arm name -> its spec; raises ValueError for anything outside the grammar (module docstring)."""
    if name == "fp32":
        return QuantSpec(name="fp32", reference=True)
    if name == "fp32lin":
        return QuantSpec(name="fp32lin")
    m = _ARM.match(name)
    if m is None:
        raise ValueError(f"unknown quantisation arm {name!r}; expected fp32, fp32lin or "
                         "w(8|4)[g<N>][a8[t]][p2][:<component>[+<component>...]], e.g. w8, w4, w8a8, w4a8")
    comps = tuple(m["comps"].split("+")) if m["comps"] else COMPONENTS
    bad = [c for c in comps if c not in COMPONENTS]
    if bad or len(set(comps)) != len(comps):
        raise ValueError(f"arm {name!r}: components must be distinct names from {COMPONENTS}, got {comps}")
    return QuantSpec(name=name, w_bits=int(m["w"]), a_bits=8 if m["a"] else None,
                     w_group=int(m["g"]) if m["g"] else None, a_per_tensor=bool(m["at"]), pow2=bool(m["p2"]),
                     components=tuple(c for c in COMPONENTS if c in comps))


def qmax(bits: int) -> int:
    return 2 ** (bits - 1) - 1


def _scale(amax: torch.Tensor, bits: int, pow2: bool) -> torch.Tensor:
    s = torch.where(amax > 0, amax / qmax(bits), torch.ones_like(amax))
    if pow2:
        s = torch.exp2(torch.ceil(torch.log2(s)))
    return s


def fake_quant_weight(w: torch.Tensor, bits: int, group: int | None = None,
                      pow2: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Symmetric per-output-channel (or per-group) fake quantisation of a weight (dim 0 = output channels).
    Returns (dequantised float32 weight, integer codes as int8, scales (out, n_groups))."""
    w32 = w.detach().to(torch.float32)
    flat = w32.reshape(w32.shape[0], -1)
    n_in = flat.shape[1]
    g = n_in if group is None else group
    if n_in % g:
        raise ValueError(f"group size {g} does not divide the {n_in} inputs of a weight of shape {tuple(w.shape)}")
    grouped = flat.reshape(flat.shape[0], n_in // g, g)
    s = _scale(grouped.abs().amax(dim=-1, keepdim=True), bits, pow2)
    q = torch.clamp(torch.floor(grouped / s), -qmax(bits), qmax(bits))
    deq = (q * s).reshape(w.shape)
    return deq, q.to(torch.int8).reshape(w.shape), s.squeeze(-1)


def fake_quant_act(x: torch.Tensor, bits: int, per_tensor: bool = False, pow2: bool = False) -> torch.Tensor:
    """Symmetric dynamic fake quantisation of an activation (float32 in, float32 out): one scale per token
    (last dimension = features) or one per tensor."""
    amax = x.abs().amax() if per_tensor else x.abs().amax(dim=-1, keepdim=True)
    s = _scale(amax, bits, pow2)
    return torch.clamp(torch.round(x / s), -qmax(bits), qmax(bits)) * s


def _weight32(self) -> torch.Tensor:
    return self._qr_weight if self._qr_weight is not None else self.weight


def _bias32(self) -> torch.Tensor | None:
    return None if self.bias is None else self.bias.to(torch.float32)


def _linear_forward(self, x: torch.Tensor) -> torch.Tensor:
    spec: QuantSpec = self._qr_spec
    x32 = x.to(torch.float32)
    if spec.a_bits:
        x32 = fake_quant_act(x32, spec.a_bits, spec.a_per_tensor, spec.pow2)
    return F.linear(x32, _weight32(self), _bias32(self)).to(x.dtype)


def _conv_forward(self, x: torch.Tensor) -> torch.Tensor:
    spec: QuantSpec = self._qr_spec
    x32 = x.to(torch.float32)
    if spec.a_bits:
        x32 = fake_quant_act(x32, spec.a_bits, per_tensor=True, pow2=spec.pow2)
    return nn.Conv2d._conv_forward(self, x32, _weight32(self), _bias32(self)).to(x.dtype)


def component_of(name: str) -> str | None:
    if name in HEADS:
        return "heads"
    for comp, prefixes in COMPONENT_PREFIXES.items():
        if name.startswith(prefixes):
            return comp
    return None


def targets(policy: nn.Module, spec: QuantSpec) -> list[tuple[str, nn.Module, str]]:
    """(name, module, component) of every layer the spec quantises, in module order."""
    out = []
    for name, mod in policy.named_modules():
        if not isinstance(mod, WEIGHT_TYPES):
            continue
        comp = component_of(name)
        if comp is None:
            if name in NOT_EXECUTED:
                continue
            raise ValueError(f"{type(mod).__name__} {name!r} belongs to no known component; atlas/quantize.py "
                             "knows SmolVLA's layout only")
        if comp in spec.components:
            out.append((name, mod, comp))
    return out


def _quantize_module(mod: nn.Module, spec: QuantSpec) -> None:
    w = mod.weight
    if spec.w_bits:
        deq, _, _ = fake_quant_weight(w.detach().cpu(), spec.w_bits, spec.w_group, spec.pow2)
    else:
        deq = w.detach().cpu().to(torch.float32)
    deq = deq.to(w.device)
    with torch.no_grad():
        w.copy_(deq.to(w.dtype))  # float32 layers: exact; bf16 layers: the bf16 rounding of the grid values
    mod.register_buffer("_qr_weight", None if w.dtype == torch.float32 else deq, persistent=False)
    mod._qr_spec = spec
    mod.forward = types.MethodType(_linear_forward if isinstance(mod, nn.Linear) else _conv_forward, mod)


def _storage_mb(policy: nn.Module, quantised: dict[str, nn.Module], spec: QuantSpec) -> dict[str, float]:
    """Bytes to store the executed parameters (lm_head excluded): as loaded, and with every quantised weight at
    spec.w_bits plus one 16-bit scale per channel or group. Arithmetic, not a measurement."""
    skip = {f"{n}.weight" for n in NOT_EXECUTED} | {f"{n}.bias" for n in NOT_EXECUTED}
    ref = new = 0
    for pname, p in policy.named_parameters():
        if pname in skip:
            continue
        size = p.numel() * p.element_size()
        ref += size
        mod_name, _, leaf = pname.rpartition(".")
        if leaf == "weight" and mod_name in quantised and spec.w_bits:
            out_ch, n_in = p.shape[0], p.numel() // p.shape[0]
            n_scales = out_ch * (n_in // (spec.w_group or n_in))
            new += p.numel() * spec.w_bits / 8 + n_scales * 2
        else:
            new += size
    return {"reference": round(ref / 2**20, 3), "at_arm_bits": round(new / 2**20, 3)}


def _kept_as_loaded(policy: nn.Module, quantised: dict[str, nn.Module]) -> dict[str, int]:
    """Parameters left as loaded, by kind. Raises on a parameter outside Linear/Conv2d/Embedding/norm layers."""
    kept = {"embeddings": 0, "norms": 0, "biases": 0, "lm_head (not executed)": 0, "weights of other components": 0}
    for name, mod in policy.named_modules():
        for pname, p in mod.named_parameters(recurse=False):
            if name in NOT_EXECUTED:
                kept["lm_head (not executed)"] += p.numel()
            elif isinstance(mod, nn.Embedding):
                kept["embeddings"] += p.numel()
            elif isinstance(mod, WEIGHT_TYPES):
                if pname == "bias":
                    kept["biases"] += p.numel()
                elif name not in quantised:
                    kept["weights of other components"] += p.numel()
            elif "norm" in type(mod).__name__.lower():
                kept["norms"] += p.numel()  # LayerNorm / RMSNorm scales (and LayerNorm shifts)
            else:
                raise RuntimeError(f"parameter {name}.{pname} of a {type(mod).__name__} is in no Linear, Conv2d, "
                                   "Embedding or norm layer; atlas/quantize.py does not know whether it should be "
                                   "quantised")
    return kept


def quantize_policy(policy: nn.Module, arm: str | QuantSpec) -> dict:
    """Quantise `policy` in place (see the module docstring) and return a JSON-able report of what changed.
    The fp32 arm returns at once and touches nothing."""
    spec = parse_arm(arm) if isinstance(arm, str) else arm
    if spec.reference:
        return {"arm": spec.name, "spec": asdict(spec), "quantised_modules": 0}
    if getattr(policy, "_qr_spec", None) is not None:
        raise RuntimeError(f"policy is already quantised ({policy._qr_spec.name}); load a fresh one")
    found = targets(policy, spec)
    if not found:
        raise ValueError(f"arm {spec.name!r} matched no layers")
    if spec.w_group:  # check every layer before changing any
        for name, mod, _ in found:
            n_in = mod.weight.numel() // mod.weight.shape[0]
            if n_in % spec.w_group:
                raise ValueError(f"group size {spec.w_group} does not divide the {n_in} inputs of {name}")
    for name, mod, _ in found:
        if "forward" in mod.__dict__:  # e.g. an accelerate/offload hook: replacing it would drop it silently
            raise RuntimeError(f"{name} already has its own forward ({mod.forward!r}); atlas/quantize.py would "
                               "replace it")
    quantised = {name: mod for name, mod, _ in found}
    kept = _kept_as_loaded(policy, quantised)  # raises on a parameter it cannot place, before anything changes
    storage = _storage_mb(policy, quantised, spec)
    per_comp = {c: {"modules": 0, "weights": 0, "dtypes": []} for c in spec.components}
    policy._qr_spec = spec  # set first: a policy left half-done by an exception below still refuses a second arm
    for name, mod, comp in found:
        pc = per_comp[comp]
        pc["modules"] += 1
        pc["weights"] += mod.weight.numel()
        if str(mod.weight.dtype) not in pc["dtypes"]:
            pc["dtypes"].append(str(mod.weight.dtype))
        _quantize_module(mod, spec)
    return {
        "arm": spec.name,
        "spec": asdict(spec),
        "quantised_modules": len(found),
        "quantised_weights": sum(pc["weights"] for pc in per_comp.values()),
        "components": per_comp,
        "kept_as_loaded": kept,
        "activation_sites": len(found) if spec.a_bits else 0,
        "storage_mb": storage,
    }
