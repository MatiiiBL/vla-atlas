"""Phase-2 adversarial checks of atlas/quantize.py on the real SmolVLA (named so the `lerobot`/`lerobot_eval` pgrep
guards of other jobs see this process while it runs).

  PYTHONPATH=<checkout> nice -n 15 <python> qr_verify_lerobot_eval.py weights --policy P --arms fp32 w8 ... --out F
  PYTHONPATH=<checkout> nice -n 15 <python> qr_verify_lerobot_eval.py acts    --policy P --arms w8 w8a8 ... --out F
  PYTHONPATH=<checkout> nice -n 15 <python> qr_verify_lerobot_eval.py chunks  --policy P --arm w8a8 --out F
  <python> qr_verify_lerobot_eval.py compare-chunks F1 F2
  <python> qr_verify_lerobot_eval.py compare-c

Every subcommand that loads a policy refuses to load if another policy-like process is listed by pgrep or if the
load could run past 21:30 local time. One policy at a time; every arm gets a fresh load.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

PAT = "run_sweep.py|lerobot|atlas.finetune|quant_fidelity"
FRAMES = Path.home() / "vla-atlas-data/quantization/fidelity/frames.pt"
RUNS = Path.home() / "vla-atlas-data/runs"
LIMIT_HHMM = "21:30"
NOISE_SEED = 424_242


# ---------------------------------------------------------------------------------------------- guard / load
def _ancestors() -> set[int]:
    pids, pid = set(), os.getpid()
    while pid > 1 and pid not in pids:
        pids.add(pid)
        r = subprocess.run(["ps", "-o", "ppid=", "-p", str(pid)], capture_output=True, text=True)
        try:
            pid = int(r.stdout.strip())
        except ValueError:
            break
    return pids


def guard(need_s: float) -> None:
    out = subprocess.run(["pgrep", "-fl", PAT], capture_output=True, text=True).stdout
    mine = _ancestors()
    others = []
    for pid in {int(ln.split()[0]) for ln in out.splitlines() if ln.split() and ln.split()[0].isdigit()} - mine:
        cmd = subprocess.run(["ps", "-o", "command=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
        first = cmd.splitlines()[0] if cmd else ""
        if "python" in first.split(" ")[0].lower():  # only Python processes can hold a policy
            others.append(f"{pid} {first}")
    if others:
        raise SystemExit("NOT LOADING: other matching processes:\n  " + "\n  ".join(o[:200] for o in others))
    limit = time.mktime(time.strptime(time.strftime("%Y-%m-%d ") + LIMIT_HHMM, "%Y-%m-%d %H:%M"))
    if time.time() + need_s > limit:
        raise SystemExit(f"NOT LOADING: would run past {LIMIT_HHMM}")


def load(policy_path: str, device: str = "mps"):
    import atlas
    from lerobot.envs.configs import LiberoEnvConfig

    from atlas.sweep import SweepConfig, load_policy

    cfg = SweepConfig(run_id="qr-verify", policy_path=policy_path, device=device)
    env_cfg = LiberoEnvConfig(task="libero_spatial", task_ids=[0], observation_height=360, observation_width=360)
    t = time.perf_counter()
    policy, policy_cfg, pre, post, env_pre, env_post = load_policy(cfg, env_cfg)
    return policy, policy_cfg, round(time.perf_counter() - t, 1), atlas.__file__


def free():
    import torch

    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


# ---------------------------------------------------------------------------------------------- my own quantiser
def my_wq(w32: np.ndarray, bits: int, group: int | None = None, pow2: bool = False):
    """Independent symmetric per-output-channel (or per (channel, group)) quantisation, numpy float32."""
    qm = np.float32(2 ** (bits - 1) - 1)
    flat = w32.reshape(w32.shape[0], -1)
    g = flat.shape[1] if group is None else group
    G = flat.reshape(flat.shape[0], -1, g)
    amax = np.max(np.abs(G), axis=2, keepdims=True)
    s = np.where(amax > 0, amax / qm, np.float32(1)).astype(np.float32)
    if pow2:
        s = np.exp2(np.ceil(np.log2(s))).astype(np.float32)
    q = np.clip(np.rint(G / s), -qm, qm).astype(np.float32)
    deq = (q * s).astype(np.float32).reshape(w32.shape)
    # sensitivity: codes computed in float64 instead
    G64 = G.astype(np.float64)
    a64 = np.max(np.abs(G64), axis=2, keepdims=True)
    s64 = np.where(a64 > 0, a64 / float(qm), 1.0)
    q64 = np.clip(np.rint(G64 / s64), -qm, qm)
    return deq, q, s, int((q64 != q).sum())


def my_qact(x32: np.ndarray, per_tensor: bool, pow2: bool = False) -> np.ndarray:
    qm = np.float32(127)
    amax = np.max(np.abs(x32)) if per_tensor else np.max(np.abs(x32), axis=-1, keepdims=True)
    s = np.where(amax > 0, np.float32(amax) / qm if per_tensor else amax / qm, np.float32(1)).astype(np.float32)
    if pow2:
        s = np.exp2(np.ceil(np.log2(s))).astype(np.float32)
    return (np.clip(np.rint(x32 / s), -qm, qm) * s).astype(np.float32)


def max_unique_rows(t) -> int:
    import torch

    t = t.reshape(t.shape[0], -1)
    if t.shape[1] == 1:
        return 1
    s, _ = torch.sort(t, dim=1)
    return int((1 + (s[:, 1:] != s[:, :-1]).sum(1)).max())


# ---------------------------------------------------------------------------------------------- independent layout
HEAD_NAMES = {"model.state_proj", "model.action_in_proj", "model.action_out_proj", "model.action_time_mlp_in",
              "model.action_time_mlp_out"}


def my_component(name: str) -> str:
    if name == "model.vlm_with_expert.vlm.lm_head":
        return "lm_head"
    if name in HEAD_NAMES:
        return "heads"
    for key, comp in ((".vision_model.", "vision"), (".connector.", "connector"), (".text_model.", "llm"),
                      (".lm_expert.", "expert")):
        if key in name:
            return comp
    return "UNPLACED"


def weight_modules(policy):
    from torch import nn

    return [(n, m) for n, m in policy.named_modules() if isinstance(m, (nn.Linear, nn.Conv2d))]


def census(policy) -> dict:
    from torch import nn

    owners = Counter()
    subclasses = []
    for n, m in policy.named_modules():
        if any(True for _ in m.named_parameters(recurse=False)):
            owners[type(m).__name__] += 1
        if isinstance(m, (nn.Linear, nn.Conv2d)) and type(m) not in (nn.Linear, nn.Conv2d):
            subclasses.append(f"{n}:{type(m).__name__}")
    wm = weight_modules(policy)
    comp = Counter(my_component(n) for n, _ in wm)
    vlm = policy.model.vlm_with_expert.vlm
    return {
        "param_owner_types": dict(owners),
        "linear_conv_subclasses": subclasses,
        "linear_conv_by_component": dict(comp),
        "unplaced": [n for n, _ in wm if my_component(n) == "UNPLACED"],
        "instance_forward_before_quant": [n for n, m in policy.named_modules() if "forward" in m.__dict__],
        "hf_hooks": [n for n, m in policy.named_modules() if hasattr(m, "_hf_hook")],
        "lm_head_tied_to_embed": vlm.lm_head.weight.data_ptr() == vlm.model.text_model.embed_tokens.weight.data_ptr(),
        "dtypes_by_component": {c: sorted({str(m.weight.dtype) for n, m in wm if my_component(n) == c}) for c in comp},
        "fp32_linear_names": [n for n, m in wm if m.weight.dtype.is_floating_point and str(m.weight.dtype) == "torch.float32"],
    }


# ---------------------------------------------------------------------------------------------- A: weights
def check_weights(policy, arm: str, Q) -> dict:
    import torch

    spec = Q.parse_arm(arm)
    wm = weight_modules(policy)
    mods = dict(policy.named_modules())
    before = {k: v.detach().to("cpu", copy=True) for k, v in policy.state_dict().items()}
    dtypes_before = {n: str(p.dtype) for n, p in policy.named_parameters()}
    dict_before = {n: (sorted(m.__dict__), sorted(m._buffers), sorted(m._parameters), len(m._forward_hooks),
                       len(m._forward_pre_hooks)) for n, m in policy.named_modules()}
    pol_dict_before = sorted(policy.__dict__)
    types_before = {n: type(m) for n, m in policy.named_modules()}
    t = time.perf_counter()
    report = Q.quantize_policy(policy, arm)
    quant_s = round(time.perf_counter() - t, 1)
    res = {"arm": arm, "quantise_s": quant_s, "report": report}

    after = policy.state_dict()
    res["state_dict_keys_equal"] = list(before) == list(after)
    res["state_dict_dtypes_equal"] = all(before[k].dtype == after[k].dtype for k in before)
    res["param_dtypes_unchanged"] = dtypes_before == {n: str(p.dtype) for n, p in policy.named_parameters()}
    res["module_types_unchanged"] = types_before == {n: type(m) for n, m in policy.named_modules()}
    changed = sorted(k for k in before if not torch.equal(before[k], after[k].detach().cpu()))
    del after
    if spec.reference:
        res["fp32"] = {
            "n_changed": len(changed),
            "module_dicts_unchanged": dict_before == {n: (sorted(m.__dict__), sorted(m._buffers), sorted(m._parameters),
                                                         len(m._forward_hooks), len(m._forward_pre_hooks))
                                                     for n, m in policy.named_modules()},
            "policy_dict_unchanged": pol_dict_before == sorted(policy.__dict__),
            "instance_forwards": [n for n, m in policy.named_modules() if "forward" in m.__dict__],
            "qr_attrs": [n for n, m in policy.named_modules() if any(a.startswith("_qr") for a in m.__dict__)
                         or "_qr_weight" in m._buffers],
        }
        return res

    exp_targets = [n for n, _ in wm if my_component(n) in spec.components]
    exp_changed = sorted(f"{n}.weight" for n in exp_targets) if spec.w_bits else []
    res["n_targets_mine"] = len(exp_targets)
    res["n_changed"] = len(changed)
    res["changed_equals_expected"] = changed == exp_changed
    res["changed_not_expected"] = sorted(set(changed) - set(exp_changed))[:20]
    res["expected_not_changed"] = sorted(set(exp_changed) - set(changed))[:20]
    res["changed_kinds"] = dict(Counter(k.rsplit(".", 1)[1] for k in changed))

    tset = set(exp_targets)
    res["instance_forward_on_non_targets"] = [n for n, m in policy.named_modules() if "forward" in m.__dict__
                                              and n not in tset]
    res["targets_without_forward"] = [n for n in exp_targets if "forward" not in mods[n].__dict__]
    bits = spec.w_bits
    bound = (2 ** bits - 1) if bits else None
    per = {"mismatch_qr_weight": [], "mismatch_weight_field": [], "qr_weight_wrong_kind": [],
           "max_unique_eff_per_channel": 0, "max_unique_weight_per_channel": 0, "max_unique_eff_per_group": 0,
           "channels_without_qmax_code": 0, "codes_differing_if_float64": 0, "n_checked": 0}
    for n in exp_targets:
        m = mods[n]
        w0 = before[f"{n}.weight"]
        orig_dtype = w0.dtype
        if "_qr_weight" not in m._buffers:
            per["qr_weight_wrong_kind"].append(n + " (no _qr_weight buffer)")
            continue
        qrw = m._qr_weight
        if orig_dtype == torch.float32:
            if qrw is not None:
                per["qr_weight_wrong_kind"].append(n)
            eff = m.weight.detach().cpu()
        else:
            if qrw is None or qrw.dtype != torch.float32 or "_qr_weight" not in m._non_persistent_buffers_set:
                per["qr_weight_wrong_kind"].append(n)
                continue
            eff = qrw.detach().cpu()
        w32 = w0.float().numpy()
        if bits:
            deq, q, s, d64 = my_wq(w32, bits, spec.w_group, spec.pow2)
            per["codes_differing_if_float64"] += d64
            nz = np.max(np.abs(q.reshape(q.shape[0], -1)), axis=1)
            amax_rows = np.max(np.abs(w32.reshape(w32.shape[0], -1)), axis=1)
            if not spec.pow2:
                per["channels_without_qmax_code"] += int(((nz != 2 ** (bits - 1) - 1) & (amax_rows > 0)).sum())
        else:
            deq = w32
        if not np.array_equal(eff.numpy(), deq):
            per["mismatch_qr_weight"].append(n)
        want_field = torch.from_numpy(deq).to(orig_dtype)
        if not torch.equal(m.weight.detach().cpu(), want_field):
            per["mismatch_weight_field"].append(n)
        if bits:
            per["max_unique_eff_per_channel"] = max(per["max_unique_eff_per_channel"], max_unique_rows(eff))
            per["max_unique_weight_per_channel"] = max(per["max_unique_weight_per_channel"],
                                                       max_unique_rows(m.weight.detach().cpu().float()))
            if spec.w_group:
                g = eff.reshape(-1, spec.w_group)
                per["max_unique_eff_per_group"] = max(per["max_unique_eff_per_group"], max_unique_rows(g))
        per["n_checked"] += 1
    per["mismatch_qr_weight"] = per["mismatch_qr_weight"][:20]
    per["mismatch_weight_field"] = per["mismatch_weight_field"][:20]
    res["per_module"] = per
    if bits:
        lim_key = "max_unique_eff_per_group" if spec.w_group else "max_unique_eff_per_channel"
        res["unique_bound"] = bound
        res["unique_within_bound"] = bool(per[lim_key] <= bound and (bool(spec.w_group) or
                                                                    per["max_unique_weight_per_channel"] <= bound))

    # report counts, recomputed independently
    comp_mods = Counter(my_component(n) for n in exp_targets)
    comp_w = Counter()
    for n in exp_targets:
        comp_w[my_component(n)] += mods[n].weight.numel()
    rc = report["components"]
    res["report_modules_match"] = {c: rc[c]["modules"] for c in rc} == dict(comp_mods)
    res["report_weights_match"] = {c: rc[c]["weights"] for c in rc} == dict(comp_w)
    res["report_total_match"] = (report["quantised_modules"] == len(exp_targets)
                                 and report["quantised_weights"] == sum(comp_w.values()))
    res["report_activation_sites_ok"] = report["activation_sites"] == (len(exp_targets) if spec.a_bits else 0)
    from torch import nn

    kept = Counter()
    for n, m in policy.named_modules():
        for pn, p in m.named_parameters(recurse=False):
            if n == "model.vlm_with_expert.vlm.lm_head":
                kept["lm_head (not executed)"] += p.numel()
            elif isinstance(m, nn.Embedding):
                kept["embeddings"] += p.numel()
            elif isinstance(m, (nn.Linear, nn.Conv2d)):
                if pn == "bias":
                    kept["biases"] += p.numel()
                elif n not in tset:
                    kept["weights of other components"] += p.numel()
            elif type(m).__name__ in ("LayerNorm", "LlamaRMSNorm", "RMSNorm") or "RMSNorm" in type(m).__name__:
                kept["norms"] += p.numel()
            else:
                kept["UNCLASSIFIED " + type(m).__name__] += p.numel()
    res["kept_mine"] = dict(kept)
    res["kept_match"] = {k: v for k, v in report["kept_as_loaded"].items() if v} == {k: v for k, v in kept.items() if v}
    seen, ref, new = set(), 0, 0.0
    for pn, p in policy.named_parameters():
        if pn.startswith("model.vlm_with_expert.vlm.lm_head.") or p.data_ptr() in seen:
            continue
        seen.add(p.data_ptr())
        ref += p.numel() * p.element_size()
        mn, leaf = pn.rsplit(".", 1)
        if bits and leaf == "weight" and mn in tset:
            n_in = p.numel() // p.shape[0]
            new += p.numel() * bits / 8 + p.shape[0] * (n_in // (spec.w_group or n_in)) * 2
        else:
            new += p.numel() * p.element_size()
    res["storage_mine_mb"] = {"reference": round(ref / 2 ** 20, 3), "at_arm_bits": round(new / 2 ** 20, 3)}
    res["storage_match"] = res["storage_mine_mb"] == report["storage_mb"]
    return res


def cmd_weights(a) -> None:
    import torch

    results = {"policy": a.policy, "arms": {}}
    first = True
    for arm in a.arms:
        guard(240)
        policy, _, load_s, afile = load(a.policy)
        import atlas.quantize as Q

        if first:
            results["atlas_file"] = afile
            results["census"] = census(policy)
            first = False
        with torch.no_grad():
            r = check_weights(policy, arm, Q)
        r["load_s"] = load_s
        results["arms"][arm] = r
        print(json.dumps({arm: {k: v for k, v in r.items() if k not in ("report", "kept_mine")}}, default=str),
              flush=True)
        del policy
        free()
        Path(a.out).write_text(json.dumps(results, indent=1, default=str))
    print("->", a.out)


# ---------------------------------------------------------------------------------------------- B: activations
SAMPLE = [
    "model.vlm_with_expert.vlm.model.vision_model.embeddings.patch_embedding",
    "model.vlm_with_expert.vlm.model.vision_model.encoder.layers.0.self_attn.q_proj",
    "model.vlm_with_expert.vlm.model.vision_model.encoder.layers.5.mlp.fc1",
    "model.vlm_with_expert.vlm.model.vision_model.encoder.layers.11.mlp.fc2",
    "model.vlm_with_expert.vlm.model.vision_model.encoder.layers.11.self_attn.out_proj",
    "model.vlm_with_expert.vlm.model.connector.modality_projection.proj",
    "model.vlm_with_expert.vlm.model.text_model.layers.0.self_attn.q_proj",
    "model.vlm_with_expert.vlm.model.text_model.layers.0.self_attn.k_proj",
    "model.vlm_with_expert.vlm.model.text_model.layers.15.mlp.down_proj",
    "model.vlm_with_expert.vlm.model.text_model.layers.31.self_attn.o_proj",
    "model.vlm_with_expert.vlm.model.text_model.layers.31.mlp.gate_proj",
    "model.vlm_with_expert.lm_expert.layers.0.self_attn.q_proj",
    "model.vlm_with_expert.lm_expert.layers.0.mlp.up_proj",
    "model.vlm_with_expert.lm_expert.layers.1.self_attn.k_proj",
    "model.vlm_with_expert.lm_expert.layers.1.self_attn.v_proj",
    "model.vlm_with_expert.lm_expert.layers.30.self_attn.o_proj",
    "model.vlm_with_expert.lm_expert.layers.31.mlp.down_proj",
    *sorted(HEAD_NAMES),
]


def unpack(frame: dict, device: str) -> dict:
    import torch

    out = {}
    for k, v in frame["batch"].items():
        if isinstance(v, torch.Tensor):
            if frame["encoding"].get(k) == "uint8/255":
                v = v.to(torch.float32) / 255
            v = v.to(device)
        out[k] = v
    return out


def run_chunk(policy, policy_cfg, frame, seed: int, device: str = "mps"):
    import torch

    g = torch.Generator().manual_seed(seed)
    noise = torch.randn((1, policy_cfg.chunk_size, policy_cfg.max_action_dim), generator=g, dtype=torch.float32)
    policy.reset()
    with torch.inference_mode():
        chunk = policy.predict_action_chunk(unpack(frame, device), noise=noise)
    if device == "mps":
        torch.mps.synchronize()
    return chunk[0].to("cpu", torch.float32)


def check_acts(policy, policy_cfg, arm: str, frame, Q) -> dict:
    import torch
    import torch.nn.functional as F
    from torch import nn

    spec = Q.parse_arm(arm)
    dev = next(policy.parameters()).device
    mods = dict(policy.named_modules())
    wm = weight_modules(policy)
    orig_w = {n: (mods[n].weight.detach().cpu().clone(),
                  None if mods[n].bias is None else mods[n].bias.detach().cpu().clone()) for n in SAMPLE}
    # count calls INTO the per-instance override itself: _quantize_module binds the module-global _linear_forward /
    # _conv_forward at quantisation time, so wrapping the globals first makes every bound override a counter
    override_calls = Counter()
    name_of = {id(m): n for n, m in wm}
    orig_lin, orig_conv = Q._linear_forward, Q._conv_forward

    def lin_counter(self, x):
        override_calls[name_of.get(id(self), "?")] += 1
        return orig_lin(self, x)

    def conv_counter(self, x):
        override_calls[name_of.get(id(self), "?")] += 1
        return orig_conv(self, x)

    Q._linear_forward, Q._conv_forward = lin_counter, conv_counter
    try:
        Q.quantize_policy(policy, arm)
    finally:
        Q._linear_forward, Q._conv_forward = orig_lin, orig_conv
    targets = {n for n, _ in wm if my_component(n) in spec.components}
    bound_ok = [n for n in targets if "forward" in mods[n].__dict__
                and getattr(mods[n].__dict__["forward"], "__func__", None) in (lin_counter, conv_counter)]

    calls, qa_calls, maxu = Counter(), Counter(), {}
    current = [None]
    captured, qcaptured = {}, {}
    handles = []
    for n, m in wm:
        def pre(mod, inp, _n=n):
            current[0] = _n

        def post(mod, inp, out, _n=n):
            calls[_n] += 1
            current[0] = None
            if _n in orig_w and _n not in captured:
                captured[_n] = (inp[0].detach().cpu().clone(), out.detach().cpu().clone())
        handles += [m.register_forward_pre_hook(pre), m.register_forward_hook(post)]
    orig_fq = Q.fake_quant_act

    def fq(x, bits, per_tensor=False, pow2=False):
        y = orig_fq(x, bits, per_tensor, pow2)
        n = current[0]
        qa_calls[n] += 1
        if per_tensor:
            u = int(torch.unique(y.detach().cpu()).numel())
        else:
            u = max_unique_rows(y.detach().reshape(-1, y.shape[-1]))
        maxu[n] = max(maxu.get(n, 0), u)
        if n in orig_w and n not in qcaptured:
            qcaptured[n] = y.detach().cpu().clone()
        return y

    Q.fake_quant_act = fq
    try:
        chunk = run_chunk(policy, policy_cfg, frame, NOISE_SEED)
    finally:
        Q.fake_quant_act = orig_fq
        for h in handles:
            h.remove()

    res = {"arm": arm}
    res["targets_never_called"] = sorted(n for n in targets if calls[n] == 0)
    res["called_not_quantised"] = sorted(n for n, _ in wm if calls[n] and n not in targets)
    res["lm_head_calls"] = calls["model.vlm_with_expert.vlm.lm_head"]
    res["override_bound_on_targets"] = f"{len(bound_ok)}/{len(targets)}"
    res["override_calls_total"] = sum(override_calls.values())
    res["targets_override_never_called"] = sorted(n for n in targets if override_calls[n] == 0)
    res["override_calls_ne_module_calls"] = sorted(n for n in targets if override_calls[n] != calls[n])[:20]
    res["override_calls_on_non_targets"] = sorted(n for n in override_calls if n not in targets)
    oc = {}
    for n in targets:
        oc.setdefault(my_component(n), []).append(override_calls[n])
    res["override_calls_by_component"] = {c: [min(v), max(v), sum(v), len(v)] for c, v in oc.items()}
    by_comp = {}
    for n in targets:
        c = my_component(n)
        by_comp.setdefault(c, []).append(calls[n])
    res["calls_per_module_by_component"] = {c: [min(v), max(v), len(v)] for c, v in by_comp.items()}
    res["fake_quant_act_calls_total"] = sum(qa_calls.values())
    res["fake_quant_act_outside_any_module"] = qa_calls[None]
    if spec.a_bits:
        res["targets_with_act_calls_ne_module_calls"] = sorted(n for n in targets if qa_calls[n] != calls[n])[:20]
        res["max_unique_per_token_all_sites"] = max(v for k, v in maxu.items() if k and "patch_embedding" not in k)
        pe = [v for k, v in maxu.items() if k and "patch_embedding" in k]
        res["max_unique_patch_conv_per_tensor"] = max(pe) if pe else None
    samples = {}
    for n in SAMPLE:
        if n not in captured:
            samples[n] = "NOT CALLED"
            continue
        m = mods[n]
        x, y = captured[n]
        w0, b0 = orig_w[n]
        conv = isinstance(m, nn.Conv2d)
        quantised = n in targets
        if quantised and spec.w_bits:
            wq = my_wq(w0.float().numpy(), spec.w_bits, spec.w_group, spec.pow2)[0]
        else:
            wq = w0.float().numpy()
        x32 = x.float().numpy()
        if quantised and spec.a_bits:
            qx = my_qact(x32, per_tensor=conv or spec.a_per_tensor, pow2=spec.pow2)
        else:
            qx = x32
        e = {"x_dtype": str(x.dtype), "y_dtype": str(y.dtype), "w_dtype": str(w0.dtype), "calls": calls[n],
             "x_shape": list(x.shape)}
        if n in qcaptured:
            qc = qcaptured[n].numpy()
            e["captured_qx_equals_mine"] = bool(np.array_equal(qc, qx))
            e["captured_qx_n_differ"] = int((qc != qx).sum())
            flat = qc.reshape(-1) if conv else qc.reshape(-1, qc.shape[-1])
            e["qx_unique_max"] = int(len(np.unique(flat))) if conv else int(max(len(np.unique(r)) for r in flat))
        else:
            e["captured_qx"] = None
        b = None if b0 is None else b0.float()

        def f(xx, ww, bb, device):
            xx, ww = torch.from_numpy(np.ascontiguousarray(xx)).to(device), torch.from_numpy(ww).to(device)
            bb = None if bb is None else bb.to(device)
            if conv:
                return F.conv2d(xx, ww, bb, m.stride, m.padding, m.dilation, m.groups)
            return F.linear(xx, ww, bb)

        if quantised:
            want = f(qx, wq, b, dev).to(x.dtype).cpu()
            e["output_equals_mine_on_device"] = bool(torch.equal(want, y))
            e["max_abs_diff_vs_mine_on_device"] = float((want.float() - y.float()).abs().max())
            want_cpu = f(qx, wq, b, "cpu").to(x.dtype)
            e["max_rel_diff_vs_mine_cpu"] = float((want_cpu.float() - y.float()).abs().max() / y.float().abs().max())
            unq = f(x32, w0.float().numpy(), b, dev).to(x.dtype).cpu()  # unquantised, float32 path
            e["differs_from_unquantised"] = not bool(torch.equal(unq, y))
            # the ORIGINAL layer computation (layer dtype, as nn.Linear/Conv2d would run it) on the same input
            xo, wo = x.to(dev), w0.to(dev)
            bo = None if b0 is None else b0.to(dev)
            orig_out = (F.conv2d(xo, wo, bo, m.stride, m.padding, m.dilation, m.groups) if conv
                        else F.linear(xo, wo, bo)).cpu()
            e["equals_original_layer_output"] = bool(torch.equal(orig_out, y))
            e["max_abs_diff_vs_original_layer"] = float((orig_out.float() - y.float()).abs().max())
            if not spec.a_bits:
                e["weight_only_output_equals_unrounded_input_path"] = e["output_equals_mine_on_device"]
        samples[n] = e
    res["samples"] = samples
    res["chunk"] = chunk.tolist()
    return res


def cmd_acts(a) -> None:
    import torch

    data = torch.load(FRAMES, weights_only=False)
    frame = data["frames"][a.frame]
    results = {"policy": a.policy, "frame": a.frame, "frame_meta": {k: frame[k] for k in frame if k not in ("batch", "encoding")},
               "noise_seed": NOISE_SEED, "arms": {}}
    for arm in a.arms:
        guard(240)
        policy, policy_cfg, load_s, afile = load(a.policy)
        import atlas.quantize as Q

        results["atlas_file"] = afile
        r = check_acts(policy, policy_cfg, arm, frame, Q)
        r["load_s"] = load_s
        results["arms"][arm] = r
        print(json.dumps({arm: {k: v for k, v in r.items() if k not in ("chunk", "samples")}}), flush=True)
        bad = {n: e for n, e in r["samples"].items() if not isinstance(e, dict) or not e.get(
            "output_equals_mine_on_device", True) or e.get("captured_qx_equals_mine") is False}
        print("  sample problems:", json.dumps(bad)[:2000], flush=True)
        del policy
        free()
        Path(a.out).write_text(json.dumps(results, indent=1))
    print("->", a.out)


# ---------------------------------------------------------------------------------------------- D: chunks
def cmd_chunks(a) -> None:
    import torch

    data = torch.load(FRAMES, weights_only=False)
    guard(180)
    policy, policy_cfg, load_s, afile = load(a.policy)
    import atlas.quantize as Q

    rep = Q.quantize_policy(policy, a.arm)
    chunks = [run_chunk(policy, policy_cfg, data["frames"][i], NOISE_SEED + i) for i in a.frames]
    torch.save({"arm": a.arm, "policy": a.policy, "frames": a.frames, "chunks": torch.stack(chunks),
                "atlas_file": afile, "load_s": load_s, "quantised_modules": rep["quantised_modules"]}, a.out)
    print(f"{a.arm}: {len(chunks)} chunks -> {a.out}")


def cmd_compare_chunks(a) -> None:
    import torch

    x, y = torch.load(a.f1), torch.load(a.f2)
    assert x["frames"] == y["frames"] and x["arm"] == y["arm"]
    eq = [bool(torch.equal(x["chunks"][i], y["chunks"][i])) for i in range(len(x["frames"]))]
    print(json.dumps({"arm": x["arm"], "frames": x["frames"], "bit_identical": eq,
                      "max_abs_diff": float((x["chunks"] - y["chunks"]).abs().max())}))


# ---------------------------------------------------------------------------------------------- C: compare runs
def cmd_compare_c(a) -> None:
    ids = a.ids
    out = {}
    runs = {}
    for rid in ids:
        d = RUNS / rid
        header = json.loads((d / "run.json").read_text())
        eps = [json.loads(ln) for ln in (d / "episodes.jsonl").read_text().splitlines() if ln.strip()]
        assert len(eps) == 1, (rid, len(eps))
        ep = eps[0]["episode_id"]
        meta = json.loads((d / "episodes" / ep / "meta.json").read_text())
        poses = np.load(d / "episodes" / ep / "poses.npy")
        runs[rid] = (header, meta, poses)
        out[rid] = {"episode": ep, "success": meta["success"], "n_steps": meta["n_steps"],
                    "success_step": meta["success_step"], "header_keys": sorted(header),
                    "has_quant": "quant" in header or "quantization" in header,
                    "git": header["git"], "wall_s": meta["wall_s"], "policy_ms_median": meta["policy_ms_median"]}
    ref = ids[0]
    h0, m0, p0 = runs[ref]
    timing = {"wall_s", "policy_ms_median", "step_ms_median"}
    for rid in ids[1:]:
        h, m, p = runs[rid]
        c0 = {k: v for k, v in h0["config"].items() if k != "run_id"}
        c = {k: v for k, v in h["config"].items() if k != "run_id"}
        out[rid]["vs_" + ref] = {
            "actions_identical": m["actions"] == m0["actions"],
            "success_identical": m["success"] == m0["success"],
            "n_steps_identical": m["n_steps"] == m0["n_steps"],
            "meta_identical_except_timing": {k: v for k, v in m.items() if k not in timing}
            == {k: v for k, v in m0.items() if k not in timing},
            "poses_bit_identical": bool(p.shape == p0.shape and np.array_equal(p, p0)),
            "config_identical_except_run_id": c == c0,
            "config_keys_identical": sorted(h["config"]) == sorted(h0["config"]),
            "policy_block_identical": h["policy"] == h0["policy"],
            "versions_identical": h["versions"] == h0["versions"],
            "header_keys_identical": sorted(h) == sorted(h0),
        }
    print(json.dumps(out, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("weights"); s.add_argument("--policy", required=True); s.add_argument("--arms", nargs="+")
    s.add_argument("--out", required=True)
    s = sub.add_parser("acts"); s.add_argument("--policy", required=True); s.add_argument("--arms", nargs="+")
    s.add_argument("--frame", type=int, default=0); s.add_argument("--out", required=True)
    s = sub.add_parser("chunks"); s.add_argument("--policy", required=True); s.add_argument("--arm", required=True)
    s.add_argument("--frames", type=int, nargs="+", default=[0, 30, 60, 90, 120, 156]); s.add_argument("--out", required=True)
    s = sub.add_parser("compare-chunks"); s.add_argument("f1"); s.add_argument("f2")
    s = sub.add_parser("compare-c"); s.add_argument("--ids", nargs="+",
                                                   default=["qr-verify-base", "qr-verify-head", "qr-verify-headfp32"])
    a = ap.parse_args()
    {"weights": cmd_weights, "acts": cmd_acts, "chunks": cmd_chunks, "compare-chunks": cmd_compare_chunks,
     "compare-c": cmd_compare_c}[a.cmd](a)


if __name__ == "__main__":
    main()
