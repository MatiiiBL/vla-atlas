"""Tests for the simulated quantisation (atlas/quantize.py), on a toy model laid out like SmolVLA.

  PYTHONPATH=. .venv/bin/python -m pytest tests/test_quantize.py -q

Needs torch (skipped without it, as in the light CI). No checkpoint, lerobot or simulator: the toy model has
SmolVLA's module names and dtypes (VLM and expert in bf16, the heads in float32) at a tiny size.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from atlas import quantize as Q  # noqa: E402

D = 32  # hidden size of the toy


class ToyRMSNorm(nn.Module):  # named like LlamaRMSNorm: "norm" in the type name
    def __init__(self, d):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d) + 0.1 * torch.randn(d))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * self.weight


def _block(names=("q_proj", "k_proj", "v_proj", "o_proj"), mlp=("gate_proj", "up_proj", "down_proj")):
    layer = nn.Module()
    layer.self_attn = nn.Module()
    for n in names:
        setattr(layer.self_attn, n, nn.Linear(D, D, bias=False))
    layer.mlp = nn.Module()
    layer.mlp.gate_proj = nn.Linear(D, 2 * D, bias=False)
    layer.mlp.up_proj = nn.Linear(D, 2 * D, bias=False)
    layer.mlp.down_proj = nn.Linear(2 * D, D, bias=False)
    layer.input_layernorm = ToyRMSNorm(D)
    layer.post_attention_layernorm = ToyRMSNorm(D)
    return layer


def toy_policy(seed: int = 0) -> nn.Module:
    torch.manual_seed(seed)
    root = nn.Module()
    root.model = m = nn.Module()
    m.vlm_with_expert = vwe = nn.Module()
    vwe.vlm = vlm = nn.Module()
    vlm.lm_head = nn.Linear(D, 50, bias=False)
    vlm.model = vm = nn.Module()
    vm.vision_model = vis = nn.Module()
    vis.embeddings = emb = nn.Module()
    emb.patch_embedding = nn.Conv2d(3, D, kernel_size=4, stride=4)  # 48 inputs per channel
    emb.position_embedding = nn.Embedding(16, D)
    vis.encoder = nn.Module()
    enc = _block(names=("q_proj", "k_proj", "v_proj", "out_proj"))
    enc.mlp = nn.Module()
    enc.mlp.fc1 = nn.Linear(D, 2 * D)
    enc.mlp.fc2 = nn.Linear(2 * D, D)
    enc.layer_norm1, enc.layer_norm2 = nn.LayerNorm(D), nn.LayerNorm(D)
    del enc.input_layernorm, enc.post_attention_layernorm
    vis.encoder.layers = nn.ModuleList([enc])
    vis.post_layernorm = nn.LayerNorm(D)
    vm.connector = nn.Module()
    vm.connector.modality_projection = nn.Module()
    vm.connector.modality_projection.proj = nn.Linear(4 * D, D, bias=False)
    vm.text_model = tm = nn.Module()
    tm.embed_tokens = nn.Embedding(50, D)
    tm.layers = nn.ModuleList([_block(), _block()])
    tm.norm = ToyRMSNorm(D)
    vwe.lm_expert = ex = nn.Module()
    ex.layers = nn.ModuleList([_block(), _block()])
    ex.norm = ToyRMSNorm(D)
    vwe.to(torch.bfloat16)
    ex.layers[1].self_attn.k_proj = nn.Linear(D, D, bias=False)  # float32, like SmolVLA's cross-attention k/v
    ex.layers[1].self_attn.v_proj = nn.Linear(D, D, bias=False)
    m.state_proj = nn.Linear(8, D)
    m.action_in_proj = nn.Linear(8, D)
    m.action_out_proj = nn.Linear(D, 8)
    m.action_time_mlp_in = nn.Linear(2 * D, D)
    m.action_time_mlp_out = nn.Linear(D, D)
    return root.eval()


def weight_layers(policy):
    return [(n, mod) for n, mod in policy.named_modules() if isinstance(mod, (nn.Linear, nn.Conv2d))]


N_TARGETS = 1 + 6 + 1 + 2 * 7 + 2 * 7 + 5  # patch conv + vision layer + connector + llm + expert + heads


def snapshot(policy):
    return {k: v.detach().clone() for k, v in policy.state_dict().items()}


def same_state(a, b):
    return a.keys() == b.keys() and all(a[k].dtype == b[k].dtype and torch.equal(a[k], b[k]) for k in a)


def unique_per_row(t):
    flat = t.detach().float().reshape(t.shape[0], -1)
    return max(len(torch.unique(r)) for r in flat)


# --- arm names --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name, w, a, group, per_tensor, pow2, comps", [
    ("w8", 8, None, None, False, False, Q.COMPONENTS),
    ("w4", 4, None, None, False, False, Q.COMPONENTS),
    ("w8a8", 8, 8, None, False, False, Q.COMPONENTS),
    ("w4a8", 4, 8, None, False, False, Q.COMPONENTS),
    ("w4g32", 4, None, 32, False, False, Q.COMPONENTS),
    ("w8a8t", 8, 8, None, True, False, Q.COMPONENTS),
    ("w8a8p2", 8, 8, None, False, True, Q.COMPONENTS),
    ("w4g32a8tp2:heads+vision", 4, 8, 32, True, True, ("vision", "heads")),
])
def test_parse_arm(name, w, a, group, per_tensor, pow2, comps):
    s = Q.parse_arm(name)
    assert (s.name, s.w_bits, s.a_bits, s.w_group, s.a_per_tensor, s.pow2, s.components, s.reference) == \
        (name, w, a, group, per_tensor, pow2, comps, False)


def test_parse_reference_and_control():
    assert Q.parse_arm("fp32").reference and Q.parse_arm("fp32").w_bits is None
    c = Q.parse_arm("fp32lin")
    assert not c.reference and c.w_bits is None and c.a_bits is None and c.components == Q.COMPONENTS


@pytest.mark.parametrize("bad", ["", "W8", "w16", "w2", "w8a4", "w8a16", "a8", "w8g0", "w8g", "fp16", "int8",
                                 "w8:", "w8:foo", "w8:vision+vision", "w8 ", "w8a8:Vision"])
def test_parse_rejects(bad):
    with pytest.raises(ValueError):
        Q.parse_arm(bad)


# --- weight quantisation -------------------------------------------------------------------------------------------
@pytest.mark.parametrize("bits", [8, 4])
def test_weight_per_channel_grid(bits):
    torch.manual_seed(1)
    w = torch.randn(64, 96) * torch.logspace(-3, 0, 64)[:, None]  # rows with very different ranges
    w[5] = 0.0
    deq, q, s = Q.fake_quant_weight(w, bits)
    qm = 2 ** (bits - 1) - 1
    assert s.shape == (64, 1) and q.dtype == torch.int8 and deq.dtype == torch.float32
    assert int(q.abs().max()) == qm and int(q.min()) >= -qm
    assert torch.equal(deq, q.float() * s)  # exactly codes x scale
    assert unique_per_row(deq) <= 2 ** bits - 1
    assert torch.all((deq - w).abs() <= s / 2 * (1 + 1e-6))  # nearest grid point
    nz = [r for r in range(64) if r != 5]
    assert torch.equal(q[nz].abs().amax(dim=1), torch.full((63,), qm, dtype=torch.int8))  # each row's max -> qmax
    assert torch.equal(deq[5], torch.zeros(96)) and s[5, 0] == 1.0
    deq2, q2, s2 = Q.fake_quant_weight(w.clone(), bits)
    assert torch.equal(deq, deq2) and torch.equal(q, q2) and torch.equal(s, s2)  # deterministic


def test_weight_rounds_half_to_even_and_clamps():
    w = torch.tensor([[127.0, 0.5, 1.5, 2.5, -0.5, -126.5]])  # scale 1: max 127 -> qmax 127
    deq, q, s = Q.fake_quant_weight(w, 8)
    assert s.item() == 1.0
    assert q.tolist() == [[127, 0, 2, 2, 0, -126]]


def test_weight_groups():
    torch.manual_seed(2)
    w = torch.randn(16, 96)
    deq, q, s = Q.fake_quant_weight(w, 4, group=32)
    assert s.shape == (16, 3)
    for g in range(3):
        block = deq[:, 32 * g:32 * (g + 1)]
        assert unique_per_row(block) <= 15
        assert torch.equal(block, q[:, 32 * g:32 * (g + 1)].float() * s[:, g:g + 1])
    per_channel, _, _ = Q.fake_quant_weight(w, 4)
    assert (deq - w).pow(2).mean() < (per_channel - w).pow(2).mean()  # finer scales, smaller error
    with pytest.raises(ValueError, match="does not divide"):
        Q.fake_quant_weight(w, 4, group=40)


def test_weight_conv_is_per_output_channel():
    torch.manual_seed(3)
    w = torch.randn(8, 3, 4, 4)
    deq, q, s = Q.fake_quant_weight(w, 8)
    assert deq.shape == w.shape and s.shape == (8, 1)
    assert unique_per_row(deq) <= 255
    assert torch.equal(deq, q.float() * s.reshape(8, 1, 1, 1))


def test_pow2_scales():
    torch.manual_seed(4)
    w = torch.randn(32, 64) * 3
    deq, q, s = Q.fake_quant_weight(w, 8, pow2=True)
    assert torch.equal(s, torch.exp2(torch.round(torch.log2(s))))  # powers of two
    assert torch.all(s >= w.abs().amax(1, keepdim=True) / 127)  # rounded up: nothing clips
    assert torch.all(s < 2 * w.abs().amax(1, keepdim=True) / 127)
    assert torch.all((deq - w).abs() <= s / 2)


# --- activation quantisation -------------------------------------------------------------------------------------
def test_activation_per_token():
    torch.manual_seed(5)
    x = torch.randn(2, 7, 48) * torch.logspace(-2, 1, 7)[None, :, None]
    x[1, 3] = 0.0
    y = Q.fake_quant_act(x, 8)
    assert y.shape == x.shape and y.dtype == torch.float32
    rows = y.reshape(-1, 48)
    assert max(len(torch.unique(r)) for r in rows) <= 255
    s = x.abs().amax(-1, keepdim=True) / 127
    s = torch.where(s > 0, s, torch.ones_like(s))
    assert torch.all((y - x).abs() <= s / 2 * (1 + 1e-6))
    assert torch.equal(y[1, 3], torch.zeros(48))
    assert torch.equal(Q.fake_quant_act(y, 8), y)  # idempotent: grid values stay on the grid
    assert not torch.equal(y, x)


def test_activation_per_tensor():
    torch.manual_seed(6)
    x = torch.randn(1, 5, 40) * torch.logspace(-2, 1, 5)[None, :, None]
    y = Q.fake_quant_act(x, 8, per_tensor=True)
    assert len(torch.unique(y)) <= 255
    s = x.abs().max() / 127
    assert torch.all((y - x).abs() <= s / 2 * (1 + 1e-6))
    # one scale for all tokens: the small-range token loses far more than per token
    small = (y[0, 0] - x[0, 0]).abs().max()
    assert small > (Q.fake_quant_act(x, 8)[0, 0] - x[0, 0]).abs().max()


# --- quantize_policy ------------------------------------------------------------------------------------------------
def test_fp32_touches_nothing():
    p = toy_policy()
    before = snapshot(p)
    x = torch.randn(3, 8)
    out_before = p.model.state_proj(x)
    report = Q.quantize_policy(p, "fp32")
    assert report == {"arm": "fp32", "spec": report["spec"], "quantised_modules": 0}
    assert same_state(before, snapshot(p))
    assert not hasattr(p, "_qr_spec")
    assert all("forward" not in mod.__dict__ and not hasattr(mod, "_qr_spec") for _, mod in p.named_modules())
    assert torch.equal(p.model.state_proj(x), out_before)


def test_w8_quantises_exactly_the_documented_layers():
    p = toy_policy()
    before = snapshot(p)
    dtypes = {n: mod.weight.dtype for n, mod in weight_layers(p)}
    report = Q.quantize_policy(p, "w8")
    assert report["quantised_modules"] == N_TARGETS and report["activation_sites"] == 0
    assert {c: v["modules"] for c, v in report["components"].items()} == \
        {"vision": 7, "connector": 1, "llm": 14, "expert": 14, "heads": 5}
    after = snapshot(p)
    changed = {k for k in before if not torch.equal(before[k], after[k])}
    targets = {n for n, _ in weight_layers(p) if n != "model.vlm_with_expert.vlm.lm_head"}
    assert changed == {f"{n}.weight" for n in targets}  # every target weight, and nothing else (no bias, norm...)
    for n, mod in weight_layers(p):
        assert mod.weight.dtype == dtypes[n]  # dtypes unchanged: SmolVLA casts inputs to q_proj.weight.dtype
        if n in targets:
            assert unique_per_row(mod._qr_weight if mod._qr_weight is not None else mod.weight) <= 255
            assert unique_per_row(mod.weight) <= 255
            if mod.weight.dtype == torch.bfloat16:
                assert mod._qr_weight.dtype == torch.float32
                assert torch.equal(mod.weight, mod._qr_weight.to(torch.bfloat16))
                ref, _, _ = Q.fake_quant_weight(before[f"{n}.weight"].float(), 8)
                assert torch.equal(mod._qr_weight, ref)  # quantised from the loaded bf16 values, exactly
            else:
                assert mod._qr_weight is None
    assert report["kept_as_loaded"]["lm_head (not executed)"] == 50 * D
    assert report["kept_as_loaded"]["embeddings"] == 16 * D + 50 * D
    assert report["storage_mb"]["at_arm_bits"] < report["storage_mb"]["reference"]


def test_quantised_linear_computes_the_integer_layer():
    p = toy_policy()
    lin = p.model.vlm_with_expert.lm_expert.layers[0].mlp.up_proj  # bf16
    w0 = lin.weight.detach().clone()
    Q.quantize_policy(p, "w4a8")
    x = torch.randn(2, 5, D).to(torch.bfloat16)
    y = lin(x)
    assert y.dtype == torch.bfloat16
    wq, codes, s = Q.fake_quant_weight(w0.float(), 4)
    xq = Q.fake_quant_act(x.float(), 8)
    assert torch.equal(y, F.linear(xq, wq).to(torch.bfloat16))
    # same thing from integers: int8 activations x int4 weights, int32 accumulate, rescale
    sx = x.float().abs().amax(-1, keepdim=True) / 127
    xi = torch.round(x.float() / sx).clamp(-127, 127).to(torch.int32)
    acc = xi @ codes.to(torch.int32).T
    assert torch.allclose(acc.float() * sx * s.T, F.linear(xq, wq), rtol=1e-5, atol=1e-6)


def test_quantised_head_and_conv_with_bias():
    p = toy_policy()
    head, conv = p.model.action_out_proj, p.model.vlm_with_expert.vlm.model.vision_model.embeddings.patch_embedding
    hw, hb, cw, cb = (t.detach().clone() for t in (head.weight, head.bias, conv.weight, conv.bias))
    Q.quantize_policy(p, "w8a8")
    x = torch.randn(4, D)
    assert torch.equal(head(x), F.linear(Q.fake_quant_act(x, 8), Q.fake_quant_weight(hw, 8)[0], hb))
    assert torch.equal(head.bias, hb)
    img = (torch.rand(1, 3, 8, 8) * 2 - 1).to(torch.bfloat16)
    want = F.conv2d(Q.fake_quant_act(img.float(), 8, per_tensor=True), Q.fake_quant_weight(cw.float(), 8)[0],
                    cb.float(), stride=4).to(torch.bfloat16)
    assert torch.equal(conv(img), want)


def test_weight_only_leaves_activations_alone():
    p = toy_policy()
    lin = p.model.vlm_with_expert.vlm.model.text_model.layers[1].self_attn.q_proj
    w0 = lin.weight.detach().clone()
    Q.quantize_policy(p, "w8")
    x = torch.randn(3, D).to(torch.bfloat16)
    assert torch.equal(lin(x), F.linear(x.float(), Q.fake_quant_weight(w0.float(), 8)[0]).to(torch.bfloat16))


def test_fp32lin_control_rounds_nothing():
    p = toy_policy()
    before = snapshot(p)
    report = Q.quantize_policy(p, "fp32lin")
    assert same_state(before, snapshot(p))  # values unchanged
    assert report["quantised_modules"] == N_TARGETS
    lin = p.model.vlm_with_expert.lm_expert.layers[0].self_attn.o_proj
    x = torch.randn(2, D).to(torch.bfloat16)
    assert torch.equal(lin(x), F.linear(x.float(), lin.weight.float()).to(torch.bfloat16))
    assert torch.equal(lin._qr_weight, lin.weight.float())


def test_components_restrict_the_scope():
    p = toy_policy()
    before = snapshot(p)
    report = Q.quantize_policy(p, "w4:expert")
    changed = {k for k in before if not torch.equal(before[k], p.state_dict()[k])}
    assert changed and all(k.startswith("model.vlm_with_expert.lm_expert.") for k in changed)
    assert report["quantised_modules"] == 14 and list(report["components"]) == ["expert"]
    assert "forward" not in p.model.action_out_proj.__dict__


def test_refuses_twice_unknown_layers_and_bad_groups_without_changing_anything():
    p = toy_policy()
    Q.quantize_policy(p, "w8")
    with pytest.raises(RuntimeError, match="already quantised"):
        Q.quantize_policy(p, "w4")

    p = toy_policy()
    p.model.extra_head = nn.Linear(D, D)
    before = snapshot(p)
    with pytest.raises(ValueError, match="no known component"):
        Q.quantize_policy(p, "w8")
    assert same_state(before, snapshot(p))

    p = toy_policy()
    p.model.vlm_with_expert.lm_expert.gate = nn.Parameter(torch.ones(3))  # a parameter outside any known layer
    before = snapshot(p)
    with pytest.raises(RuntimeError, match="does not know"):
        Q.quantize_policy(p, "w8")
    assert same_state(before, snapshot(p))

    p = toy_policy()
    before = snapshot(p)
    with pytest.raises(ValueError, match="does not divide"):
        Q.quantize_policy(p, "w4g64")  # the patch conv has 48 inputs per channel
    assert same_state(before, snapshot(p))
    assert all("forward" not in mod.__dict__ for _, mod in p.named_modules())


def test_quantisation_is_deterministic():
    a, b = toy_policy(seed=7), toy_policy(seed=7)
    Q.quantize_policy(a, "w4g8a8")
    Q.quantize_policy(b, "w4g8a8")
    assert same_state(snapshot(a), snapshot(b))
    x = torch.randn(2, 3, D).to(torch.bfloat16)
    la = a.model.vlm_with_expert.vlm.model.text_model.layers[0].mlp.down_proj
    lb = b.model.vlm_with_expert.vlm.model.text_model.layers[0].mlp.down_proj
    x2 = torch.randn(2, 3, 2 * D).to(torch.bfloat16)
    assert torch.equal(la(x2), lb(x2))


def test_refuses_a_module_with_its_own_forward():
    p = toy_policy()
    lin = p.model.vlm_with_expert.lm_expert.layers[0].mlp.up_proj
    lin.forward = lambda x: x  # stands in for an accelerate hook
    before = snapshot(p)
    with pytest.raises(RuntimeError, match="already has its own forward"):
        Q.quantize_policy(p, "w8")
    assert same_state(before, snapshot(p)) and not hasattr(p, "_qr_spec")
