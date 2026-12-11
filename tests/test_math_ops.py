"""Unit tests for Stage 2 math: Two-Pass Streaming, TIES, Null-Space, Anisotropic Align, Ortho & Proportional Budget."""
from __future__ import annotations

import torch

from lora_hub.math_ops import (
    LayerOpItem,
    apply_mutual_orthogonalization,
    apply_nullspace_projection,
    apply_proportional_spectral_budget,
    apply_ridge_sidecar_transport,
    apply_source_free_anisotropic_alignment,
    apply_ties_sign_election_chunked,
    compute_combined_spectral_norm,
    run_pass1_streaming_analysis,
)
from lora_hub.presets import LoRARole


def _make_op(
    idx: int,
    A: torch.Tensor,
    B: torch.Tensor,
    strength: float = 1.0,
    key: str = "diffusion_model.blocks.0.mlp.fc1.weight",
    role: LoRARole = LoRARole.STYLE,
) -> LayerOpItem:
    return LayerOpItem(
        lora_index=idx,
        lora_name=f"lora_{idx}",
        role=role,
        comfy_weight_key=key,
        module_path="blocks.0.mlp.fc1",
        offset=None,
        A=A,
        B=B,
        user_strength=strength,
        alpha_scale=1.0,
        effective_scale=strength,
        rank=int(A.shape[0]),
    )


def test_pass1_streaming_exact_norm_cosine_and_regions():
    torch.manual_seed(0)
    A1 = torch.randn(4, 32)
    B1 = torch.randn(64, 4)
    # Opposite sign delta -> cosine = -1.0 (conflict!)
    op1 = _make_op(0, A1, B1, strength=1.0, key="k_conflict")
    op2 = _make_op(1, A1.clone(), -B1.clone(), strength=1.0, key="k_conflict")
    # Unique layer
    op_u = _make_op(0, A1, B1, strength=1.0, key="k_unique")

    report = run_pass1_streaming_analysis(
        {"k_conflict": [op1, op2], "k_unique": [op_u]},
        lora_user_strengths={0: 1.0, 1: 1.0},
        auto_strength_enabled=True,
    )
    assert report.unique_layers == 1
    assert report.conflict_layers == 1
    assert report.layer_stats["k_unique"].region == "unique"
    assert report.layer_stats["k_conflict"].region == "conflict"
    assert report.layer_stats["k_conflict"].min_cosine < -0.99

    # Single LoRA must get exact auto_strength == 1.0 (zero modification!)
    report_single = run_pass1_streaming_analysis(
        {"k_unique": [op_u]},
        lora_user_strengths={0: 3.0},
        auto_strength_enabled=True,
    )
    assert report_single.auto_strength_multipliers[0] == 1.0


def test_ties_sign_election_total_vs_frequency():
    torch.manual_seed(7)
    A = torch.eye(4, 16)
    B_pos = torch.ones((16, 4))
    B_neg = -torch.ones((16, 4))

    # Magnitude ratio > 2x -> total sign method: 3.0 positive dominates 1.0 negative
    op_big = _make_op(0, A, B_pos, strength=3.0)
    op_small = _make_op(1, A, B_neg, strength=1.0)
    res_total = apply_ties_sign_election_chunked([op_big, op_small], magnitude_ratio=3.0, density=0.9, chunk_rows=8)
    d_big = (res_total[0][1] @ res_total[0][0]) * res_total[0][2]
    d_small = (res_total[1][1] @ res_total[1][0]) * res_total[1][2]
    assert float(d_big.mean().item()) > 0.5
    # Conflicting smaller adapter suppressed on elected-positive coordinates
    assert float(d_small.abs().mean().item()) < 1e-4

    # Magnitude ratio <= 2x -> frequency vote: two +1.0 adapters beat one -1.2 adapter!
    op_p1 = _make_op(0, A, B_pos, strength=1.0)
    op_p2 = _make_op(1, A, B_pos, strength=1.0)
    op_n1 = _make_op(2, A, B_neg, strength=1.2)
    res_freq = apply_ties_sign_election_chunked([op_p1, op_p2, op_n1], magnitude_ratio=1.2, density=0.9, chunk_rows=8)
    d_net = sum((b @ a) * sc for a, b, sc in res_freq)
    d_neg = (res_freq[2][1] @ res_freq[2][0]) * res_freq[2][2]
    assert float(d_net[:, :4].mean().item()) > 1.95
    assert float(d_neg.abs().mean().item()) < 1e-4


def test_nullspace_projection_removes_distill_subspace():
    torch.manual_seed(1)
    U_k, _ = torch.linalg.qr(torch.randn(64, 8), mode="reduced")
    V_k, _ = torch.linalg.qr(torch.randn(32, 8), mode="reduced")
    A = torch.randn(4, 32)
    B = torch.randn(64, 4)

    A_p, B_p = apply_nullspace_projection(A, B, U_k, V_k, nullspace_lambda=1.0, preserve_norm=False)
    assert float((U_k.T @ B_p).norm().item()) < 1e-5
    assert float((A_p @ V_k).norm().item()) < 1e-5

    # Norm-preserving rotation removes 100% of U_k/V_k collision while rotating energy instead of shrinking!
    A_rot, B_rot = apply_nullspace_projection(A, B, U_k, V_k, nullspace_lambda=1.0, preserve_norm=True)
    assert float((U_k.T @ B_rot).norm().item()) < 1e-4
    assert float((A_rot @ V_k).norm().item()) < 1e-4
    assert float(B_rot.norm().item()) > float(B_p.norm().item())
    assert abs(float(B_rot.norm().item()) - float(B.norm().item())) / float(B.norm().item()) < 0.05


def test_source_free_anisotropic_align_and_ridge_sidecar():
    torch.manual_seed(2)
    # Create target weight with strong MiniMax-H3-style outlier channels in rows 0..3
    W = torch.randn(32, 32)
    W[:4] *= 6.0
    A = torch.randn(4, 32)
    B = torch.randn(32, 4)
    A_al, B_al = apply_source_free_anisotropic_alignment(A, B, W, blend=0.8)
    # Outlier channel rows should gain relative RMS weight while mean row RMS remains stable
    ratio_before = float(B[:4].norm() / B[4:].norm())
    ratio_after = float(B_al[:4].norm() / B_al[4:].norm())
    assert ratio_after > ratio_before

    # Ridge sidecar + neighbor-block fallback (`blocks.2` falls back to `blocks.1`)
    sidecar = {
        "blocks.1.mlp.fc1.ridge_d_out": torch.full((32,), 1.5),
        "blocks.1.mlp.fc1.ridge_U_out": torch.zeros((32, 4)),
        "blocks.1.mlp.fc1.ridge_V_out": torch.zeros((32, 4)),
        "blocks.1.mlp.fc1.ridge_d_in": torch.full((32,), 0.8),
    }
    A_r, B_r, hit = apply_ridge_sidecar_transport(A, B, "blocks.2.mlp.fc1", sidecar)
    assert hit is True
    assert torch.allclose(B_r, B * 1.5, atol=1e-5)
    assert torch.allclose(A_r, A * 0.8, atol=1e-5)


def test_mutual_orthogonalization_reduces_subspace_collision():
    torch.manual_seed(3)
    A1 = torch.randn(4, 32)
    B1 = torch.randn(64, 4)
    # LoRA 2 shares 90% of LoRA 1's output column space
    B2 = 0.9 * B1 + 0.1 * torch.randn(64, 4)
    A2 = torch.randn(4, 32)

    # LoRA 1 has higher strength (1.5 vs 0.8) so LoRA 1 stays intact and LoRA 2 orthogonalizes
    out = apply_mutual_orthogonalization(
        [(A1, B1, 1.5, 1.5, None), (A2, B2, 0.8, 0.8, None)],
        ortho_strength=1.0,
    )
    assert torch.allclose(out[0][1], B1, atol=1e-5)
    Q1, _ = torch.linalg.qr(B1, mode="reduced")
    assert float((Q1.T @ out[1][1]).norm().item()) < 1e-4


def test_creator_control_proportional_spectral_budget_no_nanny_clamping():
    """Verify Creator Control First:
    - Pushing a single LoRA to 3.0 hits ~3x harder than 1.0 (proportional budget, NOT clipped flat!).
    - Stacking 8 LoRAs at 1.0 stays cleanly bounded by `1.0 * base_cap`.
    - Setting `base_spectral_cap = 0.0` (unleashed) disables capping completely.
    """
    torch.manual_seed(4)
    A = torch.randn(8, 32)
    B = torch.randn(64, 8)

    # Single LoRA at strength 1.0 vs 3.0
    out_1 = apply_proportional_spectral_budget([(A, B, 1.0, 1.0, None)], base_spectral_cap=0.45)
    out_3 = apply_proportional_spectral_budget([(A, B, 3.0, 3.0, None)], base_spectral_cap=0.45)
    norm_1 = compute_combined_spectral_norm(out_1)
    norm_3 = compute_combined_spectral_norm(out_3)
    assert abs(norm_1 - 0.45) < 1e-4
    assert abs(norm_3 - 1.35) < 1e-4  # 3.0 hits exactly 3x harder than 1.0!

    # Eight stacked 1.0 LoRAs stay bounded at 0.45 combined!
    stack8 = [(torch.randn(4, 32), torch.randn(64, 4), 1.0, 1.0, None) for _ in range(8)]
    out_8 = apply_proportional_spectral_budget(stack8, base_spectral_cap=0.45)
    assert compute_combined_spectral_norm(out_8) <= 0.45 + 1e-4

    # Unleashed (0.0) leaves norm untouched
    raw_norm = compute_combined_spectral_norm([(A, B, 3.0)])
    out_unleashed = apply_proportional_spectral_budget([(A, B, 3.0, 3.0, None)], base_spectral_cap=0.0)
    assert abs(compute_combined_spectral_norm(out_unleashed) - raw_norm) < 1e-4

    # Pythagorean orthogonal-sum budget (relative_to_stack=True):
    # Two identical LoRAs constructively collide (2.0 * s0), so Pythagorean budget trims ONLY collision excess
    # down to ~sqrt(2) * s0 * cap, while a single normal LoRA (s0 <= 5.5) passes through 100% UNCHANGED!
    A_s = torch.randn(4, 32) * 0.25
    B_s = torch.randn(64, 4) * 0.25
    s_single = compute_combined_spectral_norm([(A_s, B_s, 1.0)])
    out_single_pyth = apply_proportional_spectral_budget(
        [(A_s, B_s, 1.0, 1.0, None)], base_spectral_cap=1.05, relative_to_stack=True
    )
    assert abs(compute_combined_spectral_norm(out_single_pyth) - s_single) < 1e-4

    out_collide_pyth = apply_proportional_spectral_budget(
        [(A_s, B_s, 1.0, 1.0, None), (A_s.clone(), B_s.clone(), 1.0, 1.0, None)],
        base_spectral_cap=1.00,
        relative_to_stack=True,
    )
    norm_collide = compute_combined_spectral_norm(out_collide_pyth)
    assert abs(norm_collide - (2.0 ** 0.5) * s_single) < 1e-3


def test_spectral_norm_gram_power_iter_matches_exact_svd():
    torch.manual_seed(99)
    # Multi-LoRA stack including rank-deficient and closely spaced singular values
    factors = [
        (torch.randn(8, 48), torch.randn(96, 8), 1.3),
        (torch.randn(12, 48), torch.randn(96, 12), -0.7),
        (torch.zeros(4, 48), torch.randn(96, 4), 1.0),  # zero / rank-deficient
    ]
    W_dense = sum(sc * (B @ A) for A, B, sc in factors)
    exact = float(torch.linalg.svdvals(W_dense)[0].item())
    fast = compute_combined_spectral_norm(factors)
    assert abs(fast - exact) / max(1e-6, exact) < 2e-3


def test_ties_cuda_and_cpu_parity():
    torch.manual_seed(77)
    A_base = torch.randn(8, 64) * 0.2
    B_base = torch.randn(128, 8) * 0.2
    items = []
    for k, sign in enumerate((1.0, -1.0, 1.0)):
        items.append(
            LayerOpItem(
                lora_index=k,
                lora_name=f"l{k}",
                role=LoRARole.STYLE,
                comfy_weight_key="diffusion_model.blocks.0.attn.qkv.weight",
                module_path="blocks.0.attn.qkv",
                offset=None,
                A=A_base + torch.randn_like(A_base) * 0.02,
                B=sign * B_base + torch.randn_like(B_base) * 0.02,
                user_strength=1.0,
                alpha_scale=1.0,
                effective_scale=1.0,
            )
        )
    cpu_out = apply_ties_sign_election_chunked(items, magnitude_ratio=1.0, density=0.75, device="cpu")
    assert len(cpu_out) == 3
    if torch.cuda.is_available():
        cuda_out = apply_ties_sign_election_chunked(items, magnitude_ratio=1.0, density=0.75, device="cuda")
        for (a_c, b_c, _), (a_g, b_g, _) in zip(cpu_out, cuda_out):
            assert torch.allclose(a_c, a_g.cpu(), atol=1e-4, rtol=1e-3)
            assert torch.allclose(b_c, b_g.cpu(), atol=2e-3, rtol=2e-2)
