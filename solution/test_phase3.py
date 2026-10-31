"""Phase 3 pieces on the GPU, bit for bit against what they replace: RowAttention against
per-row SDPA with repeat_kv, the native_dropout keep-mask against nn.Dropout's, and activation
offloading (pinned host memory, side stream) against keeping the activations."""

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")


def _rows(lens, nq=12, nk=2, d=128, seed=0):
    torch.manual_seed(seed)
    n = sum(lens)
    q = torch.randn(n, nq * d, device="cuda", dtype=torch.float16, requires_grad=True)
    k = torch.randn(n, nk * d, device="cuda", dtype=torch.float16, requires_grad=True)
    v = torch.randn(n, nk * d, device="cuda", dtype=torch.float16, requires_grad=True)
    return q, k, v


@pytest.mark.parametrize("lens", [[1], [37], [300, 1, 129, 512]])
def test_row_attention_matches_sdpa(lens):
    from types import SimpleNamespace

    from solution.patches import packed

    d, groups = 128, 6
    attn = SimpleNamespace(head_dim=d, num_key_value_groups=groups, scaling=d ** -0.5)
    packing = SimpleNamespace(lens=lens, rows=lambda: packed.Packing.rows(packing))
    q, k, v = _rows(lens)
    grad = torch.randn(sum(lens), 12 * d, device="cuda", dtype=torch.float16)
    results = []
    for row_attention in (False, False, True):  # SDPA twice: its own run-to-run spread
        packed.ROW_ATTENTION = row_attention
        try:
            out = packed._attention(attn, q, k, v, packing)
        finally:
            packed.ROW_ATTENTION = True
        dq, dk, dv = torch.autograd.grad(out, (q, k, v), grad)
        results.append((out, dq, dk, dv))
    ref, again, ours = results
    assert torch.equal(ref[0], ours[0])  # the forward is deterministic: bit for bit
    # the memory-efficient backward splits long rows over keys and adds the parts with atomics,
    # so even SDPA against itself is not bitwise; ours must stay within that spread (or 1 ulp)
    for name, r, a, o in zip("qkv", ref[1:], again[1:], ours[1:]):
        spread = (r.float() - a.float()).abs().max().item()
        err = (r.float() - o.float()).abs().max().item()
        ulp = r.float().abs().max().item() * 2.0 ** -10
        print(f"d{name}: SDPA spread {spread:.3e}, ours {err:.3e}")
        assert err <= max(2 * spread, ulp), name


def test_native_dropout_mask_matches_nn_dropout():
    from types import SimpleNamespace

    from solution.patches import packed

    dropout = torch.nn.Dropout(0.05).train()
    mask = torch.zeros(3, 40, dtype=torch.bool, device="cuda")
    mask[0] = True
    mask[1, :33] = True
    mask[2, :15] = True
    packing = packed.Packing(mask)
    keeps, states = [], []
    for direct in (True, False):
        torch.manual_seed(5)
        if direct:
            keeps.append(packed._dropout_keep(dropout, packing, 64, "cuda"))
        else:  # what C2 did: nn.Dropout on a CUDA ones tensor
            ones = torch.ones((3, 40, 64), dtype=torch.float32, device="cuda")
            keeps.append(packing.gather(dropout(ones) != 0))
        states.append(torch.cuda.get_rng_state())
    assert torch.equal(keeps[0], keeps[1])
    assert torch.equal(states[0], states[1])  # the same RNG offset consumed


def test_offload_round_trip_is_exact():
    """A two-layer toy chain through Offload: the gradients equal the ones without it."""
    from solution.patches import packed

    torch.manual_seed(0)
    w = [torch.randn(512, 512, device="cuda", requires_grad=True) for _ in range(3)]
    x = torch.randn(1024, 512, device="cuda")

    def run(offload):
        mover = packed.Offload(torch.device("cuda"), range(2), ()) if offload else None
        h = x
        for i, wi in enumerate(w):
            if mover is not None and i <= 2:
                hooks, group = mover.layer(i)
                with hooks:
                    h = torch.tanh(h @ wi) * 1.5
                mover.copy_out(group)
            else:
                h = torch.tanh(h @ wi) * 1.5
        if mover is not None:
            mover.finish_forward()
            assert all(g.gpu is None for g in mover.groups.values())
        torch.cuda.synchronize()
        return torch.autograd.grad(h.square().sum(), w)

    ref, ours = run(False), run(True)
    for a, b in zip(ref, ours):
        assert torch.equal(a, b)
