import pytest
try:
    import torch
    import torch.nn as nn
except ModuleNotFoundError:
    pass


@pytest.mark.torch
def testScaledDotProductAttention():
    from deepchem.models import ScaledDotProductAttention as SDPA
    attn = SDPA()
    x = torch.ones(2, 5)
    # Linear layers for making query, key, value
    Q, K, V = nn.Parameter(torch.ones(5)), nn.Parameter(
        torch.ones(5)), nn.Parameter(torch.ones(5))
    query, key, value = Q * x, K * x, V * x
    mask = torch.Tensor([1, 0])
    x_out, attn_score = attn(query, key, value, mask=mask)
    torch.testing.assert_close(x_out, torch.ones(2, 5))
    torch.testing.assert_close(attn_score, torch.Tensor([[1, 0], [1, 0]]))


@pytest.mark.torch
def testScaledDotProductAttentionBatchedNoMask():
    from deepchem.models import ScaledDotProductAttention as SDPA
    torch.manual_seed(0)
    attn = SDPA()
    batch, seq_q, seq_k, d_k, d_v = 3, 4, 5, 8, 6
    query = torch.randn(batch, seq_q, d_k)
    key = torch.randn(batch, seq_k, d_k)
    value = torch.randn(batch, seq_k, d_v)

    x_out, attn_score = attn(query, key, value)
    assert x_out.shape == (batch, seq_q, d_v)
    assert attn_score.shape == (batch, seq_q, seq_k)
    torch.testing.assert_close(attn_score.sum(dim=-1),
                               torch.ones(batch, seq_q))


@pytest.mark.torch
def testScaledDotProductAttentionDropoutAndGradients():
    from deepchem.models import ScaledDotProductAttention as SDPA
    torch.manual_seed(0)
    attn = SDPA()
    query = torch.randn(2, 4, 6, requires_grad=True)
    key = torch.randn(2, 4, 6, requires_grad=True)
    value = torch.randn(2, 4, 5, requires_grad=True)

    # Full dropout in training mode zeroes attention weights and output
    drop = nn.Dropout(p=1.0)
    drop.train()
    x_zero, p_zero = attn(query, key, value, dropout=drop)
    torch.testing.assert_close(p_zero, torch.zeros_like(p_zero))
    torch.testing.assert_close(x_zero, torch.zeros_like(x_zero))

    # Eval mode disables dropout and preserves gradient flow
    drop.eval()
    x_out, _ = attn(query, key, value, dropout=drop)
    x_out.sum().backward()
    for tensor in (query, key, value):
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad).all()


@pytest.mark.torch
def testSelfAttention():
    from deepchem.models import SelfAttention as SA
    n, in_feature, out_feature = 10, 4, 8
    attn = SA(in_feature, out_feature, hidden_size=16)
    x = torch.randn((n, in_feature))
    x, attn = attn(x)
    assert x.size() == (out_feature, in_feature)


@pytest.mark.torch
def testSelfAttentionWeightsAndGradients():
    from deepchem.models import SelfAttention as SA
    torch.manual_seed(0)
    n, in_feature, out_feature = 10, 4, 8
    layer = SA(in_feature, out_feature, hidden_size=16)
    x_in = torch.randn((n, in_feature), requires_grad=True)

    x_out, attn_weights = layer(x_in)
    assert x_out.shape == (out_feature, in_feature)
    assert attn_weights.shape == (out_feature, n)
    torch.testing.assert_close(attn_weights.sum(dim=-1),
                               torch.ones(out_feature))

    x_out.sum().backward()
    for param in (x_in, layer.w1, layer.w2):
        assert param.grad is not None
        assert torch.isfinite(param.grad).all()
