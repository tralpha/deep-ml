import numpy as np

def _layer_norm(x, gamma, beta, eps):
    # STATS
    mu = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)
    # NORM
    x_hat = (x - mu) / np.sqrt(var) + eps
    # AFFINE
    return x_hat * gamma + beta 


def transformer_encoder_layer(X: np.ndarray, weights: dict, num_heads: int, eps: float = 1e-5) -> np.ndarray:
    """
    Forward pass of a single Transformer Encoder Layer.

    Args:
        X: Input tensor of shape (batch_size, seq_len, d_model)
        weights: Dictionary containing all weight matrices and normalization parameters
        num_heads: Number of attention heads
        eps: Epsilon for layer normalization

    Returns:
        Output tensor of shape (batch_size, seq_len, d_model)
    """
    # Your code here
    B, T, D = X.shape
    assert D % num_heads == 0
    d_heads = D // num_heads 
    # MHA
    Q = X @ weights["W_q"] # B, T, D 
    K = X @ weights["W_k"]
    V = X @ weights["W_v"]
    def split(x):
        return x.reshape(B, T, num_heads, d_heads).transpose(0, 2, 1, 3)
    Qh, Kh, Vh = map(split, [Q, K, V]) # B, N, T, Dh
    score = Qh @ Kh.transpose(0, 1, 3, 2) # B, N, T, T 
    score = score / np.sqrt(d_heads)
    score = np.exp(score - score.max(axis=-1, keepdims=True))
    score = score / score.sum(axis=-1, keepdims=True)
    attn = score @ Vh # B N T Dh 
    attn = attn.transpose(0, 2, 1, 3).reshape(B, T, D)
    out_att = attn @ weights["W_o"] # B T D 
    # Add Norm
    h1 = _layer_norm(out_att + X, weights["gamma1"], weights["beta1"], eps)
    # FFN
    ff = np.maximum(0.0, h1 @ weights["W1"] + weights["b1"])
    ff = ff @ weights["W2"] + weights["b2"]
    # Add Norm
    out = _layer_norm(h1 + ff, weights["gamma2"], weights["beta2"], eps)
    return out 
