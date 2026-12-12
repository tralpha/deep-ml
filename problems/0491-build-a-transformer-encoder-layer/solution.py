import numpy as np

def _layer_norm(X, gamma, beta, eps):
    # STATS 
    mu = X.mean(axis=-1, keepdims=True)
    var = X.var(axis=-1, keepdims=True)
    # NORM
    X_hat = (X - mu) / np.sqrt(var + eps)
    # AFFINE
    return X_hat * gamma + beta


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
    B, T, D = X.shape
    H = num_heads
    assert D % H == 0
    dh = D // H 
    # MHA
    Q = X @ weights["W_q"] # B T D
    K = X @ weights["W_k"]
    V = X @ weights["W_v"]

    def split(x):
        return x.reshape(B, T, H, dh).transpose(0, 2, 1, 3)

    Qh, Kh, Vh = map(split, [Q, K, V]) # B H T dh 
    scores = Qh @ Kh.transpose(0, 1, 3, 2) # B H T dh @ B H dh T = B H T T
    scores = np.exp(scores - scores.max(axis=-1, keepdims=True))
    attn = scores / scores.sum(axis=-1, keepdims=True)
    ctx = attn @ Vh # B H T dh 
    ctx = ctx.transpose(0, 2, 1, 3).reshape(B, T, D)
    attn_out = ctx @ weights["W_o"]
    # LayerNorm
    h1 = _layer_norm(X + attn_out, weights["gamma1"], weights["beta1"], eps)
    # FFN
    ff = np.maximum(0.0, h1 @ weights["W1"] + weights["b1"])
    ff = ff @ weights["W2"] + weights["b2"]
    # LayerNorm
    attn_out = _layer_norm(h1 + ff, weights["gamma2"], weights["beta2"], eps)
    return attn_out 

