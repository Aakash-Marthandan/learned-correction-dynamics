import torch.nn.functional as F

def _sdpa_bshd_layout(query, key, value, **kw):
    out = F.scaled_dot_product_attention(query, key, value, **kw)
    return out.transpose(1, 2).contiguous().transpose(1, 2)

def patch_trm_layers():
    import trm.models.layers as L
    if getattr(L, '_mps_patched', False):
        return
    L.scaled_dot_product_attention = _sdpa_bshd_layout
    L._mps_patched = True
