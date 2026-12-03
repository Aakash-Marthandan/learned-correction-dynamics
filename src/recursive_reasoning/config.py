"""Research implementation; see docs/PROVENANCE.md and third_party/NOTICE.md."""
from __future__ import annotations
import dataclasses
from dataclasses import dataclass

@dataclass(frozen=True)
class Config:
    d: int = 12
    d_b: int = 6
    d_a: int = 6
    d_ir: int = 32
    d_code: int = 32
    K: int = 64
    M: int = 2
    T: int = 4
    scales: int = 5
    canvas: int = 32
    attn_max_hw: int = 32
    d_task: int = 32
    beta_flux: float = 0.0
    beta_flux_nl: float = 0.0
    use_obj: bool = False
    beta_flux_obj: float = 0.0
    remat: bool = False
    w_void: float = 0.1
    lambda_size: float = 0.3
    equilibrium: bool = False
    t_max: int = 16
    res_tau: float = 0.05
    eta_floor: float = 0.0
    z_gate_init: float = 0.0
    eq_coupled: bool = False
    ni_sigma: float = 0.0
    flux_floors: str = ''
    sudoku_layout: str = 'origin'
    pool_arity: int = 2
    mixer_kind: str = 'seam'
    fpa_k: int = 0
    fpa_eps: float = 0.2
    fpa_w: float = 1.0
    z_norm: str = ''
    inner_k: int = 1
    hard_p: float = 0.0
    trm_token_mixer: str = 'mlp'
    trm_gm_dim: int = 64
    eta_fixed: float = 0.0
    eta_z_fixed: float = 0.0
    cell_kind: str = 'rg'
    trm_hidden: int = 512
    trm_layers: int = 2
    trm_h_cycles: int = 3
    trm_l_cycles: int = 6
    trm_expansion: float = 4.0
    trm_puzzle_emb_len: int = 16
    trm_lambda: float = 0.0
    trm_beta: float = 0.0
    trm_ri_sigma: float = 0.0
    loss_kind: str = 'softmax'
    dec_width: int = 256
    dec_coupling: bool = True
    dec_coupling_kind: str = 'mean'
    dec_token_mixer: str = 'mlp'
    dec_tok_dk: int = 32
    dec_attn_heads: int = 4
    dec_attn_dk: int = 32
    dec_commit: bool = False
    dec_commit_tau: float = 1.0
    dec_commit_w: float = 0.1
    dec_single_state: bool = False  # one recurrent carry, updated (trm_l_cycles + 1) times per cycle (Appendix A.8)
    dec_dropout: float = 0.0  # training-only dropout on the attention mixers' weights (Appendix A.8)
    decarc_heads: int = 4
    decarc_eval_start: str = 'fieldfix'
    fpa_frac: float = 0.25


# Fields added after the paper's benchmark runs. A run that leaves them at their default omits
# them from its recorded configuration, so earlier checkpoints and recipes keep identical keys.
OMIT_AT_DEFAULT = {'dec_single_state': False, 'dec_dropout': 0.0}


def config_record(cfg):
    """The configuration recorded in run files and checkpoints."""
    return {k: v for k, v in dataclasses.asdict(cfg).items()
            if not (k in OMIT_AT_DEFAULT and type(v) is type(OMIT_AT_DEFAULT[k]) and v == OMIT_AT_DEFAULT[k])}
