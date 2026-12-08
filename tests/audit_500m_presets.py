"""Print exact parameter & deployed-MB audit for our 500M-class 24L & Twin-Full presets."""

from ron.model import RONModel
from train import get_preset

NAMES = ["ron_v2_24l_460m", "ron_v2_24l_500m", "ron_v2_twin12_500m"]

for p in NAMES:
    cfg = get_preset(p, 2048, 512, 8, 8, 0.25)
    cfg.vocab_size = 49152
    m = RONModel(cfg)
    s = m.honest_summary()
    print(
        f"{p:20s} | phys={cfg.n_layers:2d} eff={cfg.effective_layers():2d} "
        f"| d={cfg.d_model:4d} h={cfg.ffn_hidden_dim():4d} H={cfg.n_heads:2d}/{cfg.n_kv_heads} "
        f"| params={s['trainable_params']/1e6:6.1f}M | dep={s['deployed_mb']:6.1f} MB "
        f"(ffn={s['ffn_deployed_mb']:5.1f} MB, eng={s['engram_table_mb']:4.1f} MB)"
    )
    del m
