"""Exact CPU param & deployed-MB audit for 12L Twin-Full R=2 (24 effective layers) across widths d=1536, 1792, 2048."""

from ron.model import RONConfig, RONModel

CANDIDATES = [
    ("Twin12 d=1536 (6:1 GQA)", 1536, 24, 4),
    ("Twin12 d=1792 (7:1 GQA)", 1792, 28, 4),
    ("Twin12 d=2048 (8:1 GQA)", 2048, 32, 4),
    ("Twin12 d=2048 (4:1 GQA)", 2048, 32, 8),
]

for label, d, nh, nkv in CANDIDATES:
    cfg = RONConfig(
        vocab_size=49152,
        d_model=d,
        n_layers=12,
        n_heads=nh,
        n_kv_heads=nkv,
        max_seq_len=2048,
        ffn_op="ternary_158",
        mixer_type="ron_v2_bookend_gqa",
        local_window=12,
        combiner_phiq=True,
        use_engram=True,
        engram_tensorized=False,
        engram_dim=64,
        engram_table_size=262144,  # 32 MB Engram
        engram_lean_gate=True,
        engram_layers=[0, 2, 4, 6, 8, 10],
        routing_mode="loop",
        loop_mode="twin_full",
        loop_repeats=2,
        loop_pass2_init=1.0,
        max_visits=2,
        residual_mode="phiq_hyperop",
        residual_gate_rank=64,
    )
    m = RONModel(cfg)
    s = m.honest_summary()

    # Exact dense 24L equivalent (same width, 24 independent layers, dense BF16 FFN) for honest comparison!
    cfg_dense24 = RONConfig(**{**cfg.__dict__, "n_layers": 24, "ffn_op": "dense", "routing_mode": "static", "residual_mode": "scaled"})
    sd24 = RONModel(cfg_dense24).honest_summary()
    cfg_dense12 = RONConfig(**{**cfg.__dict__, "ffn_op": "dense"})
    sd12 = RONModel(cfg_dense12).honest_summary()

    emb_mb = (49152 * d * 2) / (1024 * 1024)
    print(
        f"{label:24s} | h={cfg.ffn_hidden_dim():4d} "
        f"| params={s['trainable_params']/1e6:6.1f}M "
        f"| deployed={s['deployed_mb']:6.1f} MB "
        f"(Emb={emb_mb:5.1f}, FFN={s['ffn_deployed_mb']:5.1f}, Eng={s['engram_table_mb']:4.1f}, Mix+Res={s['deployed_mb']-emb_mb-s['ffn_deployed_mb']-s['engram_table_mb']:5.1f}) "
        f"| vs 12L-Dense={sd12['deployed_mb']:6.1f} MB ({sd12['deployed_mb']/s['deployed_mb']:.2f}x) "
        f"| vs 24L-Dense={sd24['deployed_mb']:7.1f} MB ({sd24['deployed_mb']/s['deployed_mb']:.2f}x)"
    )
    del m
