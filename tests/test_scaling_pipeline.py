"""Verify RON-v2 scaling presets (56M / 135M / 320M) & custom corpus ingestion."""

from pathlib import Path
import tempfile

from ron.model import RONModel
from train import get_preset
from prepare_curated import build_custom


def main():
    print("=== RON-v2 Assistant Scaling Tiers ===")
    for p in ("ron_v2_assistant", "ron_v2_135m", "ron_v2_320m"):
        cfg = get_preset(p, 512, 512, 8, 8, 0.25)
        m = RONModel(cfg)
        s = m.honest_summary()
        # Dense BF16 FFN comparison (16 BPW instead of 1.60 BPW)
        dense_ffn_mb = s["ffn_nominal_weights"] * 2.0 / (1024 * 1024)
        dense_tot_mb = s["deployed_mb"] - s["ffn_deployed_mb"] + dense_ffn_mb
        print(
            f"  {p:<18s} | d={cfg.d_model:4d} L={cfg.n_layers:2d} seq={cfg.max_seq_len:4d} | "
            f"params={s['trainable_params']/1e6:6.1f}M | ffn={s['ffn_deployed_mb']:5.2f}MB (vs {dense_ffn_mb:5.1f}MB dense) | "
            f"eng={s['engram_table_mb']:4.1f}MB | total={s['deployed_mb']:6.1f}MB (vs {dense_tot_mb:5.1f}MB dense)"
        )

    # Verify custom corpus ingestion (mixed .txt + chat .jsonl)
    with tempfile.TemporaryDirectory() as td:
        in_d = Path(td) / "in"
        out_d = Path(td) / "out"
        in_d.mkdir()
        (in_d / "notes.md").write_text("Gravity pulls masses together across spacetime. " * 20, encoding="utf-8")
        (in_d / "chat.jsonl").write_text(
            '{"messages":[{"role":"user","content":"What is 2+2?"},{"role":"assistant","content":"The answer is 4."}]}\n' * 10,
            encoding="utf-8",
        )
        build_custom(in_d, out_d)
        assert (out_d / "train.bin").exists() and (out_d / "train_mask.bin").exists()
        assert (out_d / "val.bin").exists() and (out_d / "val_mask.bin").exists()
    print("SCALING PRESETS & CUSTOM INGEST PASSED!")


if __name__ == "__main__":
    main()
