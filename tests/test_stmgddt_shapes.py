"""Synthetic forward/backward smoke test; run from project root.

python tests/test_stmgddt_shapes.py
"""
from types import SimpleNamespace

import torch

from models.STMGDDT import Model


def main():
    cfg = SimpleNamespace(
        seq_len=36,
        pred_len=3,
        enc_in=10,
        d_model=32,
        n_heads=4,
        d_ff=64,
        e_layers=2,
        d_layers=2,
        dropout=0.1,
        st_blocks=2,
        num_nodes=134,
    )
    model = Model(cfg)
    batch = {
        "past_values": torch.randn(2, 36, 134, 10),
        "graph_adj": torch.randint(0, 2, (2, 3, 134, 134)).float(),
    }
    output = model(batch)
    assert output["pred"].shape == (2, 3, 134, 1), output["pred"].shape
    loss = output["pred"].square().mean()
    loss.backward()
    print("STMGDDT smoke test passed:", tuple(output["pred"].shape))


if __name__ == "__main__":
    main()
