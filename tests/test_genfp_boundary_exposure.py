from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

from train_genfp_boundary_exposure import (ARMS, EPOCHS, FIRST_SELECTION_EPOCH, MATCHED_UPDATE_EPOCH, expected_counts,
                                            updates, val_key)


@dataclass(frozen=True)
class Panel:
    graph_id: torch.Tensor
    res_heads_node: torch.Tensor

    def slice(self, ids):
        return Panel(self.graph_id[ids], self.res_heads_node[ids])


@pytest.mark.parametrize("seed", [0,1])
def test_exposure_schedule_aligns_each_graph_and_optimizer_update(seed):
    eq = Panel(torch.arange(64), torch.zeros(64, 1))
    alt = Panel(eq.graph_id, torch.ones(64, 1))
    rng = np.random.default_rng(7121 + seed)
    seen = {arm: torch.zeros((64,2), dtype=torch.long) for arm in ARMS}
    for epoch in range(1,EPOCHS+1):
        permutation = torch.from_numpy(rng.permutation(64))
        for arm in ARMS:
            n = [0,0,0,0]
            for ids in permutation.split(8):
                pairs = updates(eq, alt, ids, epoch, arm)
                for graph, condition in pairs:
                    assert torch.equal(graph.graph_id, ids)
                    assert torch.equal(graph.res_heads_node[:,0].bool(), condition)
                    seen[arm][ids, condition.long()] += 1
                    eq_count = (~condition).sum().item()
                    n[0] += eq_count
                    n[1] += 8-eq_count
                    n[2] += eq_count == 8
                    n[3] += 1
            target = expected_counts(arm)
            assert tuple(n[:2]+n[3:]) == target[:2]+target[3:]
            if arm != "D":
                assert n[2] == target[2]
        if epoch == MATCHED_UPDATE_EPOCH:
            assert torch.equal(seen["D_match"], torch.full_like(seen["D_match"], EPOCHS//2))
    assert torch.equal(seen["E"][:,0], seen["D_match"][:,0])
    assert (seen["D"] == EPOCHS//2).all()


def test_only_late_validation_can_select_checkpoint():
    late = [{"epoch":20,"service":[19,20],"log_ratio":[-1.,-1.]},
            {"epoch":21,"service":[20,20],"log_ratio":[-.1,-.2]}]
    early = {"epoch":1,"service":[20,20],"log_ratio":[-2.,-2.]}
    rows = [e for e in [early,*late] if e["epoch"] >= FIRST_SELECTION_EPOCH]
    assert min(rows,key=val_key)["epoch"] == 21
    assert MATCHED_UPDATE_EPOCH * 16 == EPOCHS * 8
