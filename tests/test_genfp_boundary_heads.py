from dataclasses import replace
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

from src.genfp_boundary_head import BoundaryMean, relative_source_heads
from src.hanoi_hydraulics import track_gga_calls
from src.neural_physarum_v2 import rollout
from train_genfp_boundary_heads import WaterCase, train_batch
from water_boundary_head_pair import paired_panel, verify_toy


@pytest.fixture(params=["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"))])
def cases(request):
    torch.set_num_threads(1)
    torch.manual_seed(15)
    return tuple(g.to(request.param) for g in paired_panel((2,8,8,917)))


def test_two_pipe_exact_sign_flip():
    eq, alt = verify_toy()
    assert eq["gain_derivative"] > 0 > alt["gain_derivative"]
    assert min(eq["min_pressure_m"], alt["min_pressure_m"]) > 110.


def test_head_metadata_is_centered_fixed_and_gauge_invariant(cases):
    eq, alt = cases
    h = relative_source_heads(alt)
    assert torch.count_nonzero(relative_source_heads(eq)) == 0
    assert torch.count_nonzero(h[...,0][~alt.effective_res_mask()]) == 0
    assert h.abs().max() > .15
    shifted = replace(alt, res_heads_node=alt.res_heads_node + 5., h_min=alt.h_min+5.)
    torch.testing.assert_close(h, relative_source_heads(shifted), rtol=1e-12, atol=1e-12)


def test_same_data_exposure_and_equal_head_equivalence(cases):
    eq, alt = cases
    index = torch.arange(eq.batch_size, device=eq.lengths.device)
    d, dm = train_batch(eq, alt, index, 1, "D")
    h, hm = train_batch(eq, alt, index, 1, "H")
    torch.testing.assert_close(d.res_heads_node, h.res_heads_node)
    assert torch.equal(dm, hm) and dm.sum() == 1
    torch.testing.assert_close(d.demands, eq.demands, rtol=0., atol=0.)
    a = BoundaryMean(metadata=False,width=5).to(eq.lengths)
    b = BoundaryMean(metadata=True,width=5).to(eq.lengths)
    with torch.no_grad():
        a.head_projection.weight.fill_(.2)
    b.load_state_dict(a.state_dict(), strict=True)
    with track_gga_calls() as calls, torch.no_grad():
        for g in cases:
            case = WaterCase(g)
            x,y = (rollout(m.bind_graph(g,case.topology), case.chart,g,topology=case.topology,steps=2)
                   for m in (a,b))
            case.chart.require_feasible(y.shares[-1],atol=1e-12)
            if g is eq:
                torch.testing.assert_close(x.shares[-1],y.shares[-1],rtol=0.,atol=0.)
            else:
                assert (x.shares[-1]-y.shares[-1]).abs().max() > 1e-9
    assert (calls.nominal_calls,calls.n1_calls) == (8,0)
