"""Public inference and physical input contracts; synthetic tests only, no archives."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from experiments.extensions.microvascular.microvascular_physics import generate_synthetic_microvascular_dataset
from experiments.extensions.thermal.thermal_physics import ThermalNetwork
from experiments.transport_adapters import Linear, Microvascular, Thermal, Water
from src.datasets import generate_delaunay_dataset
from src.determinism import sha256_json
from src.genfp import GenFP, Goal, Task, design
from src.genfp_unified import GenFP as Legacy
from src.genfp_goal import ModulatedDrive
from src.genfp_field_coordinates import FieldDrive
from src.hanoi_hydraulics import generate_synthetic_water_dataset, HANOI_COST_GAMMA, HANOI_COST_COEFF
from src.material_coordinates import MaterialCoordinates


def linear(k=1):
    batch = generate_delaunay_dataset(2,10,12,num_scenarios=k,seed=43,dtype=torch.float64)
    chart = MaterialCoordinates(batch.lengths,batch.budget,batch.edge_mask,.5,.25,2.)
    return batch,chart,chart.to_shares(torch.ones_like(batch.lengths))


def heat():
    return ThermalNetwork(edges=((0,1),(0,2),(1,2)), lengths=(1.,1.,1.),
        heat=(1.,0.,0.), fixed=(0.,294.,300.), area=(.03,.01,.02),ambient=300.,
        limit=(315.,float("inf"),float("inf")),budget=3., minimum=.2,maximum=3.)


class ReleaseChecks(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_rng_state,torch.get_rng_state())
        torch.manual_seed(13)
        self.model = GenFP().eval()
        with torch.no_grad():
            self.model.drive.residual[-1].weight.uniform_(-.2,.2)

    def test_complete_model_and_portable_load(self):
        self.assertEqual(sum(p.numel() for p in self.model.parameters()),25800)
        self.assertEqual(sum(p.numel() for p in Legacy().parameters()),25703)
        self.assertEqual(sum(isinstance(m,torch.nn.GRUCell) for m in self.model.modules()),1)
        legacy = Legacy().double()
        legacy.drive = FieldDrive(ModulatedDrive(legacy.drive,True).double(),"shared")
        legacy.load_state_dict(self.model.state_dict(),strict=True)
        with TemporaryDirectory() as temp:
            p = Path(temp)/"model.pt"
            torch.save(self.model.checkpoint(seed=7,sources={}),p)
            before = torch.get_rng_state()
            net = GenFP.from_checkpoint(p,expected_seed=7)
            self.assertTrue(torch.equal(before,torch.get_rng_state()))
            self.assertFalse(net.training)
            self.assertFalse(any(q.requires_grad for q in net.parameters()))
            th = Thermal(heat(),torch.full((1,3),1/3,dtype=torch.float64))
            task = Task(Goal.TEMPERATURE)
            a,b = (design(m,th,task,steps=2) for m in (legacy,net))
            self.assertTrue(torch.equal(a.shares,b.shares))
            self.assertTrue(torch.equal(a.cost,b.cost))
            self.assertEqual(b.calls["reference_solves"],2)

    def test_reject_wrong_component_config_tensor_and_seed(self):
        with TemporaryDirectory() as temp:
            p = Path(temp)/"bad.pt"
            def reject(d,**kwargs):
                torch.save(d,p)
                with self.assertRaises(ValueError):
                    GenFP.from_checkpoint(p,**kwargs)
            packet = self.model.checkpoint(seed=1,sources={})
            reject(packet,expected_seed=0)
            reject(self.model.drive.residual.state_dict())
            packet["meta"]["config"]["field_coordinates"]="separate"
            packet["fingerprint"]=sha256_json(packet["meta"])
            reject(packet)
            packet = self.model.checkpoint(seed=1,sources={})
            k = "drive.residual.2.weight"
            packet["state_dict"][k].add_(1.)
            reject(packet)
            packet["state_dict"][k].fill_(float("nan"))
            reject(packet)
            del packet["state_dict"][k]
            reject(packet)

    def test_one_field_not_one_column_of_a_multiload_problem(self):
        batch,co,x = linear()
        adapter = Linear.from_batch(batch,co,x)
        result = design(self.model,adapter,Task(),steps=2)
        self.assertEqual(result.calls,dict(loaded=6,forward=16,transpose=8,reference_columns=0,reference_solves=0))
        self.assertTrue(result.feasible.all())
        self.assertTrue(torch.equal(result.best_at,result.cost.argmin(0)))
        with self.assertRaisesRegex(ValueError,"multi-demand"):
            Linear.from_batch(*linear(2))
        with self.assertRaisesRegex(ValueError,"N-1"):
            Linear.from_batch(batch,co,x,failure_weight=.5)
        with self.assertRaises(ValueError):
            design(self.model,adapter,Task(Goal.TEMPERATURE))
        with self.assertRaises(ValueError):
            design(self.model,Linear.from_batch(batch,co,x*.9),Task(),steps=0)

    def test_eligibility_tie_and_failure(self):
        problem = Linear.from_batch(*linear())
        first = design(self.model,problem,Task(),steps=0)
        self.assertTrue(first.feasible.all())
        self.assertFalse(first.success.any())
        self.assertTrue(torch.equal(first.best_shares,problem.initial))
        m = first.margin.new_tensor([[0.,-1.],[-.1,-.1],[1.,-1.]])
        bad = replace(first,cost=m.new_tensor([[1.,1.],[0.,2.],[1.,0.]]),
                      margin=m,shares=first.shares.expand(3,-1,-1))
        self.assertEqual(bad.best_at.tolist(),[0,-1])
        self.assertTrue(bad.best_shares[1].isnan().all())
        self.assertFalse(bad.held.any())

    def test_water_thresholds_and_single_scenario(self):
        g = generate_synthetic_water_dataset(1,22,22,num_scenarios=1,dtype=torch.float64)
        co = MaterialCoordinates(g.lengths,g.budget,g.edge_mask,HANOI_COST_GAMMA,.01,10.,HANOI_COST_COEFF)
        x = g.lengths/g.lengths.sum(1,True)
        g = replace(g,elevations=torch.arange(22,dtype=x.dtype)[None])
        test = Water(g,co,x,head_scale=70.)
        torch.testing.assert_close(test.service.limit,g.h_min[:,None]+g.elevations)
        result = design(self.model,test,Task(),steps=1)
        self.assertEqual(result.calls["reference_solves"],0)
        threshold = g.h_min[:,None].expand_as(g.elevations)+1.
        second = Water(replace(g,h_min_node=threshold),co,x,head_scale=70.)
        self.assertTrue(torch.equal(second.service.limit,threshold))
        with self.assertRaisesRegex(ValueError,"multi-demand"):
            Water(replace(g,demands=g.demands.repeat(1,2,1)),co,x,head_scale=70.)
        with self.assertRaisesRegex(ValueError,"N-1"):
            Water(g,co,x,head_scale=70.,failure_weight=.5)

    def test_observed_damage_is_not_ensemble_optimization(self):
        g = generate_synthetic_microvascular_dataset(num_graphs=1,n_min=24,n_max=24,seed=72)
        x = g.coordinates().to_shares(g.d_init)
        occ = torch.zeros_like(g.edge_mask)
        occ[0,0] = True
        resource = Microvascular(g,x,occlusion=occ)
        a = design(self.model,resource,Task(recovery=True),steps=1)
        self.assertTrue(torch.equal(a.success,a.feasible))
        self.assertEqual(a.calls["loaded"],2)
        with self.assertRaises(ValueError):
            Microvascular(g,x,occlusion=occ.float())


if __name__=="__main__":
    unittest.main()
