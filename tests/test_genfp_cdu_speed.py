import copy
from datetime import datetime,timedelta,timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from types import FunctionType,SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from experiments.coordination.cdu_checkpoint import pipelined
from experiments.coordination.cdu_speed_report import SPEED,audit,check,read,timing


class SpeedTest(unittest.TestCase):
    def test_checkpoint_order_and_final_exports(self):
        def loop(root,x):
            for i in range(3):
                if i==0:
                    torch.save(x,root/"best_primal_model.pt")
                for name in ("primal","dual"):
                    torch.save(x,root/(name+"_model.pt"))
                finish(x,None,None,i,0,root)
                assert (root/"primal_model.pt").exists()==(i==2)
                x.add_(1)

        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            seen=[]
            runtime=SimpleNamespace(CHECK=root/"restart.pt",atomic=None)
            def record(**row):
                data=torch.load(runtime.CHECK,weights_only=False)
                seen.append((row["completed"],data["next_cycle"],data["x"].item()))
            def save(x,m,b,i,loss,path):
                runtime.atomic(runtime.CHECK,dict(next_cycle=i+1,x=x))
                runtime.status(stage="trained" if i==2 else "training",completed=i+1)
            runtime.status=record
            runtime.author=lambda:(SimpleNamespace(num_cycles=3),FunctionType(
                loop.__code__,dict(finish=save,torch=torch)))
            with pipelined(runtime):
                runtime.author()[1](root,torch.tensor(17))
                self.assertEqual(seen,[(1,1,17),(2,2,18),(3,3,19)])
            self.assertEqual(torch.load(root/"best_primal_model.pt").item(),17)
            for name in ("primal","dual"):
                self.assertEqual(torch.load(root/(name+"_model.pt")).item(),19)
            seen.clear()
            with patch.object(Path,"write_bytes",side_effect=OSError("full")):
                with self.assertRaisesRegex(OSError,"full"),pipelined(runtime):
                    save(torch.tensor(99),None,None,0,0,root)
            self.assertFalse(seen)
            self.assertEqual(torch.load(runtime.CHECK)["x"].item(),19)

    def test_cycle_boundary(self):
        t=datetime.now(timezone.utc)
        h=[]
        for i in range(101):
            t+=timedelta(seconds=(3000 if i==51 else
                     (900 if i%25==0 else 14) if i<51 else (70 if i%25==0 else 4)))
            h.append(dict(cycle=i,completed=i+1,dual_updates=8*(i+1),
                          primal_updates=256*(i//25),utc=t.isoformat()))
        stats=timing(h,51)
        self.assertEqual(stats["before"]["heavy_n"],2)
        self.assertEqual(stats["after"]["heavy_n"],2)
        self.assertEqual(stats["after"]["light_s"],4)
        self.assertEqual(stats["remaining_heavy"],75)
        self.assertAlmostEqual(stats["after"]["remaining_hours"],(75*70+1824*4)/3600)
        self.assertNotIn("remaining_hours",timing(h[:54],51)["after"])
        io=timing(h,51,80)
        self.assertEqual(io["after"]["heavy_n"],1)
        self.assertEqual(io["pipelined"]["light_n"],19)
        self.assertEqual(io["pipelined"]["heavy_s"],70)
        self.assertEqual(io["pipelined"]["remaining_hours"],stats["after"]["remaining_hours"])
        h[-1]["primal_updates"]-=1
        with self.assertRaises(AssertionError):
            timing(h,51)

    @unittest.skipUnless((SPEED/"fused.json").exists(),"requires archived CUDA gate")
    def test_gate_is_strict(self):
        report=read(SPEED/"fused.json")
        check(report)
        for field in ("grads","params","multiplier","cuda_rng","da","adam","loss"):
            wrong=copy.deepcopy(report)
            wrong["primal"]["errors"][field]["absolute"]=1.e-10
            with self.assertRaises(AssertionError):
                check(wrong)

    @unittest.skipUnless((SPEED/"active.json").exists(),"requires the completed handoff")
    def test_history_continuity(self):
        report=audit()
        self.assertGreater(report["complete"],report["switched"])
        self.assertEqual(report["remaining_heavy"]+report["remaining_normal"],2000-report["complete"])
