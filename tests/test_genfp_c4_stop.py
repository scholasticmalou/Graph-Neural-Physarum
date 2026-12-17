"""A prefix may use actual observations only up to the current decision."""
import unittest
import numpy as np
import torch
from experiments.coordination.stop_probe import prefix, halt, cost_match, predict, auc
from experiments.coordination.stop_states import signals


class TestStopProbe(unittest.TestCase):
    def test_nonmonotone_service_and_ties(self):
        p=np.array([[5.,2.,3.,3.,1.],[4.,3.,2.,1.,.5]])
        ok=np.array([[1,0,1,1,0],[0,0,1,1,0]],bool)
        idx,best=prefix(p,ok,False)
        np.testing.assert_array_equal(idx,[[0,0,2,2,2],[-1,-1,2,3,3]])
        np.testing.assert_array_equal(best,[[5,5,3,3,3],[0,0,2,1,1]])
        idx2,_=prefix(p[:,:3],ok[:,:3],False)
        np.testing.assert_array_equal(idx[:,:3],idx2)
        np.testing.assert_array_equal(prefix(p,ok,True)[0],[[0,0,0,0,0],[-1,-1,2,2,2]])

    def test_first_and_budget(self):
        mask=np.zeros((3,16),bool)
        mask[0,1:4]=True
        mask[1,15]=True
        np.testing.assert_array_equal(halt(mask),[1,15,15])
        e=np.tile(np.arange(16),(2,1))
        np.testing.assert_allclose(cost_match(np.array([1,4]),e),[2.5,2.5])
        np.testing.assert_allclose(cost_match(np.array([15,15]),e),[15,15])

    def test_held_out_labels_do_not_affect_scores(self):
        x=np.arange(16.).reshape(4,2,2)
        y=np.array([[0,1],[0,0],[1,1],[1,0]],bool)
        valid=np.ones_like(y)
        groups=np.array([0,0,1,1])
        first=predict(x,y,valid,groups,False)
        y[:2]=~y[:2]
        second=predict(x,y,valid,groups,False)
        np.testing.assert_array_equal(first[:2],second[:2])
        self.assertIsNone(auc(np.ones(4,bool),np.ones(4)))
        self.assertEqual(auc(np.array([0,1],bool),np.ones(2)),.5)

    def test_no_motion_and_padding(self):
        x=torch.tensor([[1.,2.,0.]],dtype=torch.float64)
        valid=x>0
        h=torch.tensor([[[2.,1.],[2.,3.],[4.,5.]]],dtype=x.dtype)
        f=signals(x,x,h,valid,x,valid)
        self.assertTrue(f.isfinite().all())
        torch.testing.assert_close(f[:,9:11],x.new_tensor([[2.,2.]]))
        self.assertEqual(float(f[:,-2:].abs().sum()),0.)
