"""Attach synthetic control distances and targets to the already scored panels. No equilibrium call."""
import numpy as np
from p2_assess import ROOT,read,old,SPLITS,sample_keys
from p2_frozen import dist

if __name__=="__main__":
    saved=read(ROOT/"synthetic.json")
    pack=old.archive()
    info={}
    for name in SPLITS:
        g=old.data(pack,name)
        assert sample_keys(g)==saved["setup"][name]["keys"]
        terminals=g.fixed_mask.clone()
        terminals[:,0]=False
        info[name+"_dist"]=dist(g,terminals).numpy()
        info[name+"_qmin"]=g.q_min_capillary.numpy()
        info[name+"_lo"]=g.coordinates().lower.numpy()
        info[name+"_hi"]=g.coordinates().upper.numpy()
        info[name+"_nodes"]=g.node_mask.numpy()
        info[name+"_edges"]=g.edge_index.numpy()
    np.savez_compressed(ROOT/"geometry.npz",**info)
    print("verified source graphs",len(info)//4)
