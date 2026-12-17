"""Evaluate actual moves and bounded repair chords; no fitting, gradients or real data."""
import json
import sys
from time import perf_counter
import numpy as np
import torch

from freeze import ROOT, digest
from preview import incidence, micro_sources, water_sources, preview
from src.hanoi_hydraulics import WATER_GAMMA_KW, WaterNetworkBatch, solve_hazen_williams
from src.genfp_service_paths import route

RADII = (.001,.005,.01,.02,.05,.10,.25,1.)
LIMIT = 96


class Domain:
    def __init__(self,b):
        self.water = b['domain']=='water'
        if self.water:
            from formal_water import ADAPTER
            g = WaterNetworkBatch(**b['graph'])
            self.chart = ADAPTER.coordinates
            self.unit = WATER_GAMMA_KW
            fixed = g.effective_res_mask()
            self.targets = g.node_mask & ~fixed
            self.tol = 1.e-4
            self.floor = g.effective_h_min()
            hi = g.effective_res_heads().masked_fill(~fixed,-torch.inf).amax(1,keepdim=True)
            lo = self.floor.masked_fill(~self.targets,torch.inf).amin(1,keepdim=True)
            self.scale = (hi-lo).abs().clamp_min(1e-6).expand_as(self.floor)
        else:
            import microvascular_physics as ph
            g = ph.MicrovascularBatch(**b['graph'])
            self.chart = ph.MicrovascularBatch.coordinates
            self.unit = ph.POWER_NW_PER_NL_MMHG_MIN
            self.targets = g.capillary_mask & g.edge_mask
            fixed = g.fixed_mask
            self.tol = 1.e-6
            self.floor = g.q_min_capillary
            self.scale = self.floor.clamp_min(.1)
        self.g,self.occ = g,b['occ']
        self.free = g.node_mask & ~fixed
        self.B = incidence(g.edge_index,g.edge_mask,self.free,b['path'].dtype)
        self.clock = dict(full=0.,source=0.,local=0.,mix=0.,drop=0.,sec=0.,states=0,moves=0,
                          full_batches=0,move_batches=0)
        self.data = []

    def state(self,idx,x):
        g = self.g.slice(idx)
        c = self.chart(g)
        c.require_feasible(x,atol=1.e-8)
        t = perf_counter()
        d = c.to_native(x)
        if self.water:
            z = solve_hazen_williams(d,g)
            val = dict(q=z['Q'],p=z['H'],h=z['dH'])
        else:
            from microvascular_physics import solve_microvascular_flow
            z = solve_microvascular_flow(d,g,occluded_edge_mask=None if self.occ is None else self.occ[idx])
            assert z['mass_residual'].max()<1.e-6
            val = dict(q=z['Q'][:,None],p=z['P'][:,None],h=z['dP'][:,None],G=z['G'][:,None])
        self.clock['full'] += perf_counter()-t
        self.clock['states'] += len(x)
        self.clock['full_batches'] += 1
        val['x'] = x
        val['r'] = self.margin(idx,val['p'],val['q'])
        val['power'] = self.power(val['h'],val['q'])
        return val

    def power(self,h,q):
        return (h*q).sum(-1).mean(-1)*self.unit

    def margin(self,idx,p,q):
        level = p.amin(1) if self.water else q[:,0].abs()
        return (level-self.floor[idx]).masked_fill(~self.targets[idx],0.)

    def compare(self,idx,cur,nxt,arm,step):
        x,y,q,p,h = cur['x'],nxt['x'],cur['q'],cur['p'],cur['h']
        g = self.g.slice(idx)
        em = g.edge_mask
        free = self.free[idx,None].expand_as(p)
        B = self.B[idx,None].expand(-1,q.shape[1],-1,-1)
        out = dict(i=idx,arm=np.asarray(arm),step=step,move=(x-y).abs().sum(-1)*.5,
                   power0=cur['power'],r0=cur['r'],r=nxt['r'],power=nxt['power'])
        t = perf_counter()
        c = self.chart(g)
        if self.water:
            src = water_sources(g,c,x,q,y)
        else:
            occ = None if self.occ is None else self.occ[idx]
            src = micro_sources(g,c,occ,cur['G'],h,y)
        self.clock['source'] += perf_counter()-t
        self.clock['moves'] += len(y)
        self.clock['move_batches'] += 1
        norm = q.abs().sum((1,2)).clamp_min(1.e-12)
        def measure(v):
            return v.abs().sum((1,2))/norm
        delta = nxt['q']-q
        out['change'] = measure(delta)
        out['zero_ratio'] = (q.abs()/q.abs().amax(-1,keepdim=True)).masked_fill(~em[:,None],1.).amin((1,2))
        out['reverse'] = ((q*nxt['q'])<0).sum((1,2))
        for a,dp,dh,dq,sec in preview(B,free,src):
            self.clock[a] += sec
            hp,qp = h+dh,q+dq
            out[a+'_r'] = self.margin(idx,p+dp,qp)
            out[a+'_power'] = self.power(hp,qp)
            out[a+'_err'] = measure(delta-dq)
            out[a+'_mass'] = measure((B.transpose(-1,-2)@dq[...,None]).squeeze(-1))
            out[a+'_neg'] = ((hp*qp)<-1.e-10).sum((1,2))
            out[a+'_peak'] = (delta-dq).abs().amax((1,2))
        if self.water:
            # Direct source location plus upstream/downstream reach of *newly lost* users.
            # Freeze routing on current flow; an exact label here is never used as input.
            edge = g.edge_index.masked_fill(~em[:,None],0)
            service0 = self.targets[idx] & (cur['r']>=-self.tol)
            dist = service0 & (nxt['r'] < -self.tol)
            far = dist.clone()
            v0,v1 = edge.unbind(1)
            for _ in range(2):
                prev = far.long()
                far = (prev.scatter_add(1,v0,prev.gather(1,v1)).scatter_add(1,v1,prev.gather(1,v0))>0)
            remote = em & ~far.gather(1,v0) & ~far.gather(1,v1)
            def reach(r):
                source = (service0 & (r < -self.tol)).to(p)[:,None].expand_as(p)
                sent = [route(source,q,p,edge,em,self.free[idx],downstream=down) for down in (False,True)]
                return torch.stack(sent).amax((0,2))>1.e-10
            truth = reach(nxt['r']) & remote
            out['remote'] = truth.sum(1)
            out['dist'] = dist.sum(1)
            for a in ('mix','drop','sec'):
                seen = reach(out[a+'_r']) & remote
                out[a+'_hit'] = (seen & truth).sum(1)
                out[a+'_extra'] = (seen & ~truth).sum(1)
        for k,v in out.items():
            if isinstance(v,torch.Tensor):
                assert torch.isfinite(v).all(),k
                out[k] = v.numpy()
        self.data.append(out)


def take(states,idx):
    return {k:v[idx] for k,v in states.items()}


def concat(states):
    return {k:torch.cat([z[k] for z in states]) for k in states[0]}


def run(f):
    b = torch.load(f,weights_only=True)
    D = Domain(b)
    path = b['path']
    n = path.size(0)
    ii = torch.arange(n).repeat_interleave(16)
    rows = torch.arange(len(ii))
    full = concat([D.state(ii[sl],path.flatten(0,1)[sl]) for sl in rows.split(LIMIT)])
    r = full['r'].view(n,16,-1)
    power = full['power'].view(n,16)
    gaps = (-r).clamp_min(0).amax(-1)
    ok = gaps <= D.tol
    for j,ref in enumerate(b['ref']):
        assert ok[j,-1].item()==ref['ok'],(j,ref['ok'],gaps[j,-1])
        assert abs(gaps[j,-1]-ref['gap'])<1e-7
        assert abs(power[j,-1]-ref['kW' if D.water else 'power'])<1e-6
        if not D.water:
            for name,v in [('power_t',power),('gap_t',gaps)]:
                torch.testing.assert_close(v[j],v.new_tensor(ref[name]),atol=1e-7,rtol=1e-9)
    for sl in rows[rows%16!=15].split(LIMIT):
        D.compare(ii[sl],take(full,sl),take(full,sl+1),['actual']*len(sl),sl%16+1)
    # Keep unsuccessful directions too: a preview cannot know which endpoint will work.
    probes = []
    for j in (~ok[:,-1]).nonzero().flatten().tolist():
        x = path[j,-1]
        aims = {k:z[j] for k,z in b['alt'].items()}
        prev = ok[j,:-1].nonzero().flatten()
        if len(prev):
            aims['last_good'] = path[j,prev[-1]]
        for name,z in aims.items():
            mass = float((x-z).abs().sum()*.5)
            if mass < 1e-12:
                continue
            for budget in RADII:
                ratio = min(budget/mass,1.)
                probes.append((j,name,x+ratio*(z-x)))
                if ratio==1.:
                    break
    for start in range(0,len(probes),LIMIT):
        ids,arms,ys = zip(*probes[start:start+LIMIT])
        idx = torch.tensor(ids)
        D.compare(idx,take(full,idx*16+15),D.state(idx,torch.stack(ys)),arms,torch.zeros_like(idx))
    out = {k:np.concatenate([z[k] for z in D.data]) for k in D.data[0]}
    attrs = {k:b[k] for k in ('domain','task','h','tag','keys','seed')}
    attrs.update(target=D.targets.numpy(),scale=D.scale.numpy(),tol=D.tol)
    np.savez_compressed(ROOT/'moves'/f.with_suffix('.npz').name,**out,**attrs)
    print(f.name,'trajectories',n,'failed',int((~ok[:,-1]).sum()),'probes',len(probes),flush=True)
    return dict(clock=D.clock,states=n,ok=int(ok[:,-1].sum()),probes=len(probes))


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    label = sys.argv[1]
    assert 'GATES PASS' in (ROOT/'gates.log').read_text()
    folder = ROOT/'moves'
    folder.mkdir(exist_ok=True)
    records = []
    for row in json.loads((ROOT/'frozen'/(label+'.json')).read_text())['runs']:
        f = ROOT/'frozen'/row['file']
        assert digest(f)==row['sha']
        result = run(f)
        out = folder/f.with_suffix('.npz').name
        records.append(dict(**result,source=row['sha'],file=out.name,sha=digest(out)))
    meta = dict(analysis=digest(__file__),physics=digest(ROOT/'preview.py'),runs=records)
    (folder/(label+'.json')).write_text(json.dumps(meta,indent=1))
    print('VERIFIED',label)


if __name__ == '__main__':
    main()
