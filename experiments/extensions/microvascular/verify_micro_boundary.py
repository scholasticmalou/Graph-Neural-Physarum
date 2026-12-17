"""Cross-check real and synthetic power differences on existing endpoint pairs only."""
import csv
import math
import torch

from run_micro_o import ROOT, NAME, read, data, archive, start, physics, solve, metric, sha256_file
from genfp_micro_o import feasible_anatomy


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    frozen=archive()
    result=read(ROOT/(NAME+'.json'))
    output=[]
    for tag in ('id_24','ood_42','equal_pressure_24','anatomy'):
        p=ROOT/'assessment'/f'{tag}.json'
        assert sha256_file(p)==result['tasks'][tag]['raw']
        ref=read(p)
        real=tag=='anatomy'
        if real:
            g=feasible_anatomy(physics.MicrovascularBatch(**frozen['real_holdout_secomb']))
            assert (g.fixed_mask.sum(1)==1).all() and (g.node_inflow!=0).sum()==35
        else:
            g=data(frozen,tag)
            assert not g.node_inflow.any() and (g.fixed_mask.sum(1)==4).all()
        sign=-1 if real else 1
        co=g.coordinates()
        sol=solve(g,co,start(g))
        scale=physics.POWER_NW_PER_NL_MMHG_MIN
        for arm,record in ref['runs'].items():
            if arm=='stay':
                continue
            rows=record['rows']
            end=g.lengths.new_tensor([r['final'] for r in rows])
            co.require_feasible(end)
            nxt=solve(g,co,end)
            assert nxt['mass_residual'].max()<1e-6
            power,obj=metric(nxt,g)
            dG=nxt['G']-sol['G']
            pieces=sign*scale*dG*sol['dP']*nxt['dP']
            delta=power-scale*sol['dissipation']
            err=(pieces.sum(1)-delta).abs()
            torch.testing.assert_close(pieces.sum(1),delta,rtol=1e-8,atol=1e-8)
            for j,r in enumerate(rows):
                assert math.isclose(float(power[j]),r['power'],rel_tol=1e-10)
                assert math.isclose(float(obj[j]),r['obj'],rel_tol=1e-8)
                assert bool(nxt['cap_feasible'][j])==r['ok']
                output.append(dict(task=tag,arm=arm,graph=j,sign=sign,old_nW=float(sol['dissipation'][j]*scale),
                    power_nW=float(power[j]),change_nW=float(delta[j]),cross_nW=float(pieces[j].sum()),
                    up_conductance_nW=float(pieces[j][dG[j]>0].sum()),
                    down_conductance_nW=float(pieces[j][dG[j]<0].sum()),error_nW=float(err[j])))
    assert len(output)==390
    file=ROOT/(NAME+'_POWER.csv')
    with file.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(output[0]))
        w.writeheader()
        w.writerows(output)
    print(len(output),max(v['error_nW'] for v in output),sha256_file(file))
    for row in output:
        if row['task']=='anatomy' and row['arm'] in ('unit','o0','o1'):
            print(row)


if __name__=='__main__':
    main()
