"""Read-only accounting of injection changes: reallocated demands versus inter-source inflow."""
from multiprocessing import get_context
import torch
from audit_relapse_flow_split import (ROOT, DIR, setup, file, inputs, State, replace, reservoirs,
                                      JOBS, Supply, digest, e, write_result)

LOCK=e.read(ROOT/'split_done.json')


@torch.no_grad()
def check(job):
    name=file(job).stem+'.json'
    assert digest(DIR/name)==LOCK['files'][name]
    parts=e.read(DIR/name)['rows']
    data=torch.load(file(job),weights_only=True)
    seq=data['wide']
    m,old,pack,keys,_=inputs(*job)
    st=State(replace(old,h_min_node=pack['wide']))
    ids,heads,_,_=reservoirs(st)
    n=len(ids)
    B=st.top.full_incidence(torch.double).transpose(1,2)
    flows=[]
    worst=0.
    for z in seq:
        sup=Supply(st,z,ids)
        served=(sup.pi*st.g.demands[...,None]).sum(2)
        inj=(B[:,None]@z['Q'][...,None]).squeeze(-1).gather(2,ids[:,None].expand(n,2,-1))
        prev=sup.pi.gather(2,sup.u[...,None].expand(-1,-1,-1,ids.size(1)))
        transfers=[]
        for r in range(ids.size(1)):
            inflow=(sup.v==ids[:,None,r,None])&st.top.edge_mask[:,None]
            transfers.append((prev*(z['Q'].abs()*inflow)[...,None]).sum(2))
        cross=torch.stack(transfers,2)
        to_res=cross.sum(2)
        from_res=cross.sum(3)
        err=(inj-served-to_res+from_res).abs().max()
        assert err<1e-8,err
        worst=max(worst,float(err))
        flows.append((inj,served,to_res,from_res))
    out=[]
    for v in parts:
        b=keys.index(v['key'])
        s,t=v['sc'],v['t']
        r=int((ids[b]==v['dom_source']).nonzero()[0,0])
        vals={}
        for field,f,g in zip(('inj','customers','to_res','from_res'),flows[t],flows[t+1]):
            vals[field]=float(f[b,s,r])
            vals['d_'+field]=float(g[b,s,r]-f[b,s,r])
        vals.update(low_before=float(flows[t][0][b,s,0]),low_after=float(flows[t+1][0][b,s,0]),
                    absorbed=float(flows[t+1][3][b,s,0]-flows[t][3][b,s,0]))
        assert abs(vals['d_inj']-v['dsource'])<1e-9
        vals['net_cross']=vals['d_to_res']-vals['d_from_res']
        out.append(vals)
    return dict(rows=out,err=worst)


if __name__=='__main__':
    setup()
    with get_context('fork').Pool(12) as pool:
        sources=pool.map(check,JOBS,chunksize=1)
    table={file(job).stem+'.json':v for job,v in zip(JOBS,sources)}
    write_result(ROOT/'source_balance.json',dict(files=table,split=LOCK['files'],
                 code=digest(ROOT/'check_relapse_sources.py')))
    print('BALANCE',max(z['err'] for z in sources))
