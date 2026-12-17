"""Separate magnitude, direction and subsequent actor on the six pre-specified tail cases."""
from pathlib import Path

import torch

from audit_frozen_paths import State, a, e, policies, setup, shard, step, write_result
from src.hanoi_hydraulics import track_gga_calls


@torch.no_grad()
def run():
    setup()
    records=[]
    for i in (78,79):
        raw,keys,cases=shard(i)
        _,graph,_,x0,_=cases['nominal']
        for s in (0,1):
            actors=policies(s)
            for j in range(8):
                index=raw['j']+j
                if index not in (1,6,11): continue
                st=State(graph.slice([j]))
                w,m=[q.bind_graph(st.g,st.top) for q in actors]
                x=x0[j:j+1]
                hn=hw=None
                for t in range(4):
                    obs,_=st.observe(x)
                    y,hn=step(m,st,obs,hn,x)
                    v,hw=step(w,st,obs,hw,x)
                    moves=[float(a.tv(x,u)) for u in (y,v)]
                    samples=[]
                    for name,proposal,native in [('E',y,moves[0]),('W',v,moves[1])]:
                        d=proposal-x
                        for magnitude,mass in zip(('E','W'),moves):
                            scale=mass/native
                            trial=x+d*scale
                            if ((trial<st.co.lower-1e-10)|(trial>st.co.upper+1e-10)).any():
                                continue
                            st.co.require_feasible(trial)
                            assert abs(float(a.tv(x,trial))-mass)<1e-10
                            samples.append((name+magnitude,trial))
                    # Compare continuations with the receiving actor's own hidden state.
                    for cont,actor,state in [('E',actors[1],hn),('W',actors[0],hw)]:
                        live=State(st.g.slice(torch.zeros(len(samples),dtype=torch.long)))
                        z=torch.cat([v for k,v in samples])
                        h=state.repeat(len(samples),1,1)
                        bound=actor.bind_graph(live.g,live.top)
                        for k in range(t+1,15):
                            ob,_=live.observe(z)
                            z,h=step(bound,live,ob,h,z)
                        rr=live.stats(live.solve(z))
                        old=raw['outputs']['nominal']['w1'+str(s)][j]
                        for ix,(name,_) in enumerate(samples):
                            records.append(dict(index=index,seed=s,time=t+1,dir_mass=name,continue_with=cont,
                              moves=moves, gap=100*(float(rr['obj'][ix])/old['obj']-1),room=float(rr['room'][ix])))
                    x=y
    return records


if __name__=='__main__':
    with track_gga_calls() as count:
        data=run()
    write_result(Path('control/tail_actions.json'),dict(data=data,calls=count.to_dict()))
