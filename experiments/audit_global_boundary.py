"""Replay E12 wide failures, intervening only on the GRU broadcast at fixed states."""
from pathlib import Path
import json
import sys

import torch
import evaluate_condition as ev
from train_global_service import model, u
from src.genfp_global_service import service_features

a, e = u.a, u.e
ROOT = Path('e12')
OUT = Path('diag')


def choose(mask, new, old):
    return torch.where(mask.reshape(len(mask), *([1]*(new.ndim-1))), new, old)


def net(m, g):
    return m.global_service.net(g.to(m.readout.weight))


def intervene(m, call, value):
    hook = m.global_service.register_forward_hook(lambda mod, args, y: value)
    try:
        return call()
    finally:
        hook.remove()


def physical(g, chart, x):
    chart.require_feasible(x)
    sol = u.solve_hazen_williams(chart.to_native(x), g)
    users = g.node_mask & ~g.effective_res_mask()
    headroom = (sol['H'].amin(1)-g.effective_h_min()).masked_fill(~users, torch.inf)
    return headroom, sol['mean_diss_kw']


def summarize_state(g, top, sol):
    low = g.effective_h_min().masked_fill(~top.free, torch.inf).amin(1)
    scale = (g.effective_res_heads().masked_fill(~top.fixed,-torch.inf).amax(1)-low).abs().clamp_min(1e-6)
    margins = (sol['H'].amin(1)-g.effective_h_min())/scale[:, None]
    return service_features(margins,top.free), scale


def check_step(depth, expected):
    torch.testing.assert_close((-depth).relu(), expected, rtol=1e-8, atol=1e-8)


@torch.no_grad()
def replay(m, batch, rows, pair):
    old,g,x0,start,_ = batch
    top = a.prepare_topology(g)
    co = a.ADAPTER.coordinates(g)
    policy = m.bind_graph(g,top)
    h = a.prefix(m,old,x0,start,co,top)
    x = start
    seq = start.new_tensor([r['path'] for r in rows])
    first = torch.tensor([r['first_service'] or 16 for r in rows])
    # t indexes the input material, and action t+1 can be the first breach.
    cuts = torch.tensor([next((t for t in range(k,15) if r['path'][t+1]>e.TOL),-1)
                         for k,r in zip(first.tolist(),rows)])
    # For stable controls retain the first recovered state. No-first entries are excluded.
    idx = torch.where(cuts>=0,cuts,first.clamp_max(14))
    saved = {}
    history = []
    for t in range(15):
        sol = []
        obs = a.fields(g,co,top,x,sink=sol.append)
        z, scale = summarize_state(g,top,sol[0])
        torch.testing.assert_close(z,service_features(obs.service_margin,top.free))
        low = obs.service_margin.masked_fill(~top.free,torch.inf).amin(1)
        room = low*scale
        check_step(room,seq[:,t])
        act, hn = policy(obs,top,h,co,x,start)
        y = a.propose(x,act,co)
        history.append(dict(g=z,c=net(m,z),room=room))
        for name,v in dict(x=x,h=h,y=y,z=z,low=low,room=room,scale=scale,act=act).items():
            saved[name] = choose(idx==t,v,saved.get(name,v))
        x,h = y,hn
    torch.testing.assert_close(x, start.new_tensor([r['final'] for r in rows]),rtol=1e-9,atol=1e-10)
    recs = [dict(pair_ok=p['ok'],ok=r['ok'],first=r['first_service'],cut=int(cut),
                 relost=r['relost'],final_gap=r['final_gap'],actual_path=r['path'])
            for r,p,cut in zip(rows,pair,cuts)]
    if not (first<15).any():
        return recs
    ids = torch.arange(len(x))
    before = (first-1).clamp_max(14)
    prior = {k:torch.stack([r[k] for r in history])[before,ids] for k in history[0]}
    x,h = saved['x'],saved['h']
    sol=[]
    obs=a.fields(g,co,top,x,sink=sol.append)
    base=sol[0]['H'].amin(1)-g.effective_h_min()
    call=lambda:policy(obs,top,h,co,x,start)
    loose,_=summarize_state(old,top,sol[0])
    z=saved['z']
    tight=prior['g']
    critical=z.clone()
    critical[:,1]=tight[:,1]
    on_zero=z.clone()
    on_zero[:,1]=0.
    ctx=dict(actual=net(m,z),hold=prior['c'],critical=net(m,critical),loose=net(m,loose),
             off=torch.zeros_like(prior['c']),zero_ref=net(m,on_zero))
    act={k:intervene(m,call,c)[0] for k,c in ctx.items()}
    torch.testing.assert_close(act['actual'],saved['act'],atol=1e-10,rtol=1e-9)
    ys={k:a.propose(x,v,co) for k,v in act.items()}
    y=ys['actual']
    torch.testing.assert_close(y,saved['y'])
    ys['half']=x+.5*(y-x)
    ys['tiny']=x+.001*(y-x)
    mass=torch.minimum(a.tv(x,y),a.tv(x,ys['hold']))
    for k in ('actual','hold'):
        ys[k+'_equal']=x+(ys[k]-x)*(mass/a.tv(x,ys[k]).clamp_min(1e-30))[:,None]
        torch.testing.assert_close(a.tv(x,ys[k+'_equal']),mass)
    states={k:physical(g,co,v) for k,v in ys.items()}
    check_step(states['actual'][0].amin(1),seq[ids,idx+1])
    vulnerable=states['actual'][0].argmin(1)
    # Hold the last deficient context after recovery, for successes as well as failures.
    def finish(from_cut, once):
        x=start
        h=a.prefix(m,old,x0,start,co,top)
        for t in range(15):
            cur=a.fields(g,co,top,x)
            active=(cuts==t) if from_cut else (first<=t)
            if not once and from_cut:
                active=(cuts>=0)&(cuts<=t)
            v=choose(active,prior['c'],m.global_service(cur.service_margin,top.free))
            move,h=intervene(m,lambda:policy(cur,top,h,co,x,start),v)
            x=a.propose(x,move,co)
            if from_cut:
                torch.testing.assert_close(x[cuts==t],ys['hold'][cuts==t],rtol=1e-9,atol=1e-10)
        return physical(g,co,x)
    ends=dict(pulse=finish(True,True),hold_to_end=finish(True,False),from_first=finish(False,False))
    for i,r in enumerate(recs):
        if first[i]>=15:
            continue
        t=int(idx[i])
        n=int(vulnerable[i])
        contrast=(ctx['loose'][i]-ctx['hold'][i]).double()
        delta=(ctx['actual'][i]-ctx['hold'][i]).double()
        r.update(room=float(saved['room'][i]),low=float(saved['low'][i]),scale=float(scale[i]),
                 prior_room=float(prior['room'][i]),target=n,base_target=float(base[i,n]),
                 base_power=float(sol[0]['mean_diss_kw'][i]),loose_g=loose[i].tolist(),
                 context={k:c[i].tolist() for k,c in ctx.items()},
                 toward_loose=float((delta@contrast)/contrast.square().sum().clamp_min(1e-24)),
                 dc=float(delta.norm()),dist_loose=float((delta-contrast).norm()),
                 history=[{k:v[i].tolist() for k,v in item.items()} for item in history[:t+1]],
                 step={},end={})
        for k,(head,power) in states.items():
            low=float(head[i].min())
            r['step'][k]=dict(room=low,ok=low>=-e.TOL,power=float(power[i]),
                              target_change=float(head[i,n]-base[i,n]),move=float(a.tv(x,ys[k])[i]))
        for k,(head,power) in ends.items():
            r['end'][k]=dict(ok=bool(head[i].min()>=-e.TOL),room=float(head[i].min()),power=float(power[i]))
        assert r['step']['actual']['ok']==(int(cuts[i])<0)
    return recs


def run(shards):
    manifest=ROOT/'GENFP_GLOBAL_SERVICE_2026-12-12.json'
    assert e.digest(manifest)=='ca4e35983aad6f6b4dff0239b124fc40911378df7e9802a0b3fa2b1f81c70088'
    ref=e.read(manifest)
    models=[]
    for s in (0,1):
        m=model('global',s,0)
        m.load_state_dict(torch.load(ROOT/f'out/global{s}/e12.pt',weights_only=True))
        assert a.sha256_tensors(m.state_dict())==ref['weights'][f'global{s}']
        models.append(m)
    for i in shards:
        src=ROOT/f'eval/{i}.json'
        assert ref['files'][str(i)]==e.digest(src)
        raw=e.read(src)
        panel=Path(ev.PANELS[i//20])
        assert e.digest(panel/'seal.json')==raw['seal']
        split,head,j=e.JOBS[i%20]
        keys=e.read(panel/'seal.json')[split]['keys']
        batch=e.inputs(split,head,j,True,folder=panel)['wide']
        rows=raw['outputs']['wide']
        events=[]
        for s,m in enumerate(models):
            records=replay(m,batch,rows[f'global{s}'],rows[f'pair{s}'])
            for n,r in enumerate(records):
                r.update(panel=str(panel),key=keys[j+n],head=head,size=split,seed=s,shard=i,index=n)
                events.append(r)
        (OUT/f'{i}.json').write_text(json.dumps(events,allow_nan=False))
        print('checked',i,flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    a.enable_strict_determinism(0)
    run(list(map(int,sys.argv[1:])))
