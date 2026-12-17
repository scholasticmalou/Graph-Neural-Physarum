"""Causal Sec-y interventions. No next-state truth or archived decisions enter act()."""
from collections import Counter
import json
from types import SimpleNamespace
import sys

from locked import (DEST,P,PC,Path,lock,setup,a,c,e,digest,dump,load,params,sec,
                    topology_keys,track_gga_calls,solve_hazen_williams,
                    torch,np,perf_counter,get_context)

ARMS = ("plain0","plainA","plainB","sec0","secA","secB","secC")
DIR = DEST/"runs"
TOL = 1.e-4
# Choice indices: hold, full proposal, half, quarter, neural revisit.
HOLD,FULL,HALF,QUARTER,REVISIT = range(5)


def screen(g,co,top,x,y,H,Q):
    mat,rhs,B,secant,u,move=sec.assembly(g,top,co,x,y,Q)
    dp=torch.linalg.solve(mat,rhs).squeeze(-1)
    room=(H+dp).amin(1)-g.effective_h_min()
    margin=room.masked_fill(~top.free,torch.inf).amin(1)
    return margin,(dp,B,secant,u,move)


def revisit(m,hidden,act,x,y,state,g,co,top,cache):
    # Reuse the very same secant solve that triggered the alarm.
    H,q,margin,drop=state
    dp,B,slope,u,move=cache
    dh=(B@dp[...,None]).squeeze(-1)
    dq=u+slope*dh
    missing=(-margin).relu()
    change=missing-(-margin-dp/sec.raw_scale(g,top)).relu()
    edge=top.edge_mask
    paths=sec.paired_routes([missing,change.relu(),(-change).relu()],q,H,top)
    present=(q*drop).sum((1,2)).clamp_min(1.e-16)
    expected=((q+dq)*(drop+dh)).sum((1,2))
    cost=sec.bound((expected-present)/present)[:,None].expand_as(x)
    def aligned(d,v):
        scale=v.abs().sum(2,keepdim=True)/edge.sum(1)[:,None,None]
        return sec.bound(q.sign()*d/scale.clamp_min(1.e-14)).mean(1)
    box=(y-co.lower)/(co.upper-co.lower).clamp_min(1.e-15)
    extra=torch.stack((cost,aligned(dq,q),aligned(dh,drop),sec.bound(move),box),2)
    endpoints=torch.stack((*sec.endpoint_slots(margin,q,top),act/3.),2)
    slots=torch.cat((endpoints,paths,extra),2).masked_fill(~edge[...,None],0.)
    v=m.head(torch.cat((hidden,slots.to(hidden)),2)).squeeze(-1)
    score=(act+sec.correction(v,act)).masked_fill(~edge,0.)
    return a.propose(x,score,co),slots


def part(g,idx):
    sub=g.slice(idx)
    return sub,a.ADAPTER.coordinates(sub),a.prepare_topology(sub)


def act(rule,m,g,co,top,x,y,action,h,state,eligible,ledger):
    chosen=y.clone()
    choice=torch.full((len(x),),FULL,dtype=torch.int8)
    # Columns are the full move, half, quarter and second head pass. NaN = not attempted.
    pred=x.new_full((len(x),4),torch.nan)
    second=y.clone()
    if rule=="0" or not eligible.any():
        return chosen,choice,pred,second

    def test(idx,candidate,col,sub):
        tic=perf_counter()
        v,cache=screen(*sub,x[idx],candidate,state[0][idx],state[1][idx])
        elapsed=perf_counter()-tic
        ledger[f"linear_sec_{col}"]+=elapsed
        ledger[f"batch_{col}"]+=1
        ledger[f"graphs_{col}"]+=len(idx)
        ledger[f"systems_{col}"]+=len(idx)*state[1].shape[1]
        pred[idx,col]=v
        if not torch.isfinite(v).all():
            raise FloatingPointError("invalid secant screen")
        return v>=-TOL,cache

    eligible=eligible.nonzero().flatten()
    sub=(g,co,top) if len(eligible)==len(x) else part(g,eligible)
    ok,cache=test(eligible,y[eligible],0,sub)
    warning=eligible[~ok]
    if not len(warning):
        return chosen,choice,pred,second
    chosen[warning]=x[warning]
    choice[warning]=HOLD
    if rule=="B":
        for col,alpha in ((1,.5),(2,.25)):
            if not len(warning):
                break
            candidate=x[warning]+alpha*(y[warning]-x[warning])
            good,_=test(warning,candidate,col,part(g,warning))
            chosen[warning[good]]=candidate[good]
            choice[warning[good]]=col+1
            warning=warning[~good]
    elif rule=="C":
        assert m.mode=="sec"
        tic=perf_counter()
        sub=part(g,warning)
        values=tuple(v[warning] for v in state)
        saved=tuple(v[~ok] for v in cache)
        candidate,_=revisit(m,h[warning],action[warning],x[warning],y[warning],values,*sub,saved)
        ledger["revisit_seconds"]+=perf_counter()-tic
        ledger["revisit_graphs"]+=len(warning)
        second[warning]=candidate
        good,_=test(warning,candidate,3,sub)
        chosen[warning[good]]=candidate[good]
        choice[warning[good]]=REVISIT
    else:
        assert rule=="A"
    return chosen,choice,pred,second


def record(sol,g,top):
    room=sol["H"].amin(1)-g.effective_h_min()
    return room.masked_fill(~top.free,0.),sol["mean_diss_kw"]


@torch.no_grad()
def simulate(m,case,rule,check=False):
    old,g,x0,x,_=case
    co=a.ADAPTER.coordinates(g)
    top=a.prepare_topology(g)
    policy=m.bind_graph(g,top)
    ledger=Counter()
    with track_gga_calls() as history:
        tic=perf_counter()
        h=None if old is None else a.prefix(m,old,x0,x,co,top)
        ledger["prefix_seconds"]=perf_counter()-tic
    initial=x
    trace=[x]
    obsrows,offered,selected,predicted,repeat=[],[],[],[],[]
    hooks=[]
    hook=m.body.memory.register_forward_hook(lambda *args:hooks.append(1))
    with track_gga_calls() as calls:
        for t in range(15):
            start=perf_counter()
            sink=[]
            obs=a.fields(g,co,top,x,sink=sink.append)
            sol,=sink
            room,power=record(sol,g,top)
            obsrows.append((room,power))
            state=(*obs.service_state,obs.hydraulic_pair[1])
            score,h=policy(obs,top,h,co,x,initial)
            y=a.propose(x,score,co)
            after=perf_counter()
            eligible=room.amin(-1)>=-TOL
            new,choice,pred,again=act(rule,m,g,co,top,x,y,score,h,state,eligible,ledger)
            stop=perf_counter()
            ledger["original_seconds"]+=after-start
            ledger["guard_seconds"]+=stop-after
            if check and t==0 and m.mode=="sec":
                _,cache=screen(g,co,top,x,y,*state[:2])
                candidate,slots=revisit(m,h,score,x,y,state,g,co,top,cache)
                expected=sec.read_slots("sec",obs,top,g,co,x,score)
                torch.testing.assert_close(slots,expected,rtol=1.e-11,atol=1.e-11)
                v=m.head(torch.cat([h,expected],2)).squeeze(-1)
                y2=a.propose(x,score+sec.correction(v,score),co)
                torch.testing.assert_close(candidate,y2,rtol=1.e-11,atol=1.e-11)
            co.require_feasible(new)
            offered.append(y)
            selected.append(choice)
            predicted.append(pred)
            repeat.append(again)
            trace.append(new)
            x=new
    hook.remove()
    assert len(hooks)==calls.nominal_calls==15
    assert calls.other_calls==15*int(policy.reads_load_probe) and calls.n1_calls==0
    assert history.nominal_calls==(0 if old is None else 5)
    with track_gga_calls() as end:
        tic=perf_counter()
        last=solve_hazen_williams(co.to_native(x),g)
        obsrows.append(record(last,g,top))
        ledger["terminal_seconds"]=perf_counter()-tic
    assert end.total_calls==1
    for label,counter in (("run",calls),("prefix",history),("terminal",end)):
        for k,v in counter.to_dict().items():
            ledger[label+"_"+k]+=int(v)
        ledger[label+"_native_sec_systems"]+=int(m.mode=="sec" and label!="terminal")*counter.nominal_calls*len(x)*state[1].shape[1]
    room,power=map(torch.stack,zip(*obsrows))
    packet=dict(x=torch.stack(trace),room=room,power=power,choice=torch.stack(selected),
                offer=torch.stack(offered),pred=torch.stack(predicted),second=torch.stack(repeat),target=top.free)
    for k,v in packet.items():
        assert k=="pred" or torch.isfinite(v).all()
    return {k:v.numpy() for k,v in packet.items()},dict(ledger)

def validate(pac,old,mode,rule,ref):
    x,power,y,room,choice,pred,again=[pac[k] for k in ("x","power","offer","room","choice","pred","second")]
    assert np.array_equal(old["target"],pac["target"])
    assert np.max(abs(x.sum(-1)-1))<1.e-10
    eligible=room[:-1].min(-1)>=-TOL
    stage=np.isfinite(pred)
    assert np.array_equal(stage[...,0],eligible & (rule!="0"))
    warn=stage[...,0] & (pred[...,0]<-TOL)
    assert np.array_equal(stage[...,1],warn & (rule=="B"))
    assert np.array_equal(stage[...,2],(pred[...,1]<-TOL) & stage[...,1])
    assert np.array_equal(stage[...,3],warn & (rule=="C"))
    expected=np.where(warn,HOLD,FULL)
    for j in range(1,4):
        expected[stage[...,j] & (pred[...,j]>=-TOL)]=j+1
    assert np.array_equal(choice,expected)
    moves=[x[:-1],y,.5*(x[:-1]+y),.75*x[:-1]+.25*y,again]
    for code,q in enumerate(moves):
        np.testing.assert_allclose(x[1:][choice==code],q[choice==code],rtol=0,atol=1.e-14)
    before=~np.vstack((np.zeros(len(warn[0]),bool),np.maximum.accumulate(warn,0)[:-1]))
    np.testing.assert_allclose(x[:-1][before],old["x"][before],atol=1.e-9,rtol=0)
    np.testing.assert_allclose(y[before],old["actual"][before],atol=1.e-9,rtol=0)
    refroom=np.concatenate([old["start_room"][None],old["actual_room"]])
    refpower=np.vstack([old["start_kw"],old["actual_kw"]])
    pre=np.concatenate([before,(~warn.any(0))[None]])
    np.testing.assert_allclose(room[pre],refroom[pre],rtol=0,atol=1.e-7)
    np.testing.assert_allclose(power[pre],refpower[pre],rtol=1.e-9,atol=1.e-7)
    if mode=="sec" and rule!="0":
        compare=before & eligible
        np.testing.assert_allclose(pred[...,0][compare],ref[compare],rtol=0,atol=1.e-7)
        assert np.array_equal(warn[compare],ref[compare]<-TOL)
    if rule=="0":
        assert np.array_equal(x[1:],old["actual"])


def record_job(job):
    i,task,sd,arm=job
    file=DIR/f"{i}_{task}_{sd}_{arm}.npz"
    if file.exists():
        with np.load(file) as saved:
            assert str(saved["stamp"])==fingerprint
        return file.name
    mode,rule=arm[:-1],arm[-1]
    m=models[mode,sd]
    hdr=P/"eval"/f"{i}.json"
    assert digest(hdr)==index[str(i)]
    meta=e.read(hdr)
    assert digest(Path("prev/eval")/hdr.name)==c.INDEX["delivery"]["files"][str(i)]
    case=c.inputs(i)[task]
    assert list(topology_keys(case[1]))==meta["keys"]
    pkt,ledger=simulate(m,case,rule)
    assert params(m)==weights[mode,sd]
    rec,=[v for v in meta["rows"] if (v["task"],v["arm"],v["seed"])==(task,mode,sd)]
    source=P/"eval"/rec["file"]
    assert digest(source)==rec["sha"]
    file0=PC/"replay"/f"{i}_{task}_{sd}.npz"
    assert digest(file0)==refhash[file0.name]
    with np.load(source) as old,np.load(file0) as reference:
        validate(pkt,old,mode,rule,reference["post"])
    tmp=file.with_suffix(".work.npz")
    np.savez_compressed(tmp,stamp=fingerprint,ledger=json.dumps(ledger),**pkt)
    tmp.replace(file)
    return file.name


def gates():
    # The control flow must accept half, quarter, hold, and the full proposal
    # on different rows of one batch, never calling the emergency head twice.
    global part,screen,revisit
    p0,s0,r0=part,screen,revisit
    try:
        g=SimpleNamespace()
        testx=torch.tensor([[.5,.5]]*5,dtype=torch.double)
        y=torch.tensor([[.75,.25]]*5,dtype=torch.double)
        valid=torch.tensor([True,True,True,True,False])
        vals=torch.arange(5)[:,None,None].double()
        state=(vals,)*4
        def fake(g,co,top,x,y,H,Q):
            level=torch.tensor([1.,.13,.07,0.,0.],dtype=x.dtype)[H[:,0,0].long()]
            return level-(y[:,0]-.5),(x,)
        part=lambda *args:(g,g,g)
        screen=fake
        revisit=lambda m,h,action,x,y,state,*args:(x+.25*(y-x),None)
        for rule,codes in (("A",[1,0,0,0,1]),("B",[1,2,3,0,1]),("C",[1,4,4,0,1])):
            _,got,_,_=act(rule,SimpleNamespace(mode="sec"),g,g,g,testx,y,y,y,state,valid,Counter())
            assert got.tolist()==codes
    finally:
        part,screen,revisit=p0,s0,r0
    for idx,task in ((0,"wide"),(10,"nominal"),(85,"tight")):
        case=c.inputs(idx)[task]
        for mode in ("plain","sec"):
            m=models[mode,0]
            pkt,_=simulate(m,case,"C" if mode=="sec" else "B",check=True)
            rec,=[r for r in e.read(P/"eval"/f"{idx}.json")["rows"] if
                  (r["task"],r["arm"],r["seed"])==(task,mode,0)]
            with np.load(P/"eval"/rec["file"]) as old,np.load(PC/"replay"/f"{idx}_{task}_0.npz") as ref:
                validate(pkt,old,mode,"C" if mode=="sec" else "B",ref["post"])
    print("GATES PASS",flush=True)


def main(workers):
    global index,refhash,models,weights,fingerprint
    setup()
    stamp=lock(__file__)
    index=e.read(P/"evaluated.json")["files"]
    refhash=e.read(PC/"replayed.json")["replay"]
    models={(mode,sd):load(mode+str(sd),P) for mode in ("sec","plain") for sd in (0,1)}
    weights={k:params(m) for k,m in models.items()}
    fingerprint=json.dumps(stamp,sort_keys=True)
    DIR.mkdir(exist_ok=True)
    gates()
    if not workers:
        return
    jobs=[(i,task,sd,arm) for i in range(100)
          for task in sorted({r["task"] for r in e.read(P/"eval"/f"{i}.json")["rows"]})
          for sd in (0,1) for arm in ARMS]
    assert len(jobs)==2100
    tic=perf_counter()
    with get_context("fork").Pool(workers) as pool:
        files=[]
        for f in pool.imap_unordered(record_job,jobs):
            files.append(f)
            if len(files)%100==0:
                print("CHECK",len(files),round(perf_counter()-tic,1),flush=True)
    assert len(set(files))==2100
    dump(DEST/"runs.json",dict(stamp=stamp,workers=workers,wall=perf_counter()-tic,
                    files={f:digest(DIR/f) for f in sorted(files)}))
    print("VERIFIED",len(files))


if __name__=="__main__":
    main(int(sys.argv[1]))
