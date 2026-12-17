"""Descriptive timing check on the same frozen trajectories. No additional rollout."""
from p2_x14_stats import RUN, STEM, PANELS, SIDES, read, sha, np, csv

def examine():
    output=[]
    for seed in (0,1):
        key=f"state{seed}"
        meta=read(RUN/"release"/(key+".json"))
        path=RUN/"release"/(key+".npz")
        assert sha(path)==meta["compact"]
        with np.load(path) as z:
            for part in PANELS:
                for size in (("id_24","ood_42") if part=="legacy" else (part,)):
                    for side in SIDES:
                        tag=f"{size}_{side}"
                        fields=meta["fields"][tag]
                        pick=lambda v:z[tag+"/"+v]
                        m,a,pred,move,planned,peak=[pick(k) for k in ("margin","alpha","pred","moves","planned","peak")]
                        for j in range(m.shape[1]):
                            graph=fields["events"][j]["graph_idx"] if side=="event" else j
                            before=m[:-1,j]>=0
                            lost=before&(m[1:,j]<0)
                            failed=np.flatnonzero(lost)
                            out=dict(panel=part,batch=size,side=side,seed=seed,index=j,graph=fields["history"][graph],
                                n_exit=len(failed),start_alpha=a[0,j],mean=a[:,j].mean(),sd=a[:,j].std(),
                                start_D=z[size+"_D/alpha"][0,graph],start_N=z[size+"_N/alpha"][0,graph],
                                final=m[-1,j],first_loss=0)
                            if len(failed):
                                t=failed[0]
                                out.update(first_loss=t+1,prior_margin=m[t,j],post_margin=m[t+1,j],pred=pred[t,j],
                                           on_exit=a[t,j],planned=planned[t,j],executed=move[t,j],peak=peak[t,j])
                                if t and before[t-1]:
                                    out.update(before=a[t-1,j],before_plan=planned[t-1,j],before_move=move[t-1,j])
                                if t+1<len(a):
                                    out.update(after=a[t+1,j],after_move=move[t+1,j],after_plan=planned[t+1,j],
                                               returns=int(m[t+2,j]>=0))
                            output.append(out)
    assert len(output)==894
    return output


if __name__=="__main__":
    import sys
    out=examine()
    directory=RUN/(sys.argv[1] if len(sys.argv)>1 else "report")
    directory.mkdir(exist_ok=True)
    with (directory/(STEM+"_TIMING.csv")).open("w",encoding="utf8",newline="") as stream:
        w=csv.DictWriter(stream,fieldnames=dict.fromkeys(k for v in out for k in v),lineterminator="\n")
        w.writeheader()
        w.writerows(out)
