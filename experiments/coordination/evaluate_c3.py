"""C3 terminal evaluation with held-state and closed-loop interventions."""
from pathlib import Path
import csv
import json
import time

import numpy as np
import torch

from .policy_c3 import ARMS, CONTROLS, STEPS, Wireless, Coordinator, trajectory, mv
from .prepare_c3 import DATA, digest
from .decision_audit import TARGET, C
from .train_c3 import dataset, RUNS, EPOCHS

OUT = Path("evaluation")
TOL = TARGET-1e-8


def models():
    snapshots, ids = {}, {}
    for seed in (0, 1):
        for arm in ARMS:
            run = RUNS/f"{arm}_{seed}"
            info = json.loads((run/"history.json").read_text())
            ck = run/"last.pt"
            assert info["sha"] == digest(ck)
            state = torch.load(ck, weights_only=True, map_location="cpu")
            c = info["config"]
            assert c == state["config"] and c["manifest"] == digest(DATA/"manifest.json")
            assert len(info["rows"]) == EPOCHS and c["arm"] == arm and c["seed"] == seed
            assert sum(row["updates"] for row in info["rows"]) == 504
            assert all(digest(Path(__file__).with_name(p)) == f for p, f in c["code"].items())
            ids.setdefault(seed, (c["init"], c["order"]))
            assert ids[seed] == (c["init"], c["order"])
            net = Coordinator().double()
            net.load_state_dict(state["model"])
            snapshots[arm, seed] = net.cuda().eval()
    return snapshots


def save(name, rows):
    with (OUT/name).open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def replay(h, powers, rates):
    # Recompute every realized rate via a separate NumPy implementation.
    direct = np.diagonal(h, axis1=1, axis2=2)
    interference = h.copy()
    i = np.arange(C*2)
    interference[:, i, i] = 0
    exact = np.log2(1+powers*direct[:, None]/(1+powers@interference.transpose(0, 2, 1)))
    err = float(np.max(abs(rates-exact)))
    assert err < 1e-9
    assert powers.min() >= -1e-10 and powers.max() <= 1+1e-10
    assert abs(np.diff(powers, axis=1)).sum(2).max() <= 10+1e-8
    return err


def metrics(rates, powers, proposals):
    ok = rates[:, :, :C].min(2) >= TOL
    deficit = np.maximum(TARGET-rates[:, :, :C], 0.)
    v = rates.mean(2)
    shifts = abs(np.diff(powers, axis=1))
    missing = (shifts*(proposals == 0)).sum(2)
    first = np.where(ok.any(1), ok.argmax(1), STEPS+1)
    keep = ok[:, -1] & ~(ok[:, :-1] & ~ok[:, 1:]).any(1)
    best = np.where(ok, v, -np.inf).max(1)
    best[~ok.any(1)] = np.nan
    return dict(initial_ok=ok[:, 0], reached1=ok[:, 1], reached7=ok[:, 7], last=ok[:, -1],
                ever=ok.any(1), first=first, kept=keep, initial=v[:, 0], rate=v[:, -1], best=best,
                gain=100*(v[:, -1]/v[:, 0]-1), loss1=deficit[:, 1].mean(1),
                loss=deficit[:, -1].mean(1), worst=deficit[:, -1].max(1),
                bad=(rates[:, -1, :C] < TOL).sum(1), area=deficit[:, 1:].mean(2).sum(1),
                move=shifts.sum((1, 2)), missed1=missing[:, 0], missed=missing.sum(1),
                feasible_steps=ok[:, 1:].sum(1))


def diagnostics(h, x, arm, net, original):
    """Apply switches to the same original state and previous GRU memory at each step."""
    scene, memory = Wireless(h), None
    book = []
    for step in range(STEPS):
        obs = scene.observe(x)
        p, m_next, d = scene.decision(x, obs, arm, net, memory)
        torch.testing.assert_close(p, original[:, step+1], rtol=0., atol=1e-11)
        # A comparison of the price at exactly the same state, not two trajectories.
        alt = scene.decision(x, obs, arm, net, memory, swap=True)[0]
        z = mv(scene.k, d)
        tight = ((obs[2] <= 1e-10) & (z < -1e-8)).any(1)
        before_ok = obs[1][:, :C].amin(1) >= TOL
        out = [(p-alt).abs().sum(1), (p-x).abs().sum(1),
               before_ok*1., (before_ok & tight)*1., obs[1].mean(1)]
        for candidate in (p, alt):
            rates = scene.observe(candidate)[1]
            out.extend([(rates[:, :C].amin(1) >= TOL)*1., rates.mean(1),
                        (TARGET-rates[:, :C]).relu().mean(1)])
        book.append(torch.stack(out, -1))
        x, memory = p, m_next
    return torch.stack(book, 1).cpu().numpy()


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    policies = models()
    OUT.mkdir(exist_ok=False)
    gains, idx, x = dataset("test", "cuda")
    h = gains[idx]
    with np.load(DATA/"test.npz") as data:
        labels = [dict(draw=int(i), stage="ABC"[j], possible=int(data["feasible"][i]))
                  for i, j in zip(data["ids"], data["stage"])]
    rows, bill, replay_rows = [], [], []
    h_cpu = h.cpu().numpy()
    for (arm, seed), net in list(policies.items()) + [((a,-1), None) for a in CONTROLS]:
        variants = ["orig"]
        if net is not None:
            variants.append("swap")
            if arm.endswith("write"):
                variants.append("mute")
        for variant in variants:
            opts = dict(trace=True, swap=variant == "swap", mute=variant == "mute")
            name = f"{arm}_{seed}_{variant}"
            for _ in range(2):
                trajectory(h, x, arm, net, **opts)
            torch.cuda.synchronize()
            times = []
            for _ in range(5):
                t0 = time.perf_counter()
                rates, positions, proposals = trajectory(h, x, arm, net, **opts)
                torch.cuda.synchronize()
                times.append(time.perf_counter()-t0)
            if arm == "stay":
                assert torch.equal(positions[:, 0], positions[:, -1])
            history = [t.cpu().numpy() for t in (rates, positions, proposals)]
            err = replay(h_cpu, history[1], history[0])
            item = dict(arm=arm, seed=seed, variant=variant)
            bill.append(dict(**item, ms_batch=1000*np.median(times), n=len(x), maxerr=err))
            fields = metrics(*history)
            for j, label in enumerate(labels):
                rows.append(dict(**item, **label, **{k:float(a[j]) for k,a in fields.items()}))
            np.savez_compressed(OUT/(name+".npz"), power=history[1])
            if net is not None and variant == "orig":
                audit = diagnostics(h, x, arm, net, positions)
                columns = ("price_move", "move", "ok", "blocked", "start_rate", "actual_ok",
                           "actual_rate", "actual_loss", "swap_ok", "swap_rate", "swap_loss")
                for j, label in enumerate(labels):
                    for t in range(STEPS):
                        replay_rows.append(dict(**item, **label, t=t, **dict(zip(columns,audit[j,t]))))
            print(name, "last", int(fields["last"].sum()),
                  "all three panels", "maxerr", err, flush=True)
    save("scores.csv", rows)
    save("costs.csv", bill)
    save("replay.csv", replay_rows)
    (OUT/"complete.json").write_text(json.dumps(dict(rows=len(rows), held=len(replay_rows),
                                                       device=torch.cuda.get_device_name(),
                                                       sha=digest(Path(__file__)))))


if __name__ == "__main__":
    main()
