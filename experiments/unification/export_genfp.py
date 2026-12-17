"""One-time conversion of the two certified U10 components into standalone checkpoints."""
import argparse
import json
from pathlib import Path

import torch

from src.determinism import sha256_file
from src.genfp import GenFP

ROOT = Path(__file__).resolve().parents[2]
BASE = "bd01c45c09b8148a1b2008d851f404d763ee420334e9f72d7e5d12170f3d8ea5"
HEAD = "ce967f2a9af03bfd269d679ccf696f87d021b5e530ab356581d38c339b8d1b74"


def checked(path, expected):
    if sha256_file(path) != expected:
        raise ValueError(f"Archived digest mismatch: {path}")
    return path


def export(archive, out):
    u3 = archive/"genfp_common_20261216"
    fit = archive/"genfp_fields_20261216/fit"
    prior = json.loads(checked(u3/"checks.json",BASE).read_bytes())["proof"]
    head = json.loads(checked(fit/"seal.json",HEAD).read_bytes())["models"]
    out.mkdir(parents=True,exist_ok=True)
    report = {}
    for seed in (0,1):
        name, mode = f"local{seed}.pt", f"shared{seed}"
        base = torch.load(checked(u3/name,prior[name]),map_location="cpu",weights_only=True)
        extra = torch.load(checked(fit/mode/"end.pt",head[mode]),map_location="cpu",weights_only=True)
        state = {k.replace("drive.net.","drive.prior.net."):v for k,v in base.items()}
        state.update({"drive.residual."+k:v for k,v in extra.items()})
        net = GenFP()
        net.load_state_dict(state,strict=True)
        packet = net.checkpoint(seed=seed,sources={"U3":prior[name],"U10":head[mode]})
        path = out/f"genfp_shared_seed{seed}.pt"
        if path.exists():
            existing = torch.load(path,map_location="cpu",weights_only=True)
            if existing["fingerprint"] != packet["fingerprint"]:
                raise FileExistsError(f"Refusing to replace a different release: {path}")
        else:
            with path.open("xb") as f:
                torch.save(packet, f)
        restored = GenFP.from_checkpoint(path,expected_seed=seed)
        for k,v in restored.state_dict().items():
            torch.testing.assert_close(v,state[k],atol=0.,rtol=0.)
        count = sum(p.numel() for p in restored.parameters())
        if count != 25800:
            raise ValueError("Unexpected parameter count")
        report[path.name] = dict(sha256=sha256_file(path),parameters=count,
                                 tensors=len(state),fingerprint=packet["fingerprint"],**packet["meta"])
        print(path.name,count,packet["fingerprint"])
    manifest = dict(parents={"U3":BASE,"U10":HEAD},models=report)
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive",type=Path,default=ROOT/"archive")
    parser.add_argument("--out",type=Path,default=ROOT/"archive/genfp_release_20261216/models")
    args = parser.parse_args()
    export(args.archive,args.out)
