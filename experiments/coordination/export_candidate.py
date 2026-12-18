"""Produce a CPU inference artifact without optimizers, data, or host paths."""
from io import BytesIO
from pathlib import Path
from hashlib import sha256
from zipfile import ZipFile, ZIP_DEFLATED
import json
import torch
from .unified_candidate import ROOT, PATHS, weights, AlignedPolicy

OUT=ROOT/'genfp_v0.1.zip'


def export():
    manifest=json.loads((ROOT/'candidate.json').read_text())
    index={'architecture':'src.genfp.aligned.AlignedPolicy','parameters':5115,'dtype':'float64',
           'code':{},'states':{}}
    with ZipFile(OUT,'w',compression=ZIP_DEFLATED) as archive:
        for item,key in manifest['code'].items():
            data=Path(item).read_bytes()
            assert sha256(data).hexdigest()==key
            archive.writestr(Path(item).as_posix(),data)
            index['code'][Path(item).as_posix()]=key
        for k in PATHS:
            for seed in range(2):
                model,pin=weights(k,seed)
                name=f'{k}_{seed}'
                assert pin==manifest['weights'][name]
                buffer=BytesIO()
                torch.save(model.state_dict(),buffer)
                data=buffer.getvalue()
                filename=f'weights/{name}.pt'
                archive.writestr(filename,data)
                index['states'][filename]={'sha256':sha256(data).hexdigest(),'source':pin['sha256']}
        archive.writestr('manifest.json',json.dumps(index,indent=2))
        archive.writestr('README.txt',(
            'GenFP V0.1. Inference states for this BIOAI phase2 checkout, not a standalone solver.\n'
            'The source snapshot uses existing src.box_softmax and native task adapters.\n'
            'air: wireless; packing/covering: LP; power/function: linear; micro: all micro cases.\n'
            'Run from the checkout, substituting the path of an extracted state.\n'
            'import torch\nfrom src.genfp.aligned import AlignedPolicy\n'
            'net = AlignedPolicy().double().eval()\n'
            'net.load_state_dict(torch.load("weights/packing_0.pt", weights_only=True))\n'
            'Use src.genfp.resource_frames and see results/GENFP_UNIFIED_FIRST_2026-12-18.md.\n'))
    with ZipFile(OUT) as archive:
        assert archive.testzip() is None
        for name,row in index['states'].items():
            data=archive.read(name)
            assert sha256(data).hexdigest()==row['sha256']
            fresh=AlignedPolicy().double()
            fresh.load_state_dict(torch.load(BytesIO(data),map_location='cpu',weights_only=True))
            k,s=Path(name).stem.split('_')
            ref,_=weights(k,int(s))
            for a,b in zip(fresh.parameters(),ref.parameters(),strict=True):
                assert torch.equal(a,b)
    print(len(index['states']),OUT.stat().st_size,sha256(OUT.read_bytes()).hexdigest())


if __name__=='__main__':
    export()
