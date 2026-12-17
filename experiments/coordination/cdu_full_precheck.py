"""Single-GPU cost check at the original CDU batch size; no retained model."""
import json
import os
from pathlib import Path

import torch
from experiments.coordination import wireless_cdu_preflight as probe

HERE=Path(__file__).resolve().parents[2]/"archive/genfp_cdu_full_20261217"

if __name__=="__main__":
    assert __debug__ and os.environ["CDU_DEVICE"]=="cuda:0"
    assert torch.cuda.device_count()==1
    free,capacity=torch.cuda.mem_get_info()
    info=dict(gpu=os.environ["CUDA_VISIBLE_DEVICES"],name=torch.cuda.get_device_name(),
              free=free,total=capacity,torch=torch.__version__,script=probe.sha(__file__))
    print(info,flush=True)
    assert free>capacity*.95
    HERE.mkdir(exist_ok=True,parents=True)
    probe.OUT=HERE
    try:
        probe.main()
        info["status"]="pass"
    except Exception as e:
        info.update(status=type(e).__name__,message=str(e))
        raise
    finally:
        info.update(peak=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved())
        (HERE/("precheck_"+info["status"]+".json")).write_text(json.dumps(info,indent=2))
        print(info,flush=True)
