"""Fourth topology-disjoint validation of the frozen E12 policies."""
import sys
import json
from pathlib import Path
import freeze_pressure_alignment as p

if __name__ == "__main__":
    p.torch.set_num_threads(1)
    p.f.enable_strict_determinism(0)
    p.DEST = Path("next")
    p.SPECS = {k: (*v[:3], v[3]+30000) for k,v in p.f.SPECS.items()}
    p.freeze(sys.argv[1])
    if sys.argv[1] == "seal":
        keys = set()
        for folder in ("independent","confirm","final","next"):
            for data in json.loads(Path(folder,"seal.json").read_text()).values():
                keys.update(data["keys"])
        assert len(keys) == 320
        print("320 distinct evaluation topologies")
