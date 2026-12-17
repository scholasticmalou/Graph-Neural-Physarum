"""Third panel with the same sampler; reject overlaps with both earlier panels."""
import sys
from pathlib import Path
import json
import freeze_pressure_alignment as p

if __name__ == "__main__":
    p.torch.set_num_threads(1)
    p.f.enable_strict_determinism(0)
    p.DEST = Path("final")
    p.SPECS = {k: (*v[:3], v[3]+20000) for k, v in p.f.SPECS.items()}
    p.freeze(sys.argv[1])
    if sys.argv[1] == "seal":
        def keys(name):
            return {k for v in json.loads(Path(name, "seal.json").read_text()).values() for k in v["keys"]}
        assert not keys("final") & (keys("confirm") | keys("independent"))
        print("verified 80 disjoint topologies")
