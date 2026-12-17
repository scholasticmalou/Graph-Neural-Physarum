"""Seal an additional topology-disjoint evaluation panel before scoring the four arms."""
import json
from pathlib import Path
import sys

import freeze_pressure_alignment as p


if __name__ == '__main__':
    p.torch.set_num_threads(1)
    p.f.enable_strict_determinism(0)
    p.DEST = Path('holdout')
    p.SPECS = {k: (*v[:3], v[3]+40000) for k,v in p.f.SPECS.items()}
    p.freeze(sys.argv[1])
    if sys.argv[1] == 'seal':
        keys = set()
        for folder in ('independent', 'confirm', 'final', 'next', 'holdout'):
            for spec in json.loads(Path(folder,'seal.json').read_text()).values():
                keys.update(spec['keys'])
        assert len(keys) == 400
        print('400 distinct evaluation topologies')
