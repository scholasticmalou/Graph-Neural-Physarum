"""U4: stop only the derivative of observations, preserving recurrent and settlement credit."""
from pathlib import Path
import sys
from unittest.mock import patch

import u3_run as run
import src.genfp.aligned as policy


if __name__=='__main__':
    features=policy.features
    pin=run.signature()
    pin[Path(__file__).name]=run.lp.sha(__file__)
    with patch.object(policy,'features',lambda f,b:features(f,b).detach()), \
         patch.object(run,'signature',lambda:pin):
        run.main(sys.argv)
