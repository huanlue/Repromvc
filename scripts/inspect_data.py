import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from configs.default import Config
from repromvc.data import load_mat, MultiViewData


def describe(tag, mv: MultiViewData):
    print(f"[{tag}] n={mv.n} views={mv.n_views} k={mv.n_clusters}")
    for i, x in enumerate(mv.views):
        print(f"  view{i+1}: shape={x.shape} dtype={x.dtype} "
              f"nan={int(np.isnan(x).sum())} "
              f"min={x.min():.4g} max={x.max():.4g} "
              f"mean={x.mean():.4g} std={x.std():.4g}")
    counts = {int(c): int((mv.labels == c).sum()) for c in np.unique(mv.labels)}
    print("  label counts:", counts)


dataset = sys.argv[1] if len(sys.argv) > 1 else Config.dataset
views, labels = load_mat(dataset, Config.data_root)
mv = MultiViewData(views, labels)
describe("raw", mv)

mv.shuffle(42)
describe("shuffled", mv)

mv.standardize()
describe("standardized", mv)