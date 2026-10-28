"""Share of formal-mission time spent off the 8 x 8 m tile (formal map: tile spans -4..4 m) (on the v11 apron): python apron_use.py <model_N> ... (2026-10-28)."""
import json, re, sys
from pathlib import Path
import numpy as np

for n in sys.argv[1:]:
    root = Path(f'runs/delivery/goal-reach-20261011/stage_7/model_{n}/full-sweep')
    trials = sorted(root.glob('trial-*/timeseries.json'), key=lambda p: int(re.search(r'trial-(\d+)', str(p))[1]))
    shares = []
    for t in trials:
        d = json.loads(t.read_text(encoding='utf-8'))
        P = np.array([r['position'][:2] for r in d]); g = np.array(d[0]['goal'][:2])
        off = (np.abs(P) > 4).any(1); shares.append(off.mean())
        depth = np.maximum(np.abs(P)-4, 0).max()
        print(n, t.parent.name, 'start', P[0].round(2), 'goal', g.round(2), 'off-tile %.2f' % off.mean(), 'max depth %.2f m' % depth)
    print(n, 'missions using apron', sum(s > .05 for s in shares), '/', len(shares), 'mean off-tile %.2f' % np.mean(shares))
