"""Plot internal diagnostics from a reference-free scalability JSON file."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument('json_file')
ap.add_argument('--out', default=None)
args = ap.parse_args()
obj = json.loads(Path(args.json_file).read_text())['runs'][-1]
s = obj['summary']; ts = obj['timeseries']; ck = obj['checkpoints']
t = np.asarray(ts['t'], float); R = np.asarray(ts['R'], int); Ra = np.asarray(ts['Ra'], int)
tc = np.asarray([e['t'] for e in ck], float)
leak = np.asarray([e['leak']/max(e['tau'],1e-300) for e in ck], float)
D = np.sqrt(np.maximum(0.0, np.asarray([e['D2'] for e in ck], float)))
surr = np.asarray([e['r1_surrogate'] for e in ck], float)

fig, ax = plt.subplots(3, 1, figsize=(6.2, 7.0), sharex=True)
ax[0].step(t, R, where='post', label='represented R')
ax[0].step(t, Ra, where='post', label='active R_a')
ax[0].set_ylabel('rank'); ax[0].legend(frameon=False)
ax[1].plot(tc, leak, marker='o', ms=3)
ax[1].axhline(3e-3, ls='--', lw=1)
ax[1].set_yscale('log'); ax[1].set_ylabel(r'$\Gamma_{\rm leak}/\tau$')
ax[2].plot(tc, D, marker='o', ms=3, label=r'$D_{\rm app}$')
ax[2].plot(tc, surr, marker='s', ms=3, label=r'$\sqrt{\nu}D_{\rm app}$')
ax[2].set_yscale('log'); ax[2].set_ylabel('residual diagnostic'); ax[2].set_xlabel(r'$Jt$')
ax[2].legend(frameon=False)
fig.suptitle(f"Reference-free stress test: n={s['n']}, T={s['T']}, dt={s['dt']}")
fig.tight_layout()
out = args.out or str(Path(args.json_file).with_suffix('')) + '_diagnostics.pdf'
fig.savefig(out, bbox_inches='tight')
fig.savefig(str(Path(out).with_suffix('.png')), dpi=180, bbox_inches='tight')
print(out)
