import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from fit import *
data = load('2023_0418_pmma.dat'); A,B,C = json.load(open('pmma_anisol_100gl.dat.fit.json'))['x'][:3]
x = json.load(open('eb_fita.json'))[0]['x']
wlf = np.arange(300, 1000.01, 1.0)
fig, ax = plt.subplots(3, 1, figsize=(9, 10), sharex=False)
g = np.load('grida.npy')
for i, a in enumerate([65., 70., 75.]):
    sub = data[data.ang == a]
    dd = pd.DataFrame(dict(wl=wlf, ang=a))
    N, Cc = model_NC(dd, eb_layers(dict(A=A, B=B, C=C, dcap=x[3])), x[0], abs(x[1]), abs(x[2]))
    psi = 0.5*np.degrees(np.arccos(np.clip(N, -1, 1)))
    dl = np.degrees(np.arccos(np.clip(Cc/np.sqrt(np.clip(1-N**2, 1e-9, None)), -1, 1)))
    c = f'C{i}'
    ax[0].plot(wlf, psi, c, lw=0.8); ax[0].plot(sub.wl, sub.psi, 'o', mfc='none', color=c, ms=4, label=f'{a:.0f}°')
    ax[1].plot(wlf, dl, c, lw=0.8); ax[1].plot(sub.wl, sub.delta, 'o', mfc='none', color=c, ms=4)
ax[0].set_ylabel('Ψ (deg)'); ax[1].set_ylabel('Δ folded 0–180 (deg)'); ax[1].set_xlabel('wavelength (nm)'); ax[0].legend()
ax[0].set_title(f'2023_0418 EB stack, PMMA d = {x[0]:.0f} nm (σ_d {abs(x[1]):.0f} nm, bw {abs(x[2]):.1f} nm), n from 100 g/L calib')
fig.delaxes(ax[2]); a2 = fig.add_subplot(3, 1, 3); a2.semilogy(g[:, 0], g[:, 1]/(2*len(data)), lw=0.6)
a2.set_xlabel('PMMA thickness (nm)'); a2.set_ylabel('χ²/N (grid)'); a2.axvline(x[0], color='r', lw=0.5)
plt.tight_layout(); plt.savefig('eb_fit.png', dpi=150)
