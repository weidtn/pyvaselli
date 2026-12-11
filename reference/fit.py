"""Fit PMMA thickness on EB stack 2023_0418 from WVASE data (no retarder -> Delta folded to 0..180).
Model compares N = cos2Psi, C = sin2Psi cosDelta (fold-invariant), with intensity-averaged
depolarisation from thickness non-uniformity and monochromator bandwidth.
"""
import sys, json
import numpy as np, pandas as pd
from scipy.optimize import least_squares
import elli

db = elli.db.RII()
def nk(book, page, wl):
    m = db.get_mat(book, page)
    return np.asarray(m.get_refractive_index(wl) if hasattr(m, 'get_refractive_index') else None)

def load(path):
    d = pd.read_csv(path, sep='\t', skiprows=4, header=None,
                    names=['wl', 'ang', 'psi', 'delta', 'epsi', 'edelta'])
    d['wl'] = d['wl'] / 10.0
    p, D = np.radians(d.psi), np.radians(d.delta)
    d['N'] = np.cos(2*p); d['C'] = np.sin(2*p)*np.cos(D)
    # error propagation
    d['eN'] = np.abs(2*np.sin(2*p))*np.radians(d.epsi)
    d['eC'] = np.hypot(2*np.cos(2*p)*np.cos(D)*np.radians(d.epsi), np.sin(2*p)*np.sin(D)*np.radians(d.edelta))
    return d

def rcoef(n_list, d_list, wl, th):
    """n_list: list of arrays (ambient, layers..., substrate) shape (..). d_list layer thicknesses (nm), broadcastable."""
    n0 = n_list[0]
    s = n0*np.sin(th)
    def cosang(n): return np.sqrt(1 - (s/n)**2 + 0j)
    res = {}
    for pol in 'sp':
        # characteristic matrix
        M11 = M22 = 1.0 + 0j; M12 = M21 = 0.0 + 0j
        for n, d in zip(n_list[1:-1], d_list):
            c = cosang(n); beta = 2*np.pi*n*d*c/wl
            eta = n*c if pol == 's' else n/c
            a11 = np.cos(beta); a12 = -1j*np.sin(beta)/eta; a21 = -1j*eta*np.sin(beta); a22 = np.cos(beta)
            M11, M12, M21, M22 = (M11*a11 + M12*a21, M11*a12 + M12*a22,
                                  M21*a11 + M22*a21, M21*a12 + M22*a22)
        c0, cs = cosang(n0), cosang(n_list[-1])
        e0 = n0*c0 if pol == 's' else n0/c0
        es = n_list[-1]*cs if pol == 's' else n_list[-1]/cs
        B = M11 + M12*es; C = M21 + M22*es
        res[pol] = (e0*B - C)/(e0*B + C)
    return res['p'], res['s']

# quadrature nodes for averaging (Gauss-Hermite)
GH_x, GH_w = np.polynomial.hermite_e.hermegauss(9); GH_w = GH_w/GH_w.sum()

def model_NC(data, layers_fn, d_pmma, sig_d, bw_fwhm):
    wl0 = data.wl.values[:, None, None]; th = np.radians(data.ang.values)[:, None, None]
    wl = wl0 + (bw_fwhm/2.3548)*GH_x[None, :, None]
    dd = d_pmma + sig_d*GH_x[None, None, :]
    w = GH_w[None, :, None]*GH_w[None, None, :]
    n_list, d_list = layers_fn(wl, dd)
    rp, rs = rcoef(n_list, d_list, wl, th)
    Ip = (w*np.abs(rp)**2).sum((1, 2)); Is = (w*np.abs(rs)**2).sum((1, 2))
    X = (w*(rp*np.conj(rs)).real).sum((1, 2))
    # sign: rp here uses (n0 cs - ns c0) convention; WVASE/elli use the opposite -> C flips
    return (Is - Ip)/(Is + Ip), -2*X/(Is + Ip)

def cauchy(wl, A, B, C):
    u = wl/1000.0
    return A + B/u**2 + C/u**4

def interp_nk(book, page):
    m = db.get_mat(book, page)
    grid = np.linspace(250, 1100, 851)
    n = m.get_refractive_index(grid)[:, 0, 0]
    return lambda wl: np.interp(wl, grid, n.real) + 1j*np.interp(wl, grid, n.imag)

SI = interp_nk('Si', 'Green-2008')
SIO2 = interp_nk('SiO2', 'Malitson')
ASI = interp_nk('Si', 'Pierce')
CU = interp_nk('Cu', 'Johnson'); CO = interp_nk('Co', 'Johnson'); FE = interp_nk('Fe', 'Johnson')
MN = interp_nk('Mn', 'Johnson')  # Ir20Mn80 ~ Mn

def cofe(wl):  # Co70Fe30 approx: linear mix of eps
    return np.sqrt(0.7*CO(wl)**2 + 0.3*FE(wl)**2)

def calib_layers(p):
    A, B, C, dox = p['A'], p['B'], p['C'], p['dox']
    def f(wl, dd):
        one = np.ones_like(wl + dd)
        return ([1.0*one, cauchy(wl, A, B, C)*one, SIO2(wl)*one, SI(wl)*one], [dd, dox])
    return f

def eb_layers(p):
    A, B, C = p['A'], p['B'], p['C']
    def f(wl, dd):
        one = np.ones_like(wl + dd)
        n = [1.0*one, cauchy(wl, A, B, C)*one, ASI(wl)*one, cofe(wl)*one, MN(wl)*one, CU(wl)*one, SI(wl)*one]
        return n, [dd, p['dcap'], 10.0, 30.0, 10.0]
    return f

def residuals(data, layers_fn, d, sig, bw, floor=0.01):
    N, C = model_NC(data, layers_fn, d, sig, bw)
    eN = np.hypot(data.eN.values, floor); eC = np.hypot(data.eC.values, floor)
    return np.concatenate([(N - data.N.values)/eN, (C - data.C.values)/eC])

if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'calib':
        data = load(sys.argv[2])
        best = None
        for d0 in np.arange(200, 6000, 2.0):
            p = dict(A=1.48, B=0.0045, C=0.0, dox=2.0)
            r = residuals(data, calib_layers(p), d0, 0.0, 0.0)
            chi = (r**2).sum()
            if best is None or chi < best[0]: best = (chi, d0)
        print('grid best', best)
        def fun(x):
            p = dict(A=x[0], B=x[1], C=x[2], dox=2.0)
            return residuals(data, calib_layers(p), x[3], abs(x[4]), abs(x[5]))
        x0 = [1.48, 0.0045, 0.0, best[1], 1.0, 2.0]
        sol = least_squares(fun, x0, x_scale=[0.01, 0.001, 1e-4, 5, 1, 1])
        J = sol.jac; dof = len(sol.fun) - len(x0); s2 = (sol.fun**2).sum()/dof
        cov = np.linalg.pinv(J.T @ J)*s2
        print('x', sol.x.tolist()); print('err', np.sqrt(np.diag(cov)).tolist()); print('chi2/dof', s2)
        json.dump(dict(x=sol.x.tolist(), err=np.sqrt(np.diag(cov)).tolist(), chi2r=s2), open(sys.argv[2] + '.fit.json', 'w'))


def eb_main(path, cal, wlmin=300, free_n=False, tag=''):
    data = load(path); data = data[data.wl >= wlmin].reset_index(drop=True)
    A, B, C = json.load(open(cal))['x'][:3]
    base = dict(A=A, B=B, C=C, dcap=10.0)
    ds = np.arange(1000, 6000, 1.0); chi = np.empty_like(ds)
    for i, d0 in enumerate(ds):
        chi[i] = (residuals(data, eb_layers(base), d0, 10.0, 3.0)**2).sum()
    idx = [i for i in range(1, len(ds)-1) if chi[i] < chi[i-1] and chi[i] <= chi[i+1]]
    idx = sorted(idx, key=lambda i: chi[i])[:6]
    print(tag, 'grid minima', [(ds[i], round(chi[i])) for i in idx], flush=True)
    np.save(f'grid{tag}.npy', np.c_[ds, chi])
    out = []
    for i in idx[:4]:
        def fun(x):
            p = dict(base, dcap=x[3])
            if free_n: p['A'] = x[4]
            return residuals(data, eb_layers(p), x[0], abs(x[1]), abs(x[2]))
        x0 = [ds[i], 10.0, 3.0, 10.0] + ([A] if free_n else [])
        sol = least_squares(fun, x0, x_scale=[1, 1, 1, 1] + ([0.001] if free_n else []))
        J = sol.jac; dof = len(sol.fun) - len(x0); s2 = (sol.fun**2).sum()/dof
        err = np.sqrt(np.diag(np.linalg.pinv(J.T @ J)*s2))
        out.append(dict(x=sol.x.tolist(), err=err.tolist(), chi2r=s2))
        print(tag, 'refined', np.round(sol.x, 4).tolist(), '+-', np.round(err, 4).tolist(), 'chi2r', round(s2, 3), flush=True)
    out.sort(key=lambda o: o['chi2r'])
    json.dump(out, open(f'eb_fit{tag}.json', 'w'), indent=1)

if __name__ == '__main__' and sys.argv[1] == 'eb':
    eb_main(sys.argv[2], sys.argv[3], wlmin=float(sys.argv[4]), free_n=sys.argv[5] == '1', tag=sys.argv[6])


def eb_layers_ox(p):
    """PMMA / SiO2 (native, top of cap) / a-Si cap / CoFe / IrMn / Cu / SiO2 (native on wafer) / Si"""
    A, B, C = p['A'], p['B'], p['C']
    def f(wl, dd):
        one = np.ones_like(wl + dd)
        n = [1.0*one, cauchy(wl, A, B, C)*one, SIO2(wl)*one, ASI(wl)*one, cofe(wl)*one, MN(wl)*one,
             CU(wl)*one, SIO2(wl)*one, SI(wl)*one]
        return n, [dd, p['dox_top'], p['dsi'], 10.0, 30.0, 10.0, p['dox_bot']]
    return f

def eb_ox_main(path, cal, mode, tag):
    """mode 'free': d_aSi, d_ox_top free; 'cons': 10 nm a-Si cap consumed by oxidation
    (0.44 nm Si per nm SiO2), only d_ox_top free; '+n' suffix frees Cauchy A."""
    data = load(path)
    A, B, C = json.load(open(cal))['x'][:3]
    free_n = mode.endswith('+n'); cons = mode.startswith('cons')
    def unpack(x):
        d, sig, bw, dox = x[0], abs(x[1]), abs(x[2]), abs(x[3])
        k = 4
        if cons: dsi = max(10.0 - 0.44*dox, 0.0)
        else: dsi = abs(x[k]); k += 1
        AA = x[k] if free_n else A
        return d, sig, bw, dict(A=AA, B=B, C=C, dox_top=dox, dsi=dsi, dox_bot=2.0)
    def fun(x):
        d, sig, bw, p = unpack(x)
        return residuals(data, eb_layers_ox(p), d, sig, bw)
    # coarse grid in d for robustness
    best = None
    for d0 in np.arange(3000, 3800, 1.0):
        x = [d0, 19.0, 3.0, 2.0] + ([] if cons else [8.0]) + ([A] if free_n else [])
        c = (fun(x)**2).sum()
        if best is None or c < best[0]: best = (c, d0)
    x0 = [best[1], 19.0, 3.0, 2.0] + ([] if cons else [8.0]) + ([A] if free_n else [])
    sol = least_squares(fun, x0)
    J = sol.jac; dof = len(sol.fun) - len(x0); s2 = (sol.fun**2).sum()/dof
    err = np.sqrt(np.diag(np.linalg.pinv(J.T @ J)*s2))
    d, sig, bw, pp = unpack(sol.x)
    out = dict(mode=mode, grid_best=best[1], x=sol.x.tolist(), err=err.tolist(), chi2r=s2,
               d=d, sig=sig, bw=bw, dox_top=pp['dox_top'], dsi=pp['dsi'], A=pp['A'])
    print(json.dumps(out), flush=True)
    json.dump(out, open(f'eb_ox_{tag}.json', 'w'), indent=1)

if __name__ == '__main__' and sys.argv[1] == 'ebox':
    eb_ox_main(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5])
