from common import np
from scipy.optimize import linear_sum_assignment

def evaluate(s, y, w, a):
    s, y = s-s.mean(axis=0), y-y.mean(axis=0)
    correlations = (s.T@y)/np.maximum(np.linalg.norm(s, axis=0)[:, None]*np.linalg.norm(y, axis=0)[None, :], 1e-300)
    rows, cols = linear_sum_assignment(-np.abs(correlations))
    y = y[:, cols]
    alpha = (s*y).sum(axis=0)/np.maximum((s*s).sum(axis=0), 1e-300)
    signal = (s*alpha)**2
    residual = (y-s*alpha)**2
    snr = 10*np.log10((signal.mean(axis=0)+1e-14)/(residual.mean(axis=0)+1e-14))
    gain = abs(w@a)
    d = len(gain)
    row = (gain/np.maximum(gain.max(axis=1, keepdims=True), 1e-300)).sum()-d
    col = (gain/np.maximum(gain.max(axis=0, keepdims=True), 1e-300)).sum()-d
    singular = np.linalg.svd(w, compute_uv=False)
    condition = float(singular.max()/singular.min()) if singular.min() > 0 else None
    return {'SNR_dB': float(snr.mean()), 'SNR_per_source': snr.tolist(),
            'Amari': float((row+col)/(2*d*(d-1))), 'cond_W': condition,
            'min_singular_W': float(singular.min()), 'singular': bool(singular.min() == 0),
            'abs_correlation': float(abs(correlations[rows, cols]).mean()),
            'permutation': cols.tolist(), 'row_norms': np.linalg.norm(w, axis=1).tolist()}
