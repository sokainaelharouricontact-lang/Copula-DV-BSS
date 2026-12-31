from __future__ import annotations

import time

import numpy as np
from scipy.linalg import eig, sqrtm

from ._utils import EPS, package_result

METHOD_NAME = "JADE"


def jade(X: np.ndarray, m: int | None = None):
    n, T = X.shape
    if m is None or m > n:
        m = n
    seuil = 1.0 / np.sqrt(T) / 100.0
    Cov = (X @ X.T) / T

    if m < n:
        puiss, U = np.linalg.eigh(Cov)
        idx = np.argsort(puiss)
        puiss = puiss[idx]
        U = U[:, idx]
        avg_noise = np.mean(puiss[0 : n - m])
        ibl = np.sqrt(np.clip(puiss[n - m : n] - avg_noise, a_min=EPS, a_max=None))
        bl = 1.0 / ibl
        Ut = U[:, n - m : n].T
        W = np.diag(bl) @ Ut
        IW = U[:, n - m : n] @ np.diag(ibl)
    else:
        IW = sqrtm(Cov)
        W = np.linalg.inv(IW)

    Y = W @ X
    m_eff = Y.shape[0]
    R = (Y @ Y.conj().T) / T
    C2 = R.copy()

    Q = np.zeros(m_eff**4, dtype=np.complex128)
    idx2 = 0
    for l in range(m_eff):
        Yl = Y[l, :]
        for k in range(m_eff):
            Ykl = Yl * np.conj(Y[k, :])
            for j in range(m_eff):
                Yjkl = Ykl * np.conj(Y[j, :])
                for i in range(m_eff):
                    term = (Yjkl @ Y[i, :].conj().T) / T
                    term -= R[i, j] * R[l, k]
                    term -= R[i, k] * R[l, j]
                    term -= C2[i, l] * np.conj(C2[j, k])
                    Q[idx2] = term
                    idx2 += 1

    Qmat = Q.reshape((m_eff * m_eff, m_eff * m_eff), order="F")
    eigvals, eigvecs = eig(Qmat)
    idx_e = np.argsort(np.abs(eigvals))
    nem = m_eff

    M = np.zeros((m_eff, nem * m_eff), dtype=np.complex128)
    h = m_eff * m_eff - 1
    for u in range(0, nem * m_eff, m_eff):
        vec = eigvecs[:, idx_e[h]]
        Z = vec.reshape((m_eff, m_eff), order="F")
        val = eigvals[idx_e[h]]
        M[:, u : u + m_eff] = val * Z
        h -= 1

    Bm = np.array([[1, 0, 0], [0, 1, 1], [0, -1j, 1j]], dtype=np.complex128)
    Bt = Bm.conj().T
    V = np.eye(m_eff, dtype=np.complex128)
    encore = True
    while encore:
        encore = False
        for p in range(m_eff - 1):
            for q in range(p + 1, m_eff):
                Ip = np.arange(p, nem * m_eff, m_eff)
                Iq = np.arange(q, nem * m_eff, m_eff)
                g = np.vstack([M[p, Ip] - M[q, Iq], M[p, Iq], M[q, Ip]])
                GGH = g @ g.conj().T
                mat = Bm @ GGH @ Bt
                D3, V3 = np.linalg.eigh(mat.real)
                v = V3[:, np.argmax(D3)]
                if v[0] < 0:
                    v = -v
                c = np.sqrt(0.5 + v[0] / 2.0)
                s = 0.5 * (v[1] - 1j * v[2]) / c
                if np.abs(s) > seuil:
                    encore = True
                    Gs = np.array([[c, -np.conj(s)], [s, c]], dtype=np.complex128)
                    V[:, [p, q]] = V[:, [p, q]] @ Gs
                    M[[p, q], :] = Gs.conj().T @ M[[p, q], :]
                    Mp = M[:, Ip]
                    Mq = M[:, Iq]
                    M[:, Ip] = c * Mp + s * Mq
                    M[:, Iq] = -np.conj(s) * Mp + c * Mq

    A = IW @ V
    Se = V.conj().T @ Y
    return np.real_if_close(A, tol=1e5), np.real_if_close(Se, tol=1e5)


def run_jade(X_np: np.ndarray, m: int | None = None) -> dict[str, object]:
    t0 = time.perf_counter()
    X_sensors = X_np.T
    Xc = X_sensors - X_sensors.mean(axis=1, keepdims=True)
    A, Se = jade(Xc, m=m)
    W = np.real(np.linalg.pinv(A)).astype(np.float64)
    Y = np.real(Se.T).astype(np.float64)
    elapsed = time.perf_counter() - t0

    return package_result(METHOD_NAME, Y, W, elapsed, meta={"m": m})
