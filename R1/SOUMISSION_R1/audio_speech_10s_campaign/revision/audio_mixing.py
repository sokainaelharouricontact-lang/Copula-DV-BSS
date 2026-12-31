import numpy as np

def make_audio_mixing_matrix(
    seed: int,
    cond_max: float = 12.0,
    max_tries: int = 256,
) -> np.ndarray:
    rng = np.random.default_rng(int(seed))
    for _ in range(int(max_tries)):
        mixing = np.eye(2, dtype=np.float64) + 0.55 * rng.uniform(-1.0, 1.0, size=(2, 2))
        diag_boost = 1.0 + 0.25 * rng.uniform(-1.0, 1.0, size=2)
        np.fill_diagonal(mixing, diag_boost)
        cond = np.linalg.cond(mixing)
        if np.isfinite(cond) and cond < float(cond_max):
            return mixing.astype(np.float64)
    raise RuntimeError("Could not sample a well-conditioned 2x2 audio mixing matrix.")
