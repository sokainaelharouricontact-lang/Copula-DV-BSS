import csv
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
R1 = ROOT / "R1"


def check_exp02():
    sys.path.insert(0, str(R1 / "exp2/r41_finalisation_v2"))
    import r41_analysis
    r41_analysis.statistical_smoke()


def check_exp07():
    sys.path.insert(0, str(R1 / "exp7/audit_keziou_20261221"))
    import post_audit
    if not callable(post_audit.verify_computation):
        raise RuntimeError("Missing Keziou audit function")


def check_exp08():
    import numpy as np
    sys.path.insert(0, str(R1 / "exp8/reevaluation_cdf_pas_20261224"))
    import experiment
    experiment.load_originals()
    sys.path.insert(0, str(R1 / "remaining/source_snapshot"))
    from experience_5 import benchmark_utils
    base = ROOT / "results/Exp08"
    with (base / "exp8_evidence_final/individual_endpoints.csv").open(
            encoding="utf-8-sig", newline="") as stream:
        cases = {(r["family"], r["profile"], int(r["seed"]))
                 for r in csv.DictReader(stream)}
    if len(cases) != 240:
        raise ValueError(f"Expected 240 evaluation cases, found {len(cases)}")
    shapes = {"S_np": (4000, 2), "X_np": (4000, 2),
              "A_true_np": (2, 2), "A_eff_np": (2, 2)}
    for family, profile, seed in sorted(cases):
        path = base / "data" / family / profile / f"seed{seed:02d}.npz"
        with np.load(path, allow_pickle=False) as data:
            for name, shape in shapes.items():
                values = data[name]
                if values.shape != shape or not np.isfinite(values).all():
                    raise ValueError(f"Invalid {name} in {path}")


def test_plan(folder, module):
    sys.path.insert(0, str(R1 / folder))
    suite = unittest.defaultTestLoader.loadTestsFromName(module)
    if not suite.countTestCases() or not unittest.TextTestRunner().run(suite).wasSuccessful():
        raise SystemExit(1)


CHECKS = {
    "Exp02": check_exp02,
    "Exp03": lambda: test_plan("exp3/complement_20_graines_20261224", "test_preparation"),
    "Exp07": check_exp07,
    "Exp08": check_exp08,
    "Exp09": lambda: test_plan("SOUMISSION_R1/audio_speech_10s_campaign/revision", "test_plan"),
}


if __name__ == "__main__":
    if len(sys.argv) == 1:
        for label in CHECKS:
            subprocess.run([sys.executable, "-I", "-B", str(Path(__file__).resolve()), label],
                           cwd=ROOT, check=True)
        print("All setup checks passed.")
    elif len(sys.argv) == 2 and sys.argv[1] in CHECKS:
        sys.path.insert(0, str(R1 / "source_snapshot"))
        CHECKS[sys.argv[1]]()
        print(f"{sys.argv[1]} passed.")
    else:
        raise SystemExit("Usage: python check_setup.py [" + "|".join(CHECKS) + "]")
