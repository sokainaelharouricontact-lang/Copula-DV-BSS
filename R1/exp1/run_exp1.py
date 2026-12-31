from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import exp1_lib as L

_PROTOCOL = L.load_protocol()
L.set_cpu_threads(_PROTOCOL["cpu_threads"])


def expand_cells(protocol: dict, block=None, D=None, profile=None):
    cells = []
    for b, d, p in protocol["execution_order"]:
        if block and b != block:
            continue
        if D and int(d) != int(D):
            continue
        if profile and p != profile:
            continue
        cells.append((b, int(d), p))
    return cells


def methods_for(protocol: dict, block: str) -> list[str]:
    m = protocol["blocks"][block]["methods"]
    return list(protocol["methods"]) if m == "all" else list(m)


def cmd_validate(args) -> int:
    import numpy as np
    protocol = _PROTOCOL
    problems = []
    for name in protocol["methods"]:
        if name not in L.METHOD_SLUGS:
            problems.append(f"unknown method {name}")
    for p, spec in protocol["profiles"].items():
        for d, idx in spec["indices"].items():
            if len(idx) != int(d):
                problems.append(f"profile {p} D{d} has {len(idx)} indices")
    sys.path.insert(0, str(L.EXP1_CODE_DIR))
    from benchmark_utils import build_base_sources, make_dense_mixing_matrix
    for seed in range(5):
        sc = L.make_scenario(protocol["N"], 2, [0, 1], seed, protocol["cond_max"])
        rng = np.random.default_rng(seed)
        S0 = build_base_sources(protocol["N"], 2, rng)
        A0 = make_dense_mixing_matrix(2, rng, cond_max=protocol["cond_max"])
        if not (np.array_equal(S0, sc["S"]) and np.array_equal(A0, sc["A_true"])):
            problems.append(f"scenario seed {seed} differs from the original generator")
    for d in sorted({int(x) for b in protocol["blocks"].values() for x in b["D"]}):
        for p in protocol["profiles"]:
            for seed in protocol["blocks"]["main"]["seeds"]:
                sc = L.make_scenario(protocol["N"], d, protocol["profiles"][p]["indices"][str(d)], seed,
                                     protocol["cond_max"])
                if sc["cond_A"] >= protocol["cond_max"]:
                    problems.append(f"cond(A) too large D{d} {p} seed {seed}")
    if not L.ORIGINAL_RESULTS.exists():
        problems.append(f"original results not found: {L.ORIGINAL_RESULTS}")

    lock = {"protocol_sha256": L.sha256_file(L.PROTOCOL_PATH), "code_sha256": L.code_fingerprints(),
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "environment": L.environment_info("cuda")}
    L.LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    if L.LOCK_PATH.exists() and not args.relock:
        old = json.loads(L.LOCK_PATH.read_text(encoding="utf-8"))
        if old["protocol_sha256"] != lock["protocol_sha256"] or old["code_sha256"] != lock["code_sha256"]:
            problems.append("protocol or code changed since protocol_lock.json was written "
                            "(use --relock only if the change is documented in README)")
    else:
        L.LOCK_PATH.write_text(json.dumps(lock, indent=2), encoding="utf-8")

    n_expected = sum(len(protocol["blocks"][b]["seeds"]) * len(methods_for(protocol, b))
                     for b, _, _ in protocol["execution_order"])
    print(f"Fits expected in the whole campaign: {n_expected}")
    print("Environment:", json.dumps(lock["environment"], indent=1))
    if problems:
        print("VALIDATION FAILED:")
        for p in problems:
            print("  -", p)
        return 1
    print("Validation OK. Lock:", L.LOCK_PATH)
    return 0


def _check_lock() -> None:
    if not L.LOCK_PATH.exists():
        raise SystemExit("Run 'validate' first (protocol_lock.json missing).")
    old = json.loads(L.LOCK_PATH.read_text(encoding="utf-8"))
    if old["protocol_sha256"] != L.sha256_file(L.PROTOCOL_PATH) or old["code_sha256"] != L.code_fingerprints():
        raise SystemExit("Protocol or code changed after the lock. Refusing to run.")


def cmd_run(args) -> int:
    import torch
    _check_lock()
    protocol = _PROTOCOL
    torch.set_num_threads(int(protocol["cpu_threads"]))
    cells = expand_cells(protocol, args.block, args.D, args.profile)
    warmed = set()
    n_done = n_err = 0
    for block, D, prof in cells:
        bcfg = protocol["blocks"][block]
        methods = methods_for(protocol, block)
        for seed in bcfg["seeds"]:
            todo = []
            for m in methods:
                path = L.result_path(block, D, prof, seed, m)
                if path.exists():
                    rec = json.loads(path.read_text(encoding="utf-8"))
                    if rec.get("status") == "ok" or not args.retry_errors:
                        continue
                    path.rename(path.with_suffix(f".error_{int(time.time())}.json"))
                todo.append(m)
            if not todo:
                continue
            scenario = L.make_scenario(protocol["N"], D, protocol["profiles"][prof]["indices"][str(D)], seed,
                                       protocol["cond_max"])
            dev = bcfg["device"]
            if dev not in warmed:
                if dev == "cuda" and not torch.cuda.is_available():
                    raise SystemExit("CUDA requested by the protocol but torch.cuda.is_available() is False.")
                print(f"[warm-up on {dev}]", flush=True)
                L.warm_up(dev)
                warmed.add(dev)
            for m in todo:
                print(f"{time.strftime('%H:%M:%S')}  {block:11s} D{D} {prof} seed{seed:02d}  {m} ...", end=" ",
                      flush=True)
                rec = L.run_one(block, D, prof, seed, m, scenario, bcfg, protocol)
                rec["environment"] = L.environment_info(rec["device"])
                path = L.result_path(block, D, prof, seed, m)
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps(rec, indent=1), encoding="utf-8")
                tmp.replace(path)
                if rec["status"] == "ok":
                    n_done += 1
                    print(f"SNR={rec['SNR(dB)']:.2f} dB  Amari={rec['Amari']:.4f}  t={rec['time_outer(s)']:.2f}s",
                          flush=True)
                else:
                    n_err += 1
                    print("ERROR:", rec["error"], flush=True)
                if L.STOP_FILE.exists():
                    print("STOP_AFTER_RUN found: stopping after this fit. Remove the file to resume.")
                    return 0
    print(f"Finished. New fits ok: {n_done}, new errors: {n_err}")
    return 0


def cmd_status(args) -> int:
    protocol = _PROTOCOL
    tot_exp = tot_ok = tot_err = 0
    for block, D, prof in expand_cells(protocol):
        bcfg = protocol["blocks"][block]
        methods = methods_for(protocol, block)
        ok = err = 0
        for seed in bcfg["seeds"]:
            for m in methods:
                p = L.result_path(block, D, prof, seed, m)
                if p.exists():
                    st = json.loads(p.read_text(encoding="utf-8")).get("status")
                    ok += st == "ok"
                    err += st != "ok"
        exp = len(bcfg["seeds"]) * len(methods)
        tot_exp, tot_ok, tot_err = tot_exp + exp, tot_ok + ok, tot_err + err
        print(f"{block:11s} D{D} {prof}: {ok}/{exp} ok, {err} errors")
    print(f"TOTAL: {tot_ok}/{tot_exp} ok, {tot_err} errors")
    return 0


def cmd_smoke(args) -> int:
    import numpy as np
    protocol = _PROTOCOL
    saved = {k: dict(getattr(L, k)) for k in ("DV_ICA_CONFIG", "COPULA_DV_CONFIG", "ANICA_CONFIG",
                                               "DDICA_CONFIG", "GB_ICA_CONFIG")}
    L.DV_ICA_CONFIG.update(num_epochs=30, log_every=10)
    L.COPULA_DV_CONFIG.update(num_epochs=30, log_every=10)
    L.ANICA_CONFIG.update(num_epochs=30, log_every=10)
    L.DDICA_CONFIG.update(num_epochs=30, log_every=10)
    L.GB_ICA_CONFIG.update(num_epochs=10, log_every=5)
    saved_port = L.GB_ICA_PORT_STEPS
    L.GB_ICA_PORT_STEPS = 50
    try:
        for D in sorted({int(x) for b in protocol["blocks"].values() for x in b["D"]}):
            sc = L.make_scenario(800, D, protocol["profiles"]["C"]["indices"][str(D)], 3, protocol["cond_max"])
            for m in protocol["methods"]:
                rec = L.run_one("smoke", D, "C", 3, m, sc,
                                {"device": "cpu", "torch_seed_policy": "per_seed"}, protocol)
                if rec["status"] != "ok":
                    print(f"D{D} {m}: ERROR {rec['error']}\n{rec['traceback']}")
                    return 1
                print(f"D{D} {m:26s} SNR={rec['SNR(dB)']:7.2f}  SIR={rec['SIR(dB)']:7.2f}  "
                      f"cond(W)={rec['cond(W)']:.2f}  t={rec['time_outer(s)']:.2f}s")
    finally:
        L.GB_ICA_PORT_STEPS = saved_port
        for k, v in saved.items():
            getattr(L, k).clear()
            getattr(L, k).update(v)
    print("Smoke test OK.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("validate")
    v.add_argument("--relock", action="store_true")
    r = sub.add_parser("run")
    r.add_argument("--block")
    r.add_argument("--D", type=int)
    r.add_argument("--profile")
    r.add_argument("--retry-errors", action="store_true")
    sub.add_parser("status")
    sub.add_parser("smoke")
    args = ap.parse_args()
    return {"validate": cmd_validate, "run": cmd_run, "status": cmd_status, "smoke": cmd_smoke}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
