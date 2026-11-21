#!/usr/bin/env python3
"""Post-run P19 finalization recovery. Does not train or invoke FID."""
import hashlib, json, os, pathlib, subprocess, sys
ROOT = pathlib.Path(__file__).resolve().parents[3]
OUT = ROOT / "deliverables/DEME_P19_STABLE_POSTMERGE_KD_AB_20261119"
if os.environ.get("P19_APPROVED_RESUME") != "YES":
    raise SystemExit("Refusing finalization recovery without P19_APPROVED_RESUME=YES")
status = json.loads((OUT / "runs/preflight/preflight_status.json").read_text())
config = json.loads((OUT / "runs/preflight/formal_config.json").read_text())
manifest = json.loads((OUT / "code/source_manifest.json").read_text())
audit = json.loads((OUT / "evidence/recovery_audit.json").read_text())
patch = audit["report_only_finalization_patch"]
canonical = hashlib.sha256(json.dumps(config, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()
assert status.get("status") == "PASS" and status.get("formal_config_hash") == canonical
assert hashlib.sha256((OUT / "code/source_manifest.json").read_bytes()).hexdigest() == status["source_manifest_sha256"]
for rec in manifest["sources"].values():
    path = pathlib.Path(rec["path"])
    assert path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == rec["sha256"], str(path)
original = OUT / patch["pre_finalize_source_snapshot"]
assert hashlib.sha256(original.read_bytes()).hexdigest() == patch["pre_finalize_run_p19_sha256"]
current_script = OUT / "scripts/run_p19.py"
assert hashlib.sha256(current_script.read_bytes()).hexdigest() == patch["current_run_p19_sha256"]
for name, rec in manifest["P19_runtime_code"].items():
    path = OUT / "scripts" / name
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    expected = patch["current_run_p19_sha256"] if name == "run_p19.py" else rec["sha256"]
    assert actual == expected, str(path)
for variant in ("A", "B"):
    summary = json.loads((OUT / "runs" / "training" / variant / "training_summary.json").read_text())
    assert summary.get("status") == "COMPLETE" and summary.get("optimizer_updates") == 2000
    final = summary["final_checkpoint"]["ema_checkpoint"]
    assert hashlib.sha256(pathlib.Path(final["path"]).read_bytes()).hexdigest() == final["sha256"]
    evaluation = OUT / "runs" / "evaluation" / (variant + "_EMA")
    fid = json.loads((evaluation / "fid_result.json").read_text())
    marker = json.loads((evaluation / "fid_computation_started.json").read_text())
    assert fid.get("status") == "completed" and fid.get("samples") == 50000
    assert marker.get("status") == "COMPLETE" and marker.get("fid") == fid.get("fid")
if subprocess.run(["tmux", "has-session", "-t", "deme_p19_stable_kd"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0:
    raise SystemExit("Refusing to overlap the stopped tmux pipeline")
sys.path.insert(0, str(OUT / "scripts"))
import run_p19
sys.argv = ["run_p19.py", "finalize"]
raise SystemExit(run_p19.main())
