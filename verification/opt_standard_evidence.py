"""OPT Standard evidence inspection (V3 audit tool, public copy).

Executed during the V3 audit against the original research tree; paths were
abstracted for the public copy.  Set MATFORMER_AUDIT_ROOT to the research
tree root that contains the three `matformer_bandgap_official_seed*_300epoch`
run directories.  This tool only reads checkpoints, configs, histories and
export CSVs and prints SHA256 / content checks; it never trains or writes
predictions.

The frozen audit results are recorded in docs/OPT_VERIFICATION.md and
configs/jarvis_opt/V3_OPT_STANDARD_BINDINGS.json.
"""
import hashlib
import json
import os
import pathlib

z = pathlib.Path(os.environ.get("MATFORMER_AUDIT_ROOT", "."))
runs = {
    123: sorted(z.rglob("matformer_bandgap_official_seed123_300epoch_20261017_180731_resume_20261018_114415"))[0],
    42: sorted(z.rglob("matformer_bandgap_official_seed42_300epoch_20261017_123313"))[0],
    3407: sorted(z.rglob("matformer_bandgap_official_seed3407_300epoch"))[0],
}
bindings = {
    "123": "872e49e56aa9d462c6b79ffa547e29cb4b6fb64f13ede412d549e48c5d2aaa67",
    "42": "9e7930a4ff64fd830022b4101c51886b9db35e6dbeda4d8307815a2cca382dbe",
    "3407": "d5d0ab1504e96ce75d6c395aeae3ef0861ac13725649385565d9376f98f4af6f",
}
for s, run in runs.items():
    ckpt = run / "checkpoint_300.pt"
    h = hashlib.sha256(ckpt.read_bytes()).hexdigest()
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    hist = json.loads((run / "history_val.json").read_text(encoding="utf-8"))
    if isinstance(hist, dict):
        lens = {k: (len(v) if isinstance(v, list) else None) for k, v in list(hist.items())[:6]}
    else:
        lens = {"list_len": len(hist)}
    print(f"seed {s}: ckpt SHA match={h == bindings[str(s)]} ({h[:12]}...)")
    print(f"   config: target={cfg.get('target')} epochs={cfg.get('epochs')} batch={cfg.get('batch_size')} "
          f"lr={cfg.get('learning_rate')} wd={cfg.get('weight_decay')} opt={cfg.get('optimizer')} "
          f"sched={cfg.get('scheduler')} seed={cfg.get('random_seed')} split={cfg.get('train_ratio')}/{cfg.get('val_ratio')}/{cfg.get('test_ratio')}")
    print(f"   history_val lens: {lens}")
    if isinstance(hist, dict) and "mae" in hist:
        print(f"   val mae first/last: {hist['mae'][0] if hist['mae'] else None} ... {hist['mae'][-1] if hist['mae'] else None}")
    # export dir
    exps = sorted(run.parent.rglob("*sample_export_20261019_175704"))
    for e in exps:
        if str(s) not in e.name and not e.name.startswith("matformer_bandgap_official_seed" + str(s)):
            continue
        csvp = e / "test_predictions_verified.csv"
        if csvp.exists():
            eh = hashlib.sha256(csvp.read_bytes()).hexdigest()
            n = sum(1 for _ in open(csvp, encoding="utf-8")) - 1
            print(f"   export dir: {e.name}")
            print(f"   export csv: rows={n} SHA256={eh}")
            ids = json.loads((e / "ids_train_val_test.json").read_text(encoding="utf-8"))
            if isinstance(ids, dict):
                print(f"   ids_train_val_test keys: {list(ids.keys())[:8]}")
            print(f"   export config: {json.loads((e/'config.json').read_text(encoding='utf-8'))}")
