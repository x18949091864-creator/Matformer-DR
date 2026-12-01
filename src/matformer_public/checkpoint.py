import argparse
import hashlib
import inspect
import json
from pathlib import Path

def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def bindings(dataset):
    location = Path(__file__).resolve().parents[2] / "configs" / dataset / "HISTORICAL_MODEL_BINDINGS.json"
    return json.loads(location.read_text())

def state_dict(checkpoint, expected, allow_legacy=False):
    import torch
    if digest(checkpoint) != expected:
        raise ValueError("Checkpoint digest differs from the pinned historical artifact")
    # Old full training states contain Python/NumPy RNG objects.
    payload = torch.load(checkpoint, map_location="cpu", weights_only=not allow_legacy)
    for key in ("model", "model_state_dict", "state_dict"):
        state = payload.get(key)
        if isinstance(state, dict) and state and all(torch.is_tensor(v) for v in state.values()):
            return state
    if isinstance(payload, dict) and payload and all(torch.is_tensor(v) for v in payload.values()):
        return payload
    raise ValueError("Cannot identify model state; no key remapping is performed")

def checked_model(row, checkpoint, allow_legacy=False):
    import torch
    from .models import make
    state = state_dict(checkpoint, row["checkpoint_SHA256"], allow_legacy)
    model = make(row["recipe"], row["model_config"], row["seed"])
    bad = model.load_state_dict(state, strict=True)
    if bad.missing_keys or bad.unexpected_keys or not all(torch.equal(value, state[key]) for key, value in model.state_dict().items()):
        raise ValueError("Strict model state mismatch")
    if sum(p.numel() for p in model.parameters()) != row["parameters"]:
        raise ValueError("Frozen parameter count mismatch")
    return model

def main():
    parser = argparse.ArgumentParser(description="Strict CPU inspection of a bound historical checkpoint")
    parser.add_argument("--dataset", choices=("jarvis_fe","jarvis_opt","mp_fe","mp_bulk"), required=True)
    parser.add_argument("--id", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--allow-legacy-state", action="store_true", help="Allow historical pickle after trusted SHA256 verification")
    args = parser.parse_args()
    row = next((x for x in bindings(args.dataset) if x["id"] == args.id), None)
    if row is None:
        parser.error("Not a bound historical checkpoint")
    import os
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch
    torch.set_num_threads(1)
    net = checked_model(row, args.checkpoint, args.allow_legacy_state)
    assert not torch.cuda.is_initialized()
    print(json.dumps({"id": args.id, "parameters": row["parameters"], "checkpoint_SHA256": row["checkpoint_SHA256"],
        "strict": True, "class_source": inspect.getfile(type(net)), "CUDA": False}))

if __name__ == "__main__":
    main()
