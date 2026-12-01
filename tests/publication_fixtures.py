"""Small CPU checks for the public model facade and evaluator identity gates."""
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _publication_bootstrap
from publication.interface import device_binding, quiet_cpu, sha, write, config
from publication.evaluate import matched_mp_config, completion
quiet_cpu()

import torch
torch.set_num_threads(1)
torch.cuda.is_available = lambda: False
from models import DenseRadialControl, StandardMatformer, MatformerConfig, create_model
from matformer_public.models import forward, frozen_config
from torch_geometric.data import Batch, Data

def metric_fixture():
    from mp_bulk_portable import test_worker, data
    row = dict(material_id="fixture", structure_SHA256="structure", raw_label=0.2, label=0.5)
    rows = [dict(row, material_id=str(i)) for i in range(393)]
    batches = [(SimpleNamespace(bulk_row=[i]), torch.tensor([i / 393])) for i in range(393)]
    model = torch.nn.Identity()
    with patch.object(data, "records", return_value=rows), patch.object(data, "loader", return_value=batches),          patch.object(data, "prepare", side_effect=lambda batch, device: (batch[1], batch[1])):
        identity, values = test_worker.infer(model, {}, "cpu")
    assert len(identity) == len(values) == 393 and identity[-1]["test_index"] == 392
    assert values == [float(batch[1][0]) for batch in batches]

def model_fixture():
    cfg = frozen_config()
    assert isinstance(DenseRadialControl(MatformerConfig(**cfg)), type(DenseRadialControl(cfg)))
    adapters = (("standard", lambda: StandardMatformer(MatformerConfig(**cfg))),
                ("jarvis_dr_original", lambda: DenseRadialControl(cfg)))
    edge = torch.tensor([[0, 1, 0, 0], [1, 0, 0, 0]])
    g = Data(x=torch.linspace(.01, 1., 184).reshape(2, 92), edge_index=edge,
             edge_attr=torch.tensor([[1., 0, 0], [-1., 0, 0], [0, 1., 0], [0, -1., 0]]))
    g.pilot_origin = torch.tensor([1, 1, 2, 3])
    g.pilot_image = torch.tensor([[0, 0, 0], [0, 0, 0], [0, 1, 0], [0, -1, 0]])
    g.pilot_physical = g.pilot_origin == 1
    g.pilot_geo = torch.zeros(4, 1)
    g.pilot_gate = torch.zeros(4)
    g.shuffle_id = torch.tensor([0])
    batch = Batch.from_data_list([g, g])
    outputs = []
    for recipe, adapter in adapters:
        torch.random.default_generator.manual_seed(123)
        a = adapter().eval()
        torch.random.default_generator.manual_seed(123)
        b = create_model(recipe, cfg, 123).eval()
        assert [(n,tuple(v.shape)) for n,v in a.named_parameters()] == [(n,tuple(v.shape)) for n,v in b.named_parameters()]
        assert all(torch.equal(a.state_dict()[n], weight) for n,weight in b.state_dict().items())
        b.load_state_dict(a.state_dict(), strict=True)
        pa, pb = forward(a, recipe, batch), forward(b, recipe, batch)
        assert torch.equal(pa, pb)
        pa.square().mean().backward()
        pb.square().mean().backward()
        for a_param,b_param in zip(a.parameters(),b.parameters()):
            if a_param.grad is None:
                assert b_param.grad is None
            else:
                assert torch.equal(a_param.grad, b_param.grad)
        outputs.append(pa)
    assert torch.equal(*outputs), "Zero-initialization baseline changed"

def run_fixture():
    with tempfile.TemporaryDirectory() as directory:
        d = Path(directory)
        checkpoint = d/"state.pt"
        checkpoint.write_bytes(b"synthetic identity, not a training checkpoint")
        write(d/"completed.json", {"ok":True})
        receipt = dict(dataset="mp_fe", model="dr", seed=42, checkpoint=checkpoint.name,
                       completion="completed.json", checkpoint_SHA256=sha(checkpoint),
                       completion_SHA256=sha(d/"completed.json"), selection="FINAL_EPOCH500", release_manifest_SHA256="synthetic")
        write(d/"PUBLICATION_RUN.json", receipt)
        assert completion(d, "mp_fe", "synthetic")[0] == receipt
        for dataset,digest in [("mp_bulk","synthetic"),("mp_fe","foreign")]:
            try:
                completion(d, dataset, digest)
            except ValueError:
                pass
            else:
                raise AssertionError("Foreign run passed")
        checkpoint.write_bytes(b"tampered")
        try:
            completion(d, "mp_fe", "synthetic")
        except ValueError:
            pass
        else:
            raise AssertionError("Tampered checkpoint passed")

def device_fixture():
    one = "0, GPU-aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa, 00000000:08:00.0"
    two = "1, GPU-bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb, 00000000:04:00.0"
    with patch("publication.interface.subprocess.check_output", return_value=one+"\n"+two):
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES":"1"}):
            assert device_binding("cuda:0")[0] == 0
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "GPU-bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb"}):
            assert device_binding("cuda:0")[0] == 1

if __name__ == "__main__":
    model_fixture()
    metric_fixture()
    run_fixture()
    device_fixture()
    assert not torch.cuda.is_initialized()
    print("PUBLICATION_CPU_FIXTURES_PASS")
