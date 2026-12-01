"""Independent manual MP FE launcher delegating to the unmodified frozen Ignite loop."""
import argparse
import fcntl
import json
import os
import shutil
from pathlib import Path
import sys

from .checkpoint import digest
from .paths import SRC

def protocol_inputs():
    return json.loads((SRC.parent/"configs/mp_fe/PORTABLE_TRAIN_INPUTS.json").read_text())

def input_plan(args):
    frozen=protocol_inputs()
    for role,path in (("train",args.train),("validation",args.validation)):
        if digest(path)!=frozen["input_SHA256"][role]:
            raise ValueError("Training-only partition identity mismatch: "+role)
    if args.seed not in frozen["seeds"][args.model]:
        raise ValueError("Seed/model is outside the supported frozen launcher")
    return frozen

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check",action="store_true")
    mode.add_argument("--train-single",action="store_true")
    mode.add_argument("--resume-single",action="store_true")
    parser.add_argument("--model",choices=("Matformer","DR"),required=True)
    parser.add_argument("--seed",type=int,required=True)
    parser.add_argument("--train",type=Path,required=True)
    parser.add_argument("--validation",type=Path,required=True)
    parser.add_argument("--run-dir",type=Path)
    parser.add_argument("--gpu-index",type=int)
    parser.add_argument("--gpu-uuid")
    parser.add_argument("--approve")
    args=parser.parse_args()
    f=input_plan(args)
    if args.check:
        print(json.dumps(dict(status="MP_FE_TRAIN_INPUTS_VERIFIED",CUDA=False,epochs=500,steps=937500,arm=args.model,seed=args.seed)))
        return
    if (args.approve!="START_FROZEN_MP_FE_SINGLE_TASK" or args.run_dir is None or args.gpu_index is None or not args.gpu_uuid):
        parser.error("Explicit single task approval and GPU/device identity required")
    raw=args.run_dir.expanduser()
    if raw.is_symlink():
        raise ValueError("Symlink run directory refused")
    run=raw.resolve()
    if SRC.parent==run or SRC.parent in run.parents:
        raise ValueError("Run output must be external to the source repository")
    if not run.parent.is_dir() or not args.resume_single and run.exists():
        raise ValueError("Use an unused run path and existing parent")
    os.environ.update(MATFORMER_OUTPUT_ROOT=str(run.parent),MATFORMER_GPU_UUID=args.gpu_uuid,
                      CUDA_VISIBLE_DEVICES=args.gpu_uuid,CUDA_DEVICE_ORDER="PCI_BUS_ID",PYTHONDONTWRITEBYTECODE="1")
    if shutil.disk_usage(run.parent).free < 2 * 1024**3:
        raise RuntimeError("Insufficient rolling-run reserve")
    from mp_bulk_portable.gpu import selected_device
    with selected_device(args.gpu_index,args.gpu_uuid):
        if not args.resume_single:
            run.mkdir()
        task=dict(task="FE",model=args.model,seed=args.seed)
        identity=run/"TASK_IDENTITY.json"
        code=SRC/"experiments/MP_FE_FiveTask_Batch32_v1"
        sources={str(p):digest(p) for p in sorted(SRC.rglob("*.py"))}
        record=dict(task=task,numeric_config=f,source_SHA256=sources)
        if args.resume_single:
            if json.loads(identity.read_text())!=record:
                raise ValueError("Existing run source or model identity differs")
        else:
            with identity.open("x") as stream:
                json.dump(record,stream,indent=2,allow_nan=False)
            (run/"normalization").mkdir()
            with (run/"normalization/FE.json").open("x") as stream:
                json.dump(f["normalization"]["FE"],stream,indent=2,allow_nan=False)
            with (run/"training_state.json").open("x") as stream:
                json.dump({"jobs":{}},stream)
            (run/"audit").mkdir()
            (run/"audit/COMPRESSED_CACHE_INDEX.json").write_text("{}")
        destination=run/"checkpoints"/f"FE_{args.model}_seed{args.seed}"
        if (destination/"TRAINING_COMPLETE.json").exists():
            raise ValueError("Completed checkpoint cannot resume")
        from mp_bulk_portable.common import make_temp
        tmp=make_temp()
        os.environ.update(TMPDIR=str(tmp),TMP=str(tmp),TEMP=str(tmp))
        import tempfile
        tempfile.tempdir=str(tmp)
        for name in ("XDG_CACHE_HOME","TORCH_HOME","CUDA_CACHE_PATH","TORCH_EXTENSIONS_DIR","MPLCONFIGDIR"):
            directory=run/"runtime"/name
            directory.mkdir(parents=True,exist_ok=True)
            os.environ[name]=str(directory)
        from mp_bulk_portable.guard import install
        install(run)
        # Top-level sibling imports are part of the original script layout.
        sys.path.insert(0,str(code))
        import common
        import models
        import train
        common.OUT=run.parent
        common.GPU=args.gpu_uuid
        if args.model=="DR" and args.seed==2025:
            from seed2025_supplement_v1.seed2025_dr_model import Pilot
            models.DR=Pilot
        import torch
        torch.set_num_threads(1)
        if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
            raise RuntimeError("Incorrect explicitly bound CUDA visibility")
        external={"train":str(args.train.resolve()),"validation":str(args.validation.resolve())}
        p=dict(batch_dir=str(run), model_config=f["model_config"],task_configs=f["task_configs"],
               shared_config=f["shared_config"],normalization=f["normalization"],
               workers=8, execution=f["execution"], authority={},code_hashes=sources,
               external_train_partitions=external,data_hashes={external[k]:x for k,x in f["input_SHA256"].items()},
               normalization_hashes={str(run/"normalization/FE.json"):digest(run/"normalization/FE.json")},
               split_source_hashes=f["split_source_hashes"],runtime_optimization="baseline")
        train.run(p,task,destination,device="cuda:0",epochs=500,resume=args.resume_single)

if __name__=="__main__":
    main()
