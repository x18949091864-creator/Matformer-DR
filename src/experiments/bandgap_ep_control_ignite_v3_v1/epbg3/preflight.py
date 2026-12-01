"""CPU-only protocol admission inspection; no model/device import."""
import argparse,json,os,sys
from .runtime import *
def main():
    p=argparse.ArgumentParser();p.add_argument('--training-seed',type=int,choices=SEEDS,required=True)
    a=p.parse_args()
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='-1','CPU-only preflight')
    s=verify_sources();r=validate_full_cpu_report(CPU_RECEIPT);m,split=verify_cache()
    group=group_id(ARM,a.training_seed);space=require_space(group)
    require('torch' not in sys.modules,'Preflight must stop before model/device import')
    print(json.dumps(dict(status='CPU_PREFLIGHT_PASS_AWAITING_USER_CONFIRMATION',arm=ARM,training_seed=a.training_seed,
       split_seed=123,target=TARGET,epochs=300,batch_size=64,total_steps=208800,
       normalization=split['normalization'],CPU_receipt=str(CPU_RECEIPT),space=space,
       source_record=s,GPU_probed=False,model_imported=False,train_called=False,Test_called=False),indent=2))
if __name__=='__main__':main()
