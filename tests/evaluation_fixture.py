"""CPU fixture only; no archives or formal labels are opened."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
from compare_historical_models import T, synthetic
from matformer_public import evaluate, models
net=models.make("standard",models.frozen_config(),123)
batch=synthetic()
graph=batch.to_data_list()[0]
rows=[(i,i,str(i),None,1+i/10) for i in range(65)]
norm=dict(mean=1.,std=2.)
r=list(evaluate.predicted(rows,net,"standard",norm,64,"cpu",lambda atoms,pos:graph))
assert len(r)==65 and r[-1]["test_row_id"]==64
assert all(evaluate.metrics(k,r,norm)["official"]["rmse"]>0 for k in ("jarvis_fe","mp_fe","jarvis_opt"))
assert not T.cuda.is_initialized()
print("CPU_EVALUATION_FIXTURE_PASS")
