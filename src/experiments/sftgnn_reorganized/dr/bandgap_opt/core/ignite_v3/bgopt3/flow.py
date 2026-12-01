"""Actual installed Ignite flow and original DataLoader settings."""
import torch
from torch.utils.data import Dataset,DataLoader
from torch_geometric.data import Batch
from ignite.engine import create_supervised_trainer,create_supervised_evaluator,Events
from ignite.metrics import MeanAbsoluteError,Loss
from .runtime import require

class Records(Dataset):
    def __init__(self,records):self.records=records
    def __len__(self):return len(self.records)
    def __getitem__(self,index):
        g,y,jid,raw,raw_pos=self.records[index]
        return g,y,dict(index=int(index),jid=jid,target=raw,raw_pos=raw_pos)
def collate(records):
    # Same model-used Batch.from_data_list and float32 normalized labels as
    # original collate_line_graph. Original duplicate line-graph batch is unused
    # in use_angle=False and is not materialized here; no input edges change.
    g=Batch.from_data_list([r[0] for r in records])
    y=torch.tensor([r[1] for r in records],dtype=torch.float32)
    return g,y,[r[2] for r in records]
def loader(records,partition):
    require(partition in ('train','validation','test'),'Unknown partition')
    return DataLoader(Records(records),batch_size=1 if partition=='test' else 64,
       shuffle=partition=='train',collate_fn=collate,drop_last=partition!='test',
       num_workers=10,pin_memory=False)
def prepare_batch(batch,device=None,non_blocking=False):
    return batch[0].to(device,non_blocking=non_blocking),batch[1].to(device,non_blocking=non_blocking)
def create_flow(model,optimizer,criterion,std,device):
    metrics={'loss':Loss(criterion),'mae':MeanAbsoluteError()*std,'neg_mae':-1.*MeanAbsoluteError()*std}
    trainer=create_supervised_trainer(model,optimizer,criterion,
                prepare_batch=prepare_batch,device=device,deterministic=True)
    evaluator=create_supervised_evaluator(model,metrics=metrics,prepare_batch=prepare_batch,device=device)
    train_evaluator=create_supervised_evaluator(model,
        metrics={'loss':Loss(criterion),'mae':MeanAbsoluteError()*std,'neg_mae':-1.*MeanAbsoluteError()*std},
        prepare_batch=prepare_batch,device=device)
    return trainer,evaluator,train_evaluator
def original_validation_mae(outputs,std):
    metric=MeanAbsoluteError()*std
    metric.reset()
    for pred,target in outputs:metric.update((pred,target))
    return float(metric.compute())
def original_test_metrics(normalized_pred,normalized_target,std):
    import numpy as np
    from sklearn.metrics import mean_absolute_error,mean_squared_error
    p=np.asarray(normalized_pred,dtype=float).reshape(-1);y=np.asarray(normalized_target,dtype=float).reshape(-1)
    require(p.shape==y.shape and len(p)>0 and np.isfinite(p).all() and np.isfinite(y).all(),'Invalid metric inputs')
    return dict(count=len(p),mae=float(mean_absolute_error(y,p)*std),
                rmse=float(mean_squared_error(y,p)**.5*std),units='eV')

def train_evaluation_due(epoch):
    return int(epoch)%20==0
