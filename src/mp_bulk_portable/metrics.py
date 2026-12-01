"""FINAL_EPOCH500 only, explicit separate Test process; no optimizer is instantiated."""
import argparse,time,math,csv,os
import numpy as np,torch as T
from sklearn.metrics import mean_absolute_error
from .common import *
from . import data,state
def metric_arrays(target_norm,pred_norm,std,raw_targets=None):
 require(len(target_norm)==len(pred_norm)>0,'Metric count mismatch')
 y=np.asarray(target_norm,dtype=np.float64);p=np.asarray(pred_norm,dtype=np.float64)
 require(np.isfinite(y).all() and np.isfinite(p).all(),'Nonfinite evaluation arrays')
 mae=float(mean_absolute_error(y,p)*std)
 rmse=float(np.sqrt(np.mean(np.square(y-p)))*std)
 independent=math.fsum(abs(float(a)-float(b)) for a,b in zip(y,p))/len(y)*std
 require(abs(mae-independent)<1e-12,'Independent metric recomputation differs')
 return dict(count=len(y),MAE=mae,RMSE=rmse,unit='log10(GPa)',metric_rule='Exact original normalized float32 exported arrays ->sklearn float64 MAE times training std; RMSE same normalized-space aggregation',independent_MAE_difference=mae-independent)
