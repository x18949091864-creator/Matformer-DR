"""Target-UUID-only NVML boundary checks. No index/global polling or GPU0 dependency."""
import ctypes as C,os,uuid
from common import *
class Process(C.Structure):
 _fields_=[('pid',C.c_uint),('usedGpuMemory',C.c_ulonglong),('gpuInstanceId',C.c_uint),('computeInstanceId',C.c_uint)]
class Memory(C.Structure):_fields_=[('total',C.c_ulonglong),('free',C.c_ulonglong),('used',C.c_ulonglong)]
def boundary(allow_pid=None):
 need(os.environ.get('CUDA_VISIBLE_DEVICES')==GPU,'UUID-only visibility required')
 lib=C.CDLL('libnvidia-ml.so.1')
 def call(name,*args):
  code=getattr(lib,name)(*args);need(code==0,'GPU1 '+name+' failed NVML code '+str(code))
 call('nvmlInit_v2')
 try:
  handle=C.c_void_p();call('nvmlDeviceGetHandleByUUID',GPU.encode(),C.byref(handle))
  actual=C.create_string_buffer(96);call('nvmlDeviceGetUUID',handle,actual,96);need(actual.value.decode()==GPU,'UUID mismatch')
  index=C.c_uint();call('nvmlDeviceGetIndex',handle,C.byref(index))
  # UUID, not volatile enumeration index, is the hardware authority after GPU0 loss.
  name=C.create_string_buffer(96);call('nvmlDeviceGetName',handle,name,96)
  driver=C.create_string_buffer(96);call('nvmlSystemGetDriverVersion',driver,96)
  memory=Memory();call('nvmlDeviceGetMemoryInfo',handle,C.byref(memory))
  n=C.c_uint(256);procs=(Process*256)();call('nvmlDeviceGetComputeRunningProcesses_v2',handle,C.byref(n),procs)
  pids=[int(procs[i].pid) for i in range(n.value)]
  need(not [pid for pid in pids if pid!=allow_pid],'GPU1 occupied '+str(pids)+'; no processes killed')
  return dict(uuid=GPU,NVML_index=index.value,name=name.value.decode(),driver=driver.value.decode(),memory={k:int(getattr(memory,k)) for k in ['total','free','used']},compute_pids=pids,other_GPU_queried=False)
 finally:lib.nvmlShutdown()
def verify_context(T):
 need(T.cuda.device_count()==1,'Expected exactly one visible device')
 token=T.empty(1,device='cuda:0');T.cuda.synchronize()
 lib=C.CDLL('libcuda.so.1');dev=C.c_int();need(lib.cuCtxGetDevice(C.byref(dev))==0,'No actual CUDA context')
 value=(C.c_ubyte*16)();need(lib.cuDeviceGetUuid(C.byref(value),dev)==0,'Cannot resolve active CUDA UUID')
 actual='GPU-'+str(uuid.UUID(bytes=bytes(value)));need(actual==GPU,'Active CUDA device is wrong '+actual)
 info=boundary(allow_pid=os.getpid());info.update(pid=os.getpid(),mapped_device='cuda:0',actual_context_uuid=actual,properties=str(T.cuda.get_device_properties(0)))
 del token
 return info
