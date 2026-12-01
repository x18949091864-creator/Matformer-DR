"""Identical finite-value predicate; optional consolidation of host synchronizations."""
import math
def check(T,model,loss,variant):
 if variant=='baseline':
  ok=math.isfinite(float(loss)) and all(v.grad is None or bool(T.isfinite(v.grad).all()) for v in model.parameters())
 elif variant=='fused_finite_check':
  flags=[T.isfinite(v.grad).all() for v in model.parameters() if v.grad is not None]
  ok=math.isfinite(float(loss)) and (not flags or bool(T.stack(flags).all()))
 else:raise RuntimeError('Unknown runtime optimization '+variant)
 if not ok:raise RuntimeError('Nonfinite training step; epoch uncommitted')
def self_test(T):
 m=T.nn.Linear(3,2);m(T.ones(4,3)).square().mean().backward()
 original={k:v.grad.clone() for k,v in m.named_parameters()}
 for variant in ['baseline','fused_finite_check']:check(T,m,1.,variant)
 assert all(T.equal(v.grad,original[k]) for k,v in m.named_parameters())
 with T.no_grad():next(m.parameters()).grad.flatten()[0]=float('nan')
 refused=[]
 for variant in ['baseline','fused_finite_check']:
  try:check(T,m,1.,variant)
  except RuntimeError:refused.append(variant)
 assert len(refused)==2
 return dict(status='PASS',finite_and_NaN_predicates_equal=True,gradients_not_modified=True)
