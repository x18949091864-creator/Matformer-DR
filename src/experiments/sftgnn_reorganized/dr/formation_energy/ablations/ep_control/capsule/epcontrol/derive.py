"""Reuse frozen logic with explicit identity-only AST adaptations, never edit it.

No copied training loop: each import reads and SHA-verifies the frozen module,
adapts the declared arm/scope/receipt labels, then compiles it in THIS package.
"""
import ast,copy,hashlib
from .runtime import ROOT,read_json,CODE,digest,require,verify_sources

REPLACEMENTS={
 'ppaic_multiseed_paired_rolling_v1':'ppaic_ep_control_epoch_v1',
 'MULTISEED_ORIGINAL_500':'EP_CONTROL_ORIGINAL_500',
 'CPU_ACCEPTANCE_ONLY':'EP_CONTROL_CPU_ACCEPTANCE_ONLY',
 'PASS_MULTISEED_EVALUATION':'PASS_EP_CONTROL_EVALUATION',
 'Only four declared seed/model groups; A0 forbidden':'Only three EP-Control seeds; original models forbidden',
 'MASK only:20480 allocated weights lose data gradients; effective capacity is not fully matched':'EP-Control:direct z replaced by endpoint product; capacity upper bound matched, function class equality unproven',
}

class Adapt(ast.NodeTransformer):
    def visit_Constant(self,node):
        if isinstance(node.value,str) and node.value in REPLACEMENTS:
            return ast.copy_location(ast.Constant(REPLACEMENTS[node.value]),node)
        return node
    def visit_Tuple(self,node):
        self.generic_visit(node)
        values=[x.value for x in node.elts if isinstance(x,ast.Constant)]
        if values==['dr','mask'] and len(values)==len(node.elts):node.elts=[ast.Constant('ep_control')]
        if values==[42,3407] and len(values)==len(node.elts):node.elts=[ast.Constant(123),ast.Constant(42),ast.Constant(3407)]
        return node
    def visit_keyword(self,node):
        self.generic_visit(node)
        if node.arg=='radial_data_gradient_max':node.arg='replacement_data_gradient_max'
        return node
    def visit_Call(self,node):
        self.generic_visit(node)
        if isinstance(node.func,ast.Name) and node.func.id=='dict' and any(k.arg=='initial_model_sha256' for k in node.keywords):
            node.keywords.extend([ast.keyword(arg='control_id',value=ast.Constant('DR-EndpointProduct-NoDirectRadial-v1')),
                ast.keyword(arg='input_transform',value=ast.Constant('h_i_times_h_j_no_direct_z_v1'))])
        return node

def dump(node):return ast.dump(node,include_attributes=False)
def derived(name):
    verify_sources();p=ROOT/'ppaic_s1_full/multiseed'/name
    m=read_json(CODE/'SOURCE_MANIFEST.json')
    require(digest(p)==m['frozen_files'][str(p)],'Frozen core SHA mismatch')
    original=ast.parse(p.read_text());changed=ast.fix_missing_locations(Adapt().visit(copy.deepcopy(original)))
    # The local CLI wrapper owns authorization/locking; never execute a frozen
    # module's __main__ guard while populating our module namespace.
    changed.body=[x for x in changed.body if not (isinstance(x,ast.If) and isinstance(x.test,ast.Compare)
        and isinstance(x.test.left,ast.Name) and x.test.left.id=='__name__')]
    facts={}
    if name=='training.py':
        for fn in ('batch','evaluate'):
            a=next(x for x in ast.walk(original) if isinstance(x,ast.FunctionDef) and x.name==fn)
            b=next(x for x in ast.walk(changed) if isinstance(x,ast.FunctionDef) and x.name==fn)
            require(dump(a)==dump(b),'Unexpected '+fn+' computation change');facts[fn+'_AST_unchanged']=True
        for target in ('optimizer','scheduler','generator','criterion','steps_per_epoch'):
            def find(tree):return next(x for x in ast.walk(tree) if isinstance(x,ast.Assign) and any(isinstance(t,ast.Name) and t.id==target for t in x.targets))
            require(dump(find(original))==dump(find(changed)),'Optimizer/schedule construction changed');facts[target+'_AST_unchanged']=True
        def loop(tree):return next(x for x in ast.walk(tree) if isinstance(x,ast.For) and isinstance(x.target,ast.Name) and x.target.id=='epoch')
        normalized=copy.deepcopy(loop(changed))
        for x in ast.walk(normalized):
            if isinstance(x,ast.keyword) and x.arg=='replacement_data_gradient_max':x.arg='radial_data_gradient_max'
        require(dump(loop(original))==dump(normalized),'Epoch/forward/backward/update/commit logic changed');facts['epoch_loop_unchanged_except_gradient_label']=True
    if name=='rolling.py':
        a=[x for x in original.body if isinstance(x,(ast.FunctionDef,ast.Import,ast.ImportFrom))]
        b=[x for x in changed.body if isinstance(x,(ast.FunctionDef,ast.Import,ast.ImportFrom))]
        require([dump(x) for x in a]==[dump(x) for x in b],'Commit/resume/GC function changed');facts['all_commit_resume_functions_unchanged']=True
    if name=='evaluate.py':
        for fn in ('metrics','validate_predictions','graph_record','infer_stream'):
            a=next(x for x in original.body if isinstance(x,ast.FunctionDef) and x.name==fn)
            b=next(x for x in changed.body if isinstance(x,ast.FunctionDef) and x.name==fn)
            require(dump(a)==dump(b),'Evaluation numerical helper changed');facts[fn+'_AST_unchanged']=True
    return changed,dict(parent_file=str(p),parent_sha256=digest(p),derived_ast_sha256=hashlib.sha256(dump(changed).encode()).hexdigest(),checks=facts)

def populate(namespace,name):
    tree,facts=derived(name);namespace['DERIVATION_AUDIT']=facts
    exec(compile(tree,facts['parent_file'],'exec'),namespace)
