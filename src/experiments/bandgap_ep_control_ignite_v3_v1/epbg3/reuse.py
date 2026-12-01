"""SHA-bound AST reuse; no rewritten optimizer, data loader or training loop."""
import ast,copy,hashlib
from .runtime import DR,require,digest,verify_sources
REPLACEMENTS={
 'dr':'ep_control',
 'bandgap_OPT300_Ignite_final_epoch_storage_v3':'ep_bandgap_OPT300_Ignite_final_epoch_storage_v1',
 'BANDGAP_OPT_IGNITE_300':'EP_BANDGAP_OPT_IGNITE_300',
 'OPT300_IGNITE_CPU':'EP_OPT300_IGNITE_CPU',
 'radial_data_gradient_max':'endpoint_product_data_gradient_max',
}
def dump(tree):return ast.dump(tree,include_attributes=False)
class IdentityOnly(ast.NodeTransformer):
    def visit_Constant(self,node):
        if isinstance(node.value,str) and node.value in REPLACEMENTS:
            return ast.copy_location(ast.Constant(REPLACEMENTS[node.value]),node)
        return node
    def visit_keyword(self,node):
        if node.arg=='radial_data_gradient_max':node.arg='endpoint_product_data_gradient_max'
        return self.generic_visit(node)
    def visit_Tuple(self,node):
        if isinstance(node,ast.Tuple) and len(node.elts)==2 and all(isinstance(v,ast.Constant) for v in node.elts) and [v.value for v in node.elts]==['dr','a0']:
            return ast.copy_location(ast.Tuple(elts=[ast.Constant('ep_control')],ctx=copy.deepcopy(node.ctx)),node)
        return self.generic_visit(node)
def audit(name):
    require(name in ('training.py','rolling.py','run_train.py','evaluate.py'),'Unreviewed reuse module')
    verify_sources()
    path=DR.CODE/'bgopt3'/name
    original=ast.parse(path.read_text())
    changed=ast.fix_missing_locations(IdentityOnly().visit(copy.deepcopy(original)))
    # Independent inverse proof for training/storage: changes are only whitelisted constants.
    if name in ('training.py','rolling.py','evaluate.py'):
        inverse={v:k for k,v in REPLACEMENTS.items()}
        class Reverse(ast.NodeTransformer):
            def visit_keyword(self,n):
                if n.arg=='endpoint_product_data_gradient_max':n.arg='radial_data_gradient_max'
                return self.generic_visit(n)
            def visit_Constant(self,n):
                if isinstance(n.value,str) and n.value in inverse:return ast.copy_location(ast.Constant(inverse[n.value]),n)
                return n
        restored=Reverse().visit(copy.deepcopy(changed))
        require(dump(restored)==dump(original),'Unexpected executable AST change')
    else:
        class ParserOnly(ast.NodeTransformer):
            def visit_Tuple(self,n):
                if len(n.elts)==2 and all(isinstance(v,ast.Constant) for v in n.elts) and [v.value for v in n.elts]==['dr','a0']:
                    return ast.Tuple(elts=[ast.Constant('dr')],ctx=n.ctx)
                return self.generic_visit(n)
        inverse={v:k for k,v in REPLACEMENTS.items()}
        class Reverse(ast.NodeTransformer):
            def visit_keyword(self,n):
                if n.arg=='endpoint_product_data_gradient_max':n.arg='radial_data_gradient_max'
                return self.generic_visit(n)
            def visit_Constant(self,n):
                if isinstance(n.value,str) and n.value in inverse:return ast.copy_location(ast.Constant(inverse[n.value]),n)
                return n
        require(dump(Reverse().visit(copy.deepcopy(changed)))==dump(ParserOnly().visit(copy.deepcopy(original))),'Unreviewed CLI change')
    return changed,dict(parent=str(path),parent_sha256=digest(path),derived_AST_sha256=hashlib.sha256(dump(changed).encode()).hexdigest(),
      allowed_constant_replacements=REPLACEMENTS,only_EP_arm_in_CLI=name=='run_train.py',inverse_AST_proof=True)
def populate(namespace,name):
    tree,facts=audit(name);namespace['DERIVATION_AUDIT']=facts
    exec(compile(tree,facts['parent'],'exec'),namespace)
