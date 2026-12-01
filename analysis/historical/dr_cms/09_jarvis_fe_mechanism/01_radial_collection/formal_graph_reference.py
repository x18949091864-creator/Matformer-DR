"""Exact original DR evaluator graph tensor conversion, only for sample verification."""
def graph(v,T):
 from torch_geometric.data import Data
 e=len(v['edge_attr'])
 return Data(x=T.tensor(v['x'],dtype=T.float32),edge_index=T.tensor(v['edge_index'],dtype=T.long),edge_attr=T.tensor(v['edge_attr'],dtype=T.float32),pilot_geo=T.zeros(e,1),pilot_gate=T.zeros(e),pilot_physical=T.tensor(v['origin'])==1,shuffle_id=T.tensor([v['raw_pos']],dtype=T.long))
