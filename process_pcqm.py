from ogb.utils.features import (atom_to_feature_vector, bond_to_feature_vector)
from rdkit import Chem
import numpy as np
from tqdm import tqdm
import lmdb
import numpy as np
import os
import pickle
import torch
import algos

@torch.jit.script
def convert_to_single_emb(x, offset :int = 50):
    feature_num = x.size(1) if len(x.size()) > 1 else 1
    feature_offset = 1 + \
        torch.arange(0, feature_num * offset, offset, dtype=torch.long)

    x = x + feature_offset
    return x


def mol2graph(mol):
    try:

        # atoms
        atom_features_list = []
        for atom in mol.GetAtoms():
            atom_features_list.append(atom_to_feature_vector(atom))
        x = np.array(atom_features_list, dtype = np.int64)

        # bonds
        num_bond_features = 3  # bond type, bond stereo, is_conjugated
        if len(mol.GetBonds()) > 0: # mol has bonds
            edges_list = []
            edge_features_list = []
            for bond in mol.GetBonds():
                i = bond.GetBeginAtomIdx()
                j = bond.GetEndAtomIdx()
             

                edge_feature = bond_to_feature_vector(bond)

                # add edges in both directions
                edges_list.append((i, j))
                edge_features_list.append(edge_feature)
                edges_list.append((j, i))
                edge_features_list.append(edge_feature)

            # data.edge_index: Graph connectivity in COO format with shape [2, num_edges]
            edge_index = np.array(edges_list, dtype = np.int64).T

            # data.edge_attr: Edge feature matrix with shape [num_edges, num_edge_features]
            edge_attr = np.array(edge_features_list, dtype = np.int64)

        else:   # mol has no bonds
            edge_index = np.empty((2, 0), dtype = np.int64)
            edge_attr = np.empty((0, num_bond_features), dtype = np.int64)

        # positions
        positions = mol.GetConformer().GetPositions()

        graph = dict()
        graph['edge_index'] = torch.from_numpy(edge_index).to(torch.int64)
        graph['edge_feat'] = torch.from_numpy(edge_attr).to(torch.int64)
        graph['node_feat'] = torch.from_numpy(x).to(torch.int64)
        graph['num_nodes'] = len(x)
        graph['position'] = positions

        return graph
    except:
        return None


graph_pos_list = Chem.SDMolSupplier('pcqm4m-v2-train.sdf')
# print(len(graph_pos_list))



env_new = lmdb.open(
        'pcqm_nf.lmdb',
        subdir=False,
        readonly=False,
        lock=False,
        readahead=False,
        meminit=False,
        max_readers=1,
        map_size=int(10e12),
    )

# env_new_valid = lmdb.open(
#         'pcqm4m_wh_valid.lmdb',
#         subdir=False,
#         readonly=False,
#         lock=False,
#         readahead=False,
#         meminit=False,
#         max_readers=1,
#         map_size=int(10e9),
#     )
txn_write = env_new.begin(write=True)
# txn_write_valid = env_new_valid.begin(write=True)

train_len = int(0.8 * len(graph_pos_list))
valid = 0
failed = 0
have_h = 0


# with open("/home/stw/dataset/unimol_pretrain/dict.txt", "r") as f:
#     dictionary_data = f.read().splitlines()

# # 将 TXT 数据转换为字典
# dictionary = {}
# i = 0
# for line in dictionary_data:
#     value = line.split()
#     dictionary[value] = i
#     i += 1

def pad_3d_unsqueeze(x, padlen1, padlen2, padlen3):
    x = x + 1
    xlen1, xlen2, xlen3, xlen4 = x.size()
    if xlen1 < padlen1 or xlen2 < padlen2 or xlen3 < padlen3:
        new_x = x.new_zeros([padlen1, padlen2, padlen3, xlen4], dtype=x.dtype)
        new_x[:xlen1, :xlen2, :xlen3, :] = x
        x = new_x
    return x.unsqueeze(0)

edge_input_list = []
xs = []

feat_max = 0
for i, mol in tqdm(enumerate(graph_pos_list)):
    # print(i)
    # if i == 2000:
    #     break
    

    graph = mol2graph(mol)

    edge_attr, edge_index, x = graph['edge_feat'], graph['edge_index'].to(torch.int64), graph['node_feat']

    # 
    # if feat_max < x.max():
    #     feat_max = x.max()
    #     print(feat_max)
    # print(edge_attr)
    N = x.size(0)
    x = convert_to_single_emb(x)

    # node adj matrix [N, N] bool
    adj = torch.zeros([N, N], dtype=torch.bool)
    adj[edge_index[0, :], edge_index[1, :]] = True

    in_degree = adj.long().sum(dim=1).view(-1)
    # print(in_degree)

    if len(edge_attr.size()) == 1:
        edge_attr = edge_attr[:, None]
    attn_edge_type = torch.zeros([N, N, edge_attr.size(-1)], dtype=torch.long)
    attn_edge_type[edge_index[0, :], edge_index[1, :]
                   ] = convert_to_single_emb(edge_attr) + 1

    shortest_path_result, path = algos.floyd_warshall(adj.numpy())

    max_dist = np.amax(shortest_path_result)
    edge_input = algos.gen_edge_input(max_dist, path, attn_edge_type.numpy())

    spatial_pos = torch.from_numpy((shortest_path_result)).long()
    attn_bias = torch.zeros(
        [N + 1, N + 1], dtype=torch.float)  # with graph token
    edge_input=torch.from_numpy(edge_input).long()

    if graph is not None:
   
        atoms = mol.GetAtoms()
        atom_symbols = [atom.GetSymbol() for atom in atoms]
        
        smiles = Chem.MolToSmiles(mol)
    
        positions = np.array(graph['position'], dtype=np.float32)



        lmdb_mol = pickle.dumps(
            {
            "atoms": atom_symbols,
            "coordinates": positions,
            "smi": smiles,
            "edge_index": edge_index,
            "edge_input": edge_input,
            "spatial_pos": spatial_pos,
            "in_degree": in_degree,
            "x": x
            },
            protocol=-1,
            )
        # if i < train_len:
        txn_write.put(f"{i}".encode("ascii"), lmdb_mol)
        # else:
        # txn_write_valid.put(f"{i}".encode("ascii"), lmdb_mol)
        valid += 1
    else:
        print('None value')

# for i in range(train_len, len(graph_pos_list)):
#     print(i)
#     mol = graph_pos_list[i]
   
#     atoms = mol.GetAtoms()
#     atom_symbols = [atom.GetSymbol() for atom in atoms]
    
#     smiles = Chem.MolToSmiles(mol)
   
#     positions = np.array(mol.GetConformer().GetPositions(), dtype=np.float32)
#     positions_np = positions

#     try:
#         lmdb_mol = pickle.dumps(
#             {
#                 "atoms": atom_symbols,
#                 "coordinates": positions_np,
#                 "smi": smiles,
#             },
#             protocol=-1,
#         )
#     except (pickle.PicklingError, MemoryError, RecursionError) as e:
#         print(f"Error pickling data: {e}")
#         lmdb_mol = None
#         failed += 1

#     if lmdb_mol is not None:
#         txn_write_valid.put(f"{i}".encode("ascii"), lmdb_mol)
#         valid += 1

# max_dist = max(i.size(-2) for i in edge_input_list)
# max_node_num = max(i.size(0) for i in xs)
# edge_input = torch.cat([pad_3d_unsqueeze(
#         i, max_node_num, max_node_num, max_dist) for i in edge_input_list])

# print(edge_input)
# print(edge_input.shape)
    

txn_write.commit()
env_new.close()



# txn_write_valid.commit()
# env_new_valid.close()

print(valid)
print(failed)
print(have_h)