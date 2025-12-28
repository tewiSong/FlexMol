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
        x = np.array(atom_features_list, dtype = np.int32)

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
            edge_index = np.array(edges_list, dtype = np.int32).T

            # data.edge_attr: Edge feature matrix with shape [num_edges, num_edge_features]
            edge_attr = np.array(edge_features_list, dtype = np.int32)

        else:   # mol has no bonds
            edge_index = np.empty((2, 0), dtype = np.int32)
            edge_attr = np.empty((0, num_bond_features), dtype = np.int32)

        # positions
        positions = mol.GetConformer().GetPositions()

        graph = dict()
        graph['edge_index'] = torch.from_numpy(edge_index).to(torch.int32)
        graph['edge_feat'] = torch.from_numpy(edge_attr).to(torch.int32)
        graph['node_feat'] = torch.from_numpy(x).to(torch.int32)
        graph['num_nodes'] = len(x)
        graph['position'] = positions

        return graph
    except:
        return None


import os
from conf_parser import Cfg

cfg = Cfg('run.yml')
sdf_path = cfg.preprocess_args.sdf_path
graph_pos_list = Chem.SDMolSupplier(sdf_path)
# print(len(graph_pos_list))



env_new = lmdb.open(
        cfg.preprocess_args.lmdb_path,
        subdir=False,
        readonly=False,
        lock=False,
        readahead=False,
        meminit=False,
        max_readers=1,
        map_size=int(10e12),
    )

txn_write = env_new.begin(write=True)

train_len = int(0.8 * len(graph_pos_list))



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
total_mols = len(graph_pos_list)
success_count = 0
failed_count = 0

print(f"Total molecules to process: {total_mols}")

for i, mol in tqdm(enumerate(graph_pos_list), total=total_mols, desc="Processing molecules"):

    

    graph = mol2graph(mol)

    if graph is None:
        failed_count += 1
        tqdm.write(f'None value at index {i} (failed: {failed_count})')
        continue

    edge_attr, edge_index, x = graph['edge_feat'], graph['edge_index'].to(torch.long), graph['node_feat']

    N = x.size(0)
    x = convert_to_single_emb(x)

    # node adj matrix [N, N] bool
    adj = torch.zeros([N, N], dtype=torch.bool)
    adj[edge_index[0, :], edge_index[1, :]] = True

    in_degree = adj.int().sum(dim=1).view(-1).to(torch.int32)
    # print(in_degree)

    if len(edge_attr.size()) == 1:
        edge_attr = edge_attr[:, None]
    attn_edge_type = torch.zeros([N, N, edge_attr.size(-1)], dtype=torch.int32)
    attn_edge_type[edge_index[0, :], edge_index[1, :]
                   ] = (convert_to_single_emb(edge_attr) + 1).to(torch.int32)

    shortest_path_result, path = algos.floyd_warshall(adj.numpy())

    max_dist = np.amax(shortest_path_result)
    edge_input = algos.gen_edge_input(max_dist, path, attn_edge_type.numpy())

    spatial_pos = torch.from_numpy((shortest_path_result)).int().to(torch.int32)
    attn_bias = torch.zeros(
        [N + 1, N + 1], dtype=torch.float)  # with graph token
    edge_input=torch.from_numpy(edge_input).int().to(torch.int32)

    atoms = mol.GetAtoms()
    atom_symbols = [atom.GetSymbol() for atom in atoms]
    
    smiles = Chem.MolToSmiles(mol)

    positions = np.array(graph['position'], dtype=np.float32)

    # Convert all integer tensors to int32 to reduce storage size
    lmdb_mol = pickle.dumps(
        {
        "atoms": atom_symbols,
        "coordinates": positions,
        "smi": smiles,
        "edge_index": edge_index.to(torch.int32),
        "edge_input": edge_input.to(torch.int32),
        "spatial_pos": spatial_pos.to(torch.int32),
        "in_degree": in_degree.to(torch.int32),
        "x": x.to(torch.int32)
        },
        protocol=-1,
        )

    txn_write.put(f"{i}".encode("ascii"), lmdb_mol)
    success_count += 1

    # Periodically commit and update progress
    if (i + 1) % 1000 == 0:
        txn_write.commit()
        txn_write = env_new.begin(write=True)

print(f"\nProcessing complete!")
print(f"  Successfully processed: {success_count}")
print(f"  Failed/Skipped: {failed_count}")
print(f"  Total: {success_count + failed_count}")

txn_write.commit()
env_new.close()

