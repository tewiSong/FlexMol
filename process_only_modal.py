import argparse
import os
import sys
import lmdb
import pickle
import random
from typing import Tuple, List, Dict, Any

import numpy as np
import torch
from rdkit import Chem
from ogb.utils.features import atom_to_feature_vector, bond_to_feature_vector
from tqdm import tqdm

import algos


@torch.jit.script
def convert_to_single_emb(x, offset: int = 50):
    """Map multi-field categorical features to a single index space with offsets."""
    feature_num = x.size(1) if len(x.size()) > 1 else 1
    feature_offset = 1 + torch.arange(0, feature_num * offset, offset, dtype=torch.long)
    x = x + feature_offset
    return x


def parse_scale(scale: str, total: int) -> int:
    """Parse human-readable scale like '2m', '500k', or raw integer string."""
    s = scale.lower().strip()
    if s.endswith('m'):
        n = int(float(s[:-1]) * 1_000_000)
    elif s.endswith('k'):
        n = int(float(s[:-1]) * 1_000)
    else:
        try:
            n = int(s)
        except ValueError:
            n = 2_000_000
    return min(n, total)


def lmdb_count(env: lmdb.Environment) -> int:
    """Fast count of entries in LMDB without scanning all keys."""
    try:
        stat = env.stat()
        return int(stat.get('entries', 0))
    except Exception:
        # Fallback: conservative 0, caller handles
        return 0

def list_lmdb_keys_fast(env: lmdb.Environment) -> List[bytes]:
    """Collect all keys in LMDB without loading values (fast, low IO).
    Returns a list of raw keys (bytes).
    """
    keys: List[bytes] = []
    with env.begin() as txn:
        cur = txn.cursor()
        for k in cur.iternext(keys=True, values=False):
            keys.append(k)
    return keys


def split_indices(indices: List[int], valid_ratio: float = 0.01, seed: int = 1) -> Tuple[List[int], List[int]]:
    random.Random(seed).shuffle(indices)
    n_valid = max(1, int(len(indices) * valid_ratio))
    valid_idx = indices[:n_valid]
    train_idx = indices[n_valid:]
    return train_idx, valid_idx


def ensure_atoms_from_smi(smi: str) -> List[int]:
    """Return list of atomic numbers from SMILES."""
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return []
    return [atom.GetAtomicNum() for atom in mol.GetAtoms()]


def mol2graph_from_smiles(smi: str) -> Dict[str, Any]:
    """Build 2D graph features from SMILES (no 3D info).

    Returns a dict with keys: x (node features), edge_input, spatial_pos,
    in_degree, edge_index, atoms (atomic numbers), smi.
    """
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return {}

    # Atoms
    atom_features_list = [atom_to_feature_vector(atom) for atom in mol.GetAtoms()]
    x = torch.tensor(np.array(atom_features_list, dtype=np.int32))

    # Edges
    num_bond_features = 3
    if mol.GetNumBonds() > 0:
        edges_list = []
        edge_features_list = []
        for bond in mol.GetBonds():
            i = bond.GetBeginAtomIdx()
            j = bond.GetEndAtomIdx()
            edge_feature = bond_to_feature_vector(bond)
            edges_list.append((i, j))
            edge_features_list.append(edge_feature)
            edges_list.append((j, i))
            edge_features_list.append(edge_feature)
        edge_index = np.array(edges_list, dtype=np.int32).T
        edge_attr = np.array(edge_features_list, dtype=np.int32)
    else:
        edge_index = np.empty((2, 0), dtype=np.int32)
        edge_attr = np.empty((0, num_bond_features), dtype=np.int32)

    # 2D features (SPD, edge_input)
    N = x.shape[0]
    x_token = convert_to_single_emb(x)
    edge_index_t = torch.from_numpy(edge_index).to(torch.int32)

    adj = torch.zeros([N, N], dtype=torch.bool)
    if edge_index_t.numel() > 0:
        adj[edge_index_t[0, :].long(), edge_index_t[1, :].long()] = True

    in_degree = adj.int().sum(dim=1).view(-1).to(torch.int32)
    if edge_attr.ndim == 1:
        edge_attr = edge_attr[:, None]
    attn_edge_type = torch.zeros([N, N, edge_attr.shape[-1]], dtype=torch.int32)
    if edge_index_t.numel() > 0:
        attn_edge_type[edge_index_t[0, :].long(), edge_index_t[1, :].long()] = (
            convert_to_single_emb(torch.from_numpy(edge_attr)).to(torch.int32) + 1
        )

    shortest_path_result, path = algos.floyd_warshall(adj.numpy())
    max_dist = int(np.amax(shortest_path_result)) if N > 0 else 0
    edge_input = algos.gen_edge_input(max_dist, path, attn_edge_type.numpy())

    spatial_pos = torch.from_numpy(shortest_path_result).int().to(torch.int32)
    edge_input_t = torch.from_numpy(edge_input).int().to(torch.int32)

    atoms = [atom.GetAtomicNum() for atom in mol.GetAtoms()]

    return {
        'smi': smi,
        'atoms': np.array(atoms, dtype=np.int32),
        'x': x_token.to(torch.int32),
        'edge_input': edge_input_t,
        'spatial_pos': spatial_pos,
        'in_degree': in_degree,
        'edge_index': edge_index_t,
    }


def write_lmdb(path: str, records: List[Dict[str, Any]], commit_every: int = 10000):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    env = lmdb.open(
        path,
        subdir=False,
        readonly=False,
        lock=False,
        readahead=False,
        meminit=False,
        max_readers=1,
        map_size=int(10e12),
    )
    txn = env.begin(write=True)
    try:
        for i, rec in enumerate(tqdm(records, desc=f"Writing {os.path.basename(path)}", unit="rec")):
            txn.put(str(i).encode('ascii'), pickle.dumps(rec, protocol=-1))
            if (i + 1) % commit_every == 0:
                txn.commit()
                txn = env.begin(write=True)
        txn.commit()
    finally:
        env.sync()
        env.close()


def main():
    parser = argparse.ArgumentParser(description='Build only2d/only3d LMDB datasets from ligands LMDB')
    parser.add_argument('--source', type=str, default=None, help='Deprecated: single source LMDB path (will be used as --source-train)')
    parser.add_argument('--source-train', type=str, default='dataset/train.lmdb', help='Source train LMDB path or directory containing train.lmdb')
    parser.add_argument('--source-valid', type=str, default='dataset/valid.lmdb', help='Source valid LMDB path or directory containing valid.lmdb')
    parser.add_argument('--modes', type=str, default='both', choices=['only2d', 'only3d', 'both'], help='Which datasets to build')
    parser.add_argument('--scale', type=str, default='2m', help="Dataset scale: e.g., '2m', '1m', '500k', or an integer")
    parser.add_argument('--valid_ratio', type=float, default=0.01, help='Validation split ratio')
    parser.add_argument('--seed', type=int, default=1, help='Random seed for sampling')
    parser.add_argument('--commit-every', type=int, default=10000, help='LMDB commit interval')
    parser.add_argument('--output-root', type=str, default='dataset', help='Output root dir for only2d/only3d datasets')
    args = parser.parse_args()

    # Normalize source paths
    if args.source and not args.source_train:
        args.source_train = args.source
    # If given a directory, attach train/valid filenames
    def resolve_path(p: str, is_train: bool) -> tuple[str, list[str]]:
        """Resolve user-supplied path. If directory, try common subpaths."""
        if os.path.isdir(p):
            cands = [
                os.path.join(p, 'train.lmdb' if is_train else 'valid.lmdb'),
                os.path.join(p, 'ligands', 'train.lmdb' if is_train else 'ligands/valid.lmdb'),
            ]
            # fix the second candidate path for valid
            cands[1] = os.path.join(p, 'ligands', 'train.lmdb' if is_train else 'valid.lmdb')
            for c in cands:
                if os.path.exists(c):
                    return c, cands
            # return first candidate to surface helpful error
            return cands[0], cands
        else:
            return p, [p]

    src_train_path, train_cands = resolve_path(args.source_train, True)
    src_valid_path, valid_cands = resolve_path(args.source_valid, False)

    if not os.path.exists(src_train_path):
        print('Error: train source not found. Tried:')
        for c in train_cands:
            print(f'  - {c}')
        sys.exit(1)
    if not os.path.exists(src_valid_path):
        print('Warning: valid source not found. Tried:')
        for c in valid_cands:
            print(f'  - {c}')
        print('Will split validation from train indices.')
        src_valid_path = None

    print(f"Opening train LMDB: {src_train_path}")
    sys.stdout.flush()
    src_env_train = lmdb.open(src_train_path, subdir=False, readonly=True, lock=False, readahead=False, meminit=False, max_readers=1)
    total_train = lmdb_count(src_env_train)
    if total_train == 0:
        print(f'No records found in {src_train_path}')
        return
    n_samples = parse_scale(args.scale, total_train)
    rnd = random.Random(args.seed)
    chosen_indices = set(rnd.sample(range(total_train), n_samples)) if n_samples < total_train else set(range(total_train))

    if src_valid_path:
        print(f"Opening valid LMDB: {src_valid_path}")
        src_env_valid = lmdb.open(src_valid_path, subdir=False, readonly=True, lock=False, readahead=False, meminit=False, max_readers=1)
        total_valid = lmdb_count(src_env_valid)
        print(f"Total train: {total_train} | Selected train: {len(chosen_indices)} | Total valid: {total_valid}")
    else:
        train_idx, valid_idx = split_indices(list(chosen_indices), valid_ratio=args.valid_ratio, seed=args.seed)
        chosen_indices = set(train_idx)
        total_valid = len(valid_idx)
        print(f"Total train: {total_train} | Selected train: {len(chosen_indices)} | Split valid: {total_valid}")
    print(f"Modes: {args.modes}")
    sys.stdout.flush()

    def read_records_by_indices(env: lmdb.Environment, all_keys: List[bytes], indices: List[int], desc: str) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        with env.begin() as txn:
            for idx in tqdm(indices, desc=desc, unit="rec"):
                key = all_keys[idx]
                buf = txn.get(key)
                if not buf:
                    continue
                try:
                    rec = pickle.loads(buf)
                except Exception:
                    continue
                out.append(rec)
        return out

    # Build only3d LMDB by slicing and writing minimal required fields
    if args.modes in ('only3d', 'both'):
        def to_3d_minimal(recs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
            out = []
            for r in recs:
                smi = r.get('smi')
                atoms = r.get('atoms')
                coords = r.get('coordinates')
                if atoms is None and smi is not None:
                    atoms = np.array(ensure_atoms_from_smi(smi), dtype=np.int32)
                if smi is None or atoms is None or coords is None:
                    continue
                out.append({'smi': smi, 'atoms': atoms, 'coordinates': np.asarray(coords, dtype=np.float32)})
            return out

        print("Building only3d datasets (slicing minimal fields)...")
        sys.stdout.flush()
        # Build key list once, then fetch only selected entries
        train_keys = list_lmdb_keys_fast(src_env_train)
        train_idx_list = sorted(list(chosen_indices))
        train_recs = to_3d_minimal(read_records_by_indices(src_env_train, train_keys, train_idx_list, desc="Reading train 3D"))
        if src_valid_path:
            valid_keys = list_lmdb_keys_fast(src_env_valid)
            valid_idx_list = list(range(min(total_valid, len(valid_keys))))
            valid_recs = to_3d_minimal(read_records_by_indices(src_env_valid, valid_keys, valid_idx_list, desc="Reading valid 3D"))
        else:
            # Use split-from-train indices left for valid
            valid_idx_list = sorted(list(set(range(total_train)) - chosen_indices))
            valid_recs = to_3d_minimal(read_records_by_indices(src_env_train, train_keys, valid_idx_list, desc="Reading valid 3D"))

        out_root = args.output_root
        # ensure output root is writable; if not, fallback to local 'data'
        try_root = out_root
        os.makedirs(try_root, exist_ok=True)
        if not os.access(try_root, os.W_OK):
            print(f"Warning: output root '{try_root}' not writable. Falling back to './data'.")
            out_root = 'data'
            os.makedirs(out_root, exist_ok=True)

        write_lmdb(os.path.join(out_root, 'only3d', 'train.lmdb'), train_recs, commit_every=args.commit_every)
        write_lmdb(os.path.join(out_root, 'only3d', 'valid.lmdb'), valid_recs, commit_every=args.commit_every)
        print(f"Wrote only3d to '{out_root}': train={len(train_recs)} valid={len(valid_recs)}")

    # Build only2d LMDB by recomputing 2D features from SMILES and dropping 3D
    if args.modes in ('only2d', 'both'):
        def to_2d_from_smiles(recs: List[Dict[str, Any]], desc: str) -> List[Dict[str, Any]]:
            out = []
            for r in tqdm(recs, desc=desc, unit="mol"):
                smi = r.get('smi')
                if smi is None:
                    continue
                g = mol2graph_from_smiles(smi)
                if not g:
                    continue
                # Exclude any 3D information explicitly
                out.append({
                    'smi': g['smi'],
                    'atoms': g['atoms'],
                    'x': g['x'],
                    'edge_input': g['edge_input'],
                    'spatial_pos': g['spatial_pos'],
                    'in_degree': g['in_degree'],
                })
            return out

        print("Building only2d datasets (recomputing 2D features from SMILES)...")
        sys.stdout.flush()
        train_keys = list_lmdb_keys_fast(src_env_train)
        train_idx_list = sorted(list(chosen_indices))
        train_recs_full = read_records_by_indices(src_env_train, train_keys, train_idx_list, desc="Reading train base")
        if src_valid_path:
            valid_keys = list_lmdb_keys_fast(src_env_valid)
            valid_idx_list = list(range(min(total_valid, len(valid_keys))))
            valid_recs_full = read_records_by_indices(src_env_valid, valid_keys, valid_idx_list, desc="Reading valid base")
        else:
            valid_idx_list = sorted(list(set(range(total_train)) - chosen_indices))
            valid_recs_full = read_records_by_indices(src_env_train, train_keys, valid_idx_list, desc="Reading valid base")
        train_recs_2d = to_2d_from_smiles(train_recs_full, desc="2D train mol2graph")
        valid_recs_2d = to_2d_from_smiles(valid_recs_full, desc="2D valid mol2graph")

        out_root = args.output_root
        try_root = out_root
        os.makedirs(try_root, exist_ok=True)
        if not os.access(try_root, os.W_OK):
            print(f"Warning: output root '{try_root}' not writable. Falling back to './data'.")
            out_root = 'data'
            os.makedirs(out_root, exist_ok=True)

        write_lmdb(os.path.join(out_root, 'only2d', 'train.lmdb'), train_recs_2d, commit_every=args.commit_every)
        write_lmdb(os.path.join(out_root, 'only2d', 'valid.lmdb'), valid_recs_2d, commit_every=args.commit_every)
        print(f"Wrote only2d to '{out_root}': train={len(train_recs_2d)} valid={len(valid_recs_2d)}")
    
    src_env_train.close()
    if src_valid_path:
        src_env_valid.close()


if __name__ == '__main__':
    main()
