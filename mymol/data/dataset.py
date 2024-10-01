from torch.utils.data import Dataset
import pickle
import gzip

class MolDataset2D(Dataset):
    def __init__(self, dictionary, mask_idx, split, args):
        if split == 'train':
            split_path = '/home/stw/dataset/unimol_2d3d_4m/train_1.pkl'
        else:
            split_path = '/home/stw/dataset/unimol_2d3d_2m/valid.pkl'
        
        with open(split_path, 'rb') as f:
            self.data = pickle.load(f)
        self.noise_type = 'uniform'
        self.noise = 1.0
        self.seed = args.seed
        # max_atoms = args.max_atoms
        self.max_seq_len = 512
        self.smi_dataset = self.data[idx]['']

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]