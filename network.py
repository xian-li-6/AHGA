import torch
import torch.nn as nn
from torch.nn.functional import normalize
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment  # 匈牙利算法

# Encoder
class Encoder(nn.Module):
    def __init__(self, input_dim, feature_dim):
        super(Encoder, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 500),
            nn.ReLU(),
            nn.Linear(500, 500),
            nn.ReLU(),
            nn.Linear(500, 2000),
            nn.ReLU(),
            nn.Linear(2000, feature_dim),
        )

    def forward(self, x):
        return self.encoder(x)

# Decoder
class Decoder(nn.Module):
    def __init__(self, input_dim, feature_dim):
        super(Decoder, self).__init__()
        self.decoder = nn.Sequential(
            nn.Linear(feature_dim, 2000),
            nn.ReLU(),
            nn.Linear(2000, 500),
            nn.ReLU(),
            nn.Linear(500, 500),
            nn.ReLU(),
            nn.Linear(500, input_dim)
        )

    def forward(self, x):
        return self.decoder(x)

# KL Softmax互补性计算
def compute_kl_complementarity(z1, z2, temperature=1.0):
    p1 = F.softmax(z1 / temperature, dim=1)
    p2 = F.softmax(z2 / temperature, dim=1)
    log_p1 = torch.log(p1 + 1e-8)
    log_p2 = torch.log(p2 + 1e-8)
    kl_1_2 = F.kl_div(log_p1, p2, reduction='batchmean')
    kl_2_1 = F.kl_div(log_p2, p1, reduction='batchmean')
    return (kl_1_2 + kl_2_1) / 2.0

# Main Network
class Network(nn.Module):
    def __init__(self, view, input_size, feature_dim, high_feature_dim, device):
        super(Network, self).__init__()
        self.view = view
        self.device = device
        self.encoders = nn.ModuleList([Encoder(input_size[v], feature_dim).to(device) for v in range(view)])
        self.decoders = nn.ModuleList([Decoder(input_size[v], feature_dim).to(device) for v in range(view)])

        self.feature_fusion_module = nn.Sequential(
            nn.Linear(feature_dim, 256),
            nn.ReLU(),
            nn.Linear(256, high_feature_dim)
        )

        self.common_information_module = nn.Sequential(
            nn.Linear(feature_dim, high_feature_dim)
        )

    def compute_complementarity_matrix(self, zs, temperature=1.0):
        V = len(zs)
        C = torch.zeros((V, V), device=self.device)
        for i in range(V):
            for j in range(i + 1, V):
                comp = compute_kl_complementarity(zs[i], zs[j], temperature)
                C[i][j] = C[j][i] = comp
        return C

    def optimize_groups(self, C):
        V = C.shape[0]
        original_V = V
        if V % 2 != 0:
            C = F.pad(C, (0, 1, 0, 1), value=0.0)
            V += 1

        cost_matrix = -C.detach().cpu().numpy()
        row_ind, col_ind = linear_sum_assignment(cost_matrix)

        matched = set()
        groups = []

        for i, j in zip(row_ind, col_ind):
            if i >= original_V or j >= original_V or i == j or i in matched or j in matched:
                continue
            groups.append([i, j])
            matched.update([i, j])

        for i in range(original_V):
            if i not in matched:
                groups.append([i])
        return groups

    def hierarchical_fusion(self, zs):
        while len(zs) > 1:
            C = self.compute_complementarity_matrix(zs)
            groups = self.optimize_groups(C)

            new_zs = []
            for group in groups:
                if len(group) == 2:
                    i, j = group
                    fused = (zs[i] + zs[j]) / 2
                else:
                    fused = zs[group[0]]
                new_zs.append(fused)
            zs = new_zs
        return zs[0]

    def feature_fusion(self, zs, zs_gradient):
        H = self.hierarchical_fusion(zs)
        H = self.feature_fusion_module(H)
        return normalize(H, dim=1)

    def fuse_views(self, zs):
        """
        Each view is used once as anchor; the rest are averaged,
        then fused with the anchor equally.
        """
        V = len(zs)
        fused_list = []
        for i in range(V):
            anchor = zs[i]
            rest = [zs[j] for j in range(V) if j != i]
            if len(rest) == 0:
                fused = anchor
            else:
                rest_avg = torch.mean(torch.stack(rest, dim=0), dim=0)
                fused = 0.5 * anchor + 0.5 * rest_avg
            fused_list.append(fused)
        return fused_list

    def forward(self, xs, zs_gradient=True):
        rs, xrs, zs = [], [], []
        for v in range(self.view):
            x = xs[v]
            z = self.encoders[v](x)
            xr = self.decoders[v](z)
            r = normalize(self.common_information_module(z), dim=1)
            rs.append(r)
            zs.append(z)
            xrs.append(xr)

        new_zs = self.fuse_views(zs)
        new_rs = [normalize(self.common_information_module(new_z), dim=1) for new_z in new_zs]
        H = self.feature_fusion(zs, zs_gradient)

        return xrs, zs, rs, H, new_rs



