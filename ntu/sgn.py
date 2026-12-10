"""SGN (Zhang et al., CVPR 2020), ported from the official implementation (github.com/microsoft/SGN, model.py;
Copyright (c) Microsoft Corporation, MIT License)
with three changes that do not alter the function: device-agnostic, joint/frame one-hot embeddings built for the
actual batch size, and an optional replacement of the final temporal aggregation.

head='max'  : original SGN  -- local(): joint max-pool, temporal conv k=3, 1x1 conv (512 ch), then max over frames.
head='mkp'  : SGN + LKP     -- the same 512-ch frame sequence is also summarised by lag-pyramid Koopman pooling;
              classifier on [max over frames ; r]  (concatenation, the rule for light encoders).
head='mlp'  : capacity control -- classifier on [max over frames ; MLP(max over frames)], parameter-matched to 'mkp'.
"""
import math, torch
from torch import nn
from models import KoopmanPool


class cnn1x1(nn.Module):
    def __init__(self, dim1=3, dim2=3, bias=True):
        super().__init__()
        self.cnn = nn.Conv2d(dim1, dim2, kernel_size=1, bias=bias)

    def forward(self, x):
        return self.cnn(x)


class norm_data(nn.Module):
    def __init__(self, dim=64):
        super().__init__()
        self.bn = nn.BatchNorm1d(dim * 25)

    def forward(self, x):
        bs, c, num_joints, step = x.size()
        x = x.view(bs, -1, step)
        x = self.bn(x)
        return x.view(bs, -1, num_joints, step).contiguous()


class embed(nn.Module):
    def __init__(self, dim=3, dim1=128, norm=True, bias=False):
        super().__init__()
        layers = [norm_data(dim)] if norm else []
        layers += [cnn1x1(dim, 64, bias=bias), nn.ReLU(), cnn1x1(64, dim1, bias=bias), nn.ReLU()]
        self.cnn = nn.Sequential(*layers)

    def forward(self, x):
        return self.cnn(x)


class local(nn.Module):
    def __init__(self, dim1=3, dim2=3, seg=20, bias=False):
        super().__init__()
        self.maxpool = nn.AdaptiveMaxPool2d((1, seg))
        self.cnn1 = nn.Conv2d(dim1, dim1, kernel_size=(1, 3), padding=(0, 1), bias=bias)
        self.bn1 = nn.BatchNorm2d(dim1)
        self.relu = nn.ReLU()
        self.cnn2 = nn.Conv2d(dim1, dim2, kernel_size=1, bias=bias)
        self.bn2 = nn.BatchNorm2d(dim2)
        self.dropout = nn.Dropout2d(0.2)

    def forward(self, x1):
        x = self.maxpool(x1)
        x = self.relu(self.bn1(self.cnn1(x)))
        x = self.dropout(x)
        return self.relu(self.bn2(self.cnn2(x)))


class gcn_spa(nn.Module):
    def __init__(self, in_feature, out_feature, bias=False):
        super().__init__()
        self.bn = nn.BatchNorm2d(out_feature)
        self.relu = nn.ReLU()
        self.w = cnn1x1(in_feature, out_feature, bias=False)
        self.w1 = cnn1x1(in_feature, out_feature, bias=bias)

    def forward(self, x1, g):
        x = x1.permute(0, 3, 2, 1).contiguous()
        x = g.matmul(x)
        x = x.permute(0, 3, 2, 1).contiguous()
        x = self.w(x) + self.w1(x1)
        return self.relu(self.bn(x))


class compute_g_spa(nn.Module):
    def __init__(self, dim1=64 * 3, dim2=64 * 3, bias=False):
        super().__init__()
        self.g1 = cnn1x1(dim1, dim2, bias=bias)
        self.g2 = cnn1x1(dim1, dim2, bias=bias)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x1):
        g1 = self.g1(x1).permute(0, 3, 2, 1).contiguous()
        g2 = self.g2(x1).permute(0, 3, 1, 2).contiguous()
        return self.softmax(g1.matmul(g2))


class SGN(nn.Module):
    def __init__(self, num_classes, seg=20, num_joint=25, bias=True, head='max', head_kw=None, use_tem=True):
        super().__init__()
        self.use_tem = use_tem                                        # False: drop the frame-index embedding (diagnostic)
        self.dim1, self.seg, self.V, self.head = 256, seg, num_joint, head
        self.register_buffer('spa_oh', torch.eye(num_joint))          # joint-type one-hot
        self.register_buffer('tem_oh', torch.eye(seg))                # frame-index one-hot
        self.tem_embed = embed(seg, 64 * 4, norm=False, bias=bias)
        self.spa_embed = embed(num_joint, 64, norm=False, bias=bias)
        self.joint_embed = embed(3, 64, norm=True, bias=bias)
        self.dif_embed = embed(3, 64, norm=True, bias=bias)
        self.maxpool = nn.AdaptiveMaxPool2d((1, 1))
        self.cnn = local(self.dim1, self.dim1 * 2, seg=seg, bias=bias)
        self.compute_g1 = compute_g_spa(self.dim1 // 2, self.dim1, bias=bias)
        self.gcn1 = gcn_spa(self.dim1 // 2, self.dim1 // 2, bias=bias)
        self.gcn2 = gcn_spa(self.dim1 // 2, self.dim1, bias=bias)
        self.gcn3 = gcn_spa(self.dim1, self.dim1, bias=bias)
        C = self.dim1 * 2
        dim = C
        if head == 'mkp':
            kw = dict(heads=4, d=16, n_lags=8, q=128)      # light-encoder configuration fixed on the Kinect validation splits
            kw.update(head_kw or {})
            self.kp = KoopmanPool(C, None, **kw)
            dim += self.kp.outdim
        elif head == 'mlp':
            h = (head_kw or {}).get('hidden', 290)          # parameter-matched to the 'mkp' head
            self.mlp = nn.Sequential(nn.Linear(C, h), nn.GELU(), nn.Linear(h, 128))
            dim += 128
        self.fc = nn.Linear(dim, num_classes)
        for m in self.modules():                            # official initialisation
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / n))
        nn.init.constant_(self.gcn1.w.cnn.weight, 0)
        nn.init.constant_(self.gcn2.w.cnn.weight, 0)
        nn.init.constant_(self.gcn3.w.cnn.weight, 0)

    def forward(self, input):
        bs, step, dim = input.size()
        num_joints = dim // 3
        input = input.view(bs, step, num_joints, 3).permute(0, 3, 2, 1).contiguous()   # bs,3,V,T
        dif = input[:, :, :, 1:] - input[:, :, :, 0:-1]
        dif = torch.cat([dif.new_zeros(bs, dif.size(1), num_joints, 1), dif], dim=-1)
        spa = self.spa_oh[None, :, :, None].expand(bs, -1, -1, step)                  # bs,V(one-hot),V,T
        tem = self.tem_oh[None, :, None, :].expand(bs, -1, num_joints, -1)            # bs,T(one-hot),V,T
        pos = self.joint_embed(input)
        tem1 = self.tem_embed(tem)
        spa1 = self.spa_embed(spa)
        dy = pos + self.dif_embed(dif)
        x = torch.cat([dy, spa1], 1)
        g = self.compute_g1(x)
        x = self.gcn1(x, g)
        x = self.gcn2(x, g)
        x = self.gcn3(x, g)
        if self.use_tem:
            x = x + tem1
        x = self.cnn(x)                                     # bs,512,1,T
        f = torch.flatten(self.maxpool(x), 1)               # original SGN feature (max over frames)
        if self.head == 'mkp':
            r = self.kp(x.permute(0, 1, 3, 2))              # KoopmanPool expects (B, C, T, V)
            f = torch.cat([f, r], 1)
        elif self.head == 'mlp':
            f = torch.cat([f, self.mlp(f)], 1)
        return self.fc(f)
