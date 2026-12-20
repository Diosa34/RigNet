
"""
Motion-Conditioned Kinematic Transformer (MCKT)
Research prototype for animation-aware skeleton refinement.

Inputs
------
rest_vertices:     [B, V, 3]
motion_vertices:   [B, T, V, 3]  observed deformed mesh sequence
joint_candidates:  [B, J, 3]     e.g. RigNet joint proposals
parents:           [J]            candidate kinematic tree, root parent = -1

Outputs
-------
refined_joints:    [B, J, 3]
skinning_weights:  [B, V, J]
local_rot6d:       [B, T, J, 6]
edge_keep:         [B, J]         soft utility gate for bone parent[j] -> j

The prototype is intentionally modular:
- mesh encoder
- motion encoder
- mesh -> joint cross attention
- graph-masked joint self-attention
- differentiable FK + LBS
- geometry / deformation / smoothness / sparsity losses

PreparedRigDataset loads one RigNet rig and its animation sequence from NPZ.
"""
import math
import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


# ---------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------

def normalize(v, eps=1e-8):
    return v / (v.norm(dim=-1, keepdim=True) + eps)


def rotation_6d_to_matrix(d6: torch.Tensor) -> torch.Tensor:
    """Zhou et al. 6D representation -> rotation matrix."""
    a1, a2 = d6[..., :3], d6[..., 3:]
    b1 = normalize(a1)
    b2 = normalize(a2 - (b1 * a2).sum(-1, keepdim=True) * b1)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack((b1, b2, b3), dim=-2)


def identity_rot6d(shape, device):
    # rows of identity: [1,0,0] and [0,1,0]
    base = torch.tensor([1., 0., 0., 0., 1., 0.], device=device)
    return base.view(*([1] * len(shape)), 6).expand(*shape, 6).clone()


def build_k_hop_mask(parents: torch.Tensor, k: int = 2, global_tokens: bool = True):
    """
    Boolean attention mask [J,J], True means allowed.
    parents: [J], parent[root] = -1.
    """
    J = parents.numel()
    A = torch.eye(J, dtype=torch.bool)
    for j in range(J):
        p = int(parents[j])
        if p >= 0:
            A[j, p] = True
            A[p, j] = True
    reach = A.clone()
    cur = A.clone().float()
    base = A.clone().float()
    for _ in range(max(k - 1, 0)):
        cur = (cur @ base) > 0
        reach |= cur
        cur = cur.float()
    if global_tokens:
        # Root is a weak global relay.
        reach[0, :] = True
        reach[:, 0] = True
    return reach


def forward_kinematics(
    joints: torch.Tensor,        # [B,J,3] rest global positions
    parents: torch.Tensor,       # [J]
    local_R: torch.Tensor,       # [B,T,J,3,3]
    edge_keep: Optional[torch.Tensor] = None,  # [B,J]
):
    """
    Differentiable FK. Root stays at rest location; children rotate around parents.
    edge_keep softly attenuates local rotations: R <- projection-like linear blend
    I + g(R-I), then re-orthogonalized approximately via 6D-free SVD.
    This is for research prototyping; for production use SO(3) interpolation.
    """
    B, T, J = local_R.shape[:3]
    I = torch.eye(3, device=joints.device, dtype=joints.dtype).view(1,1,1,3,3)
    if edge_keep is not None:
        g = edge_keep[:, None, :, None, None]
        M = I + g * (local_R - I)
        # SVD polar projection to SO(3)
        U, _, Vh = torch.linalg.svd(M)
        local_R = U @ Vh
        det = torch.det(local_R)
        if (det < 0).any():
            U2 = U.clone()
            U2[..., :, -1] *= torch.where(det < 0, -1.0, 1.0)[..., None]
            local_R = U2 @ Vh

    rotations, positions = [], []
    for j in range(J):
        p = int(parents[j])
        if p < 0:
            rotations.append(local_R[:, :, j])
            positions.append(joints[:, None, j].expand(-1, T, -1))
        else:
            parent_R = rotations[p]
            parent_p = positions[p]
            rest_offset = joints[:, j] - joints[:, p]  # [B,3]
            rotations.append(parent_R @ local_R[:, :, j])
            rotated = torch.einsum("btij,bj->bti", parent_R, rest_offset)
            positions.append(parent_p + rotated)
    return torch.stack(rotations, dim=2), torch.stack(positions, dim=2)


def lbs(
    rest_vertices: torch.Tensor,   # [B,V,3]
    rest_joints: torch.Tensor,     # [B,J,3]
    global_R: torch.Tensor,        # [B,T,J,3,3]
    global_p: torch.Tensor,        # [B,T,J,3]
    weights: torch.Tensor,         # [B,V,J]
):
    """
    LBS using global joint positions:
      v_j(t) = R_j(t) (v0 - j0) + p_j(t)
      v(t)   = sum_j w_vj v_j(t)
    """
    v_rel = rest_vertices[:, None, :, None, :] - rest_joints[:, None, None, :, :]  # B,1,V,J,3
    rotated = torch.einsum("btjxy,btvjy->btvjx", global_R, v_rel)
    posed_per_joint = rotated + global_p[:, :, None, :, :]
    return (weights[:, None, :, :, None] * posed_per_joint).sum(dim=3)


# ---------------------------------------------------------------------
# Encoders
# ---------------------------------------------------------------------

class MLP(nn.Module):
    def __init__(self, dims, dropout=0.0, last_act=False):
        super().__init__()
        layers = []
        for i in range(len(dims)-1):
            layers.append(nn.Linear(dims[i], dims[i+1]))
            if i < len(dims)-2 or last_act:
                layers += [nn.GELU(), nn.Dropout(dropout)]
        self.net = nn.Sequential(*layers)
    def forward(self, x):
        return self.net(x)


class MeshEncoder(nn.Module):
    """
    Lightweight PointNet-style encoder.
    Replace with RigNet's mesh encoder / Point Transformer for full experiments.
    """
    def __init__(self, d=128):
        super().__init__()
        self.local = MLP([3, 64, d, d])
        self.mix = MLP([2*d, d, d])

    def forward(self, v):
        local = self.local(v)                   # B,V,D
        global_f = local.max(dim=1, keepdim=True).values.expand_as(local)
        return self.mix(torch.cat([local, global_f], dim=-1))


class MotionEncoder(nn.Module):
    """
    Encodes per-vertex temporal deformation.
    Input is motion relative to rest pose, with velocity and acceleration.
    """
    def __init__(self, d=128):
        super().__init__()
        self.frame = MLP([9, d, d])
        layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=4, dim_feedforward=4*d,
            batch_first=True, norm_first=True
        )
        self.temporal = nn.TransformerEncoder(layer, num_layers=2)

    def forward(self, rest, seq):
        # rest [B,V,3], seq [B,T,V,3]
        disp = seq - rest[:, None]
        vel = torch.zeros_like(disp)
        vel[:, 1:] = disp[:, 1:] - disp[:, :-1]
        acc = torch.zeros_like(disp)
        acc[:, 2:] = vel[:, 2:] - vel[:, 1:-1]
        x = torch.cat([disp, vel, acc], dim=-1)  # B,T,V,9
        B,T,V,_ = x.shape
        x = self.frame(x)
        # temporal transformer independently for each vertex
        x = x.permute(0,2,1,3).reshape(B*V, T, -1)
        x = self.temporal(x)
        x = x.reshape(B,V,T,-1).permute(0,2,1,3)  # B,T,V,D
        return x


# ---------------------------------------------------------------------
# Attention
# ---------------------------------------------------------------------

class BiasedGraphMHA(nn.Module):
    """
    Multi-head self-attention with:
      * k-hop kinematic graph mask
      * learned pairwise geometry/motion bias per head
    """
    def __init__(self, d=128, heads=8, dropout=0.1):
        super().__init__()
        assert d % heads == 0
        self.d, self.h, self.dk = d, heads, d // heads
        self.qkv = nn.Linear(d, 3*d)
        self.out = nn.Linear(d, d)
        self.bias_mlp = MLP([5, 32, heads])  # dist, cos-dir, motion-sim, parent?, sibling?
        self.dropout = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d)
        self.norm2 = nn.LayerNorm(d)
        self.ffn = MLP([d,4*d,d], dropout=dropout)

    def forward(self, x, joints, motion_joint, parents, allowed_mask):
        # x [B,J,D], motion_joint [B,J,D]
        B,J,D = x.shape
        h,dk = self.h,self.dk
        y = self.norm1(x)
        q,k,v = self.qkv(y).chunk(3, dim=-1)
        q = q.view(B,J,h,dk).transpose(1,2)
        k = k.view(B,J,h,dk).transpose(1,2)
        v = v.view(B,J,h,dk).transpose(1,2)
        logits = (q @ k.transpose(-1,-2)) / math.sqrt(dk)

        delta = joints[:, :, None, :] - joints[:, None, :, :]
        dist = delta.norm(dim=-1)
        dirs = normalize(delta)
        cosdir = (dirs * dirs.transpose(1,2)).sum(-1)  # simple orientation proxy
        ms = F.cosine_similarity(
            motion_joint[:, :, None, :],
            motion_joint[:, None, :, :],
            dim=-1
        )

        parent_rel = torch.zeros(J,J,device=x.device)
        sibling_rel = torch.zeros(J,J,device=x.device)
        for j in range(J):
            p = int(parents[j])
            if p >= 0:
                parent_rel[j,p] = parent_rel[p,j] = 1.
        for i in range(J):
            for j in range(J):
                if i != j and int(parents[i]) >= 0 and int(parents[i]) == int(parents[j]):
                    sibling_rel[i,j] = 1.

        pair = torch.stack([
            dist, cosdir, ms,
            parent_rel[None].expand(B,-1,-1),
            sibling_rel[None].expand(B,-1,-1)
        ], dim=-1)
        bias = self.bias_mlp(pair).permute(0,3,1,2)
        logits = logits + bias
        logits = logits.masked_fill(~allowed_mask[None,None], float("-inf"))
        a = torch.softmax(logits, dim=-1)
        z = a @ v
        z = z.transpose(1,2).reshape(B,J,D)
        x = x + self.dropout(self.out(z))
        x = x + self.dropout(self.ffn(self.norm2(x)))
        return x, a


class CrossAttention(nn.Module):
    def __init__(self, d=128, heads=8):
        super().__init__()
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.nq = nn.LayerNorm(d)
        self.nkv = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.LayerNorm(d), MLP([d,4*d,d]))
    def forward(self, q, kv):
        z, a = self.attn(self.nq(q), self.nkv(kv), self.nkv(kv), need_weights=True)
        q = q + z
        q = q + self.ffn(q)
        return q, a


# ---------------------------------------------------------------------
# Main model
# ---------------------------------------------------------------------

class MotionConditionedKinematicTransformer(nn.Module):
    def __init__(self, num_joints, parents, d=128, layers=3, heads=8, k_hop=2):
        super().__init__()
        self.J = num_joints
        self.register_buffer("parents", torch.as_tensor(parents, dtype=torch.long))
        self.register_buffer("graph_mask", build_k_hop_mask(self.parents, k=k_hop))

        self.mesh_encoder = MeshEncoder(d)
        self.motion_encoder = MotionEncoder(d)

        self.joint_pos_embed = MLP([3,d,d])
        self.joint_queries = nn.Parameter(torch.randn(num_joints, d) * 0.02)

        self.mesh_to_joint = CrossAttention(d, heads)
        self.motion_to_joint = CrossAttention(d, heads)
        self.graph_layers = nn.ModuleList([
            BiasedGraphMHA(d, heads) for _ in range(layers)
        ])

        self.joint_delta = MLP([d,d,3])
        self.edge_keep = MLP([d,d,1])

        # skinning via vertex/joint compatibility
        self.v_skin = nn.Linear(d,d)
        self.j_skin = nn.Linear(d,d)

        # motion decoder: joint token + pooled time feature -> local rotation 6D
        self.time_proj = MLP([d,d,d])
        self.rot_head = MLP([2*d,d,6])

    def forward(self, rest_vertices, motion_vertices, joint_candidates):
        B,V,_ = rest_vertices.shape
        T = motion_vertices.shape[1]
        mesh_f = self.mesh_encoder(rest_vertices)               # B,V,D
        motion_f = self.motion_encoder(rest_vertices, motion_vertices) # B,T,V,D

        q = self.joint_queries[None].expand(B,-1,-1) + self.joint_pos_embed(joint_candidates)
        q, mesh_attn = self.mesh_to_joint(q, mesh_f)

        # Motion cross-attn: flatten time x vertices but subsample if very large in real use
        D = motion_f.shape[-1]
        motion_flat = motion_f.reshape(B, T*V, D)
        q, motion_attn = self.motion_to_joint(q, motion_flat)

        # joint motion descriptor from attention-weighted motion values:
        # cheaper approximation: pool time features then joint cross attention
        pooled_motion = motion_f.mean(dim=1)   # B,V,D
        motion_joint, _ = self.motion_to_joint(q, pooled_motion)

        joints = joint_candidates
        attentions = []
        for layer in self.graph_layers:
            q, a = layer(q, joints, motion_joint, self.parents, self.graph_mask)
            attentions.append(a)

        delta = 0.15 * torch.tanh(self.joint_delta(q))
        refined_joints = joint_candidates + delta

        keep = torch.sigmoid(self.edge_keep(q).squeeze(-1))
        root_mask = torch.ones_like(keep)
        root_mask[:, 0] = 0.0
        keep = keep * root_mask + (1.0 - root_mask)

        skin_logits = torch.einsum(
            "bvd,bjd->bvj",
            self.v_skin(mesh_f), self.j_skin(q)
        ) / math.sqrt(D)
        # Optional geometric prior: nearer joints get larger logits.
        d_vj = torch.cdist(rest_vertices, refined_joints)
        skin_logits = skin_logits - 2.0 * d_vj
        weights = torch.softmax(skin_logits, dim=-1)

        # Global per-frame motion descriptor
        time_f = self.time_proj(motion_f.mean(dim=2)) # B,T,D
        jt = q[:,None,:,:].expand(-1,T,-1,-1)
        tf = time_f[:,:,None,:].expand(-1,-1,self.J,-1)
        rot6d = self.rot_head(torch.cat([jt,tf],dim=-1))
        # bias near identity
        rot6d = rot6d + identity_rot6d((B,T,self.J), rot6d.device)

        return {
            "joints": refined_joints,
            "weights": weights,
            "rot6d": rot6d,
            "edge_keep": keep,
            "graph_attn": attentions,
            "mesh_attn": mesh_attn,
            "motion_attn": motion_attn,
        }


# ---------------------------------------------------------------------
# Losses and metrics
# ---------------------------------------------------------------------

@dataclass
class LossWeights:
    deform: float = 10.0
    joint: float = 1.0
    skin: float = 1.0
    bone_len: float = 0.5
    candidate: float = 0.2
    skin_prior: float = 0.2
    motion_smooth: float = 0.2
    skin_smooth: float = 0.1
    edge_sparse: float = 0.03
    short_bone: float = 0.1


def deformation_loss(pred_seq, gt_seq):
    return F.smooth_l1_loss(pred_seq, gt_seq)


def joint_loss(pred, gt):
    return F.smooth_l1_loss(pred, gt)


def skin_loss(pred, gt):
    return F.kl_div((pred+1e-8).log(), gt, reduction="batchmean") / pred.shape[1]


def bone_length_loss(joints, gt_joints, parents):
    vals = []
    for j in range(1, joints.shape[1]):
        p = int(parents[j])
        if p >= 0:
            a = (joints[:,j]-joints[:,p]).norm(dim=-1)
            b = (gt_joints[:,j]-gt_joints[:,p]).norm(dim=-1)
            vals.append(F.smooth_l1_loss(a,b))
    return torch.stack(vals).mean() if vals else joints.new_tensor(0.)


def motion_smoothness(rot6d):
    R = rotation_6d_to_matrix(rot6d)
    # Frobenius first + second temporal differences
    d1 = R[:,1:] - R[:,:-1]
    d2 = d1[:,1:] - d1[:,:-1]
    return d1.square().mean() + 0.5*d2.square().mean()


def skinning_smoothness(weights, rest_vertices, k=6):
    # kNN smoothness; O(V^2), suitable only for small prototype batches.
    with torch.no_grad():
        dist = torch.cdist(rest_vertices, rest_vertices)
        nnidx = dist.topk(k=min(k+1, rest_vertices.shape[1]), largest=False).indices[:,:,1:]
    B,V,K = nnidx.shape
    nbr = torch.gather(
        weights[:,None].expand(B,V,V,weights.shape[-1]),
        2,
        nnidx[:,:,:,None].expand(-1,-1,-1,weights.shape[-1])
    )
    return (weights[:,:,None,:] - nbr).square().mean()


def short_bone_penalty(joints, parents, min_len=0.08):
    vals = []
    for j in range(1, joints.shape[1]):
        p = int(parents[j])
        if p >= 0:
            l = (joints[:,j]-joints[:,p]).norm(dim=-1)
            vals.append(F.relu(min_len-l).square().mean())
    return torch.stack(vals).mean() if vals else joints.new_tensor(0.)


def compute_losses(batch, out, parents, lw: LossWeights, supervision="supervised"):
    R = rotation_6d_to_matrix(out["rot6d"])
    gR, gp = forward_kinematics(out["joints"], parents, R, out["edge_keep"])
    pred_seq = lbs(batch["rest"], out["joints"], gR, gp, out["weights"])

    parts = {}
    parts["deform"] = deformation_loss(pred_seq, batch["seq"])
    zero = out["joints"].new_zeros(())
    parts["joint"] = zero
    parts["skin"] = zero
    parts["bone_len"] = zero
    parts["candidate"] = zero
    parts["skin_prior"] = zero
    if supervision == "supervised":
        if "joints" not in batch or "weights" not in batch:
            raise ValueError("supervised loss requires joints and weights in the data")
        parts["joint"] = joint_loss(out["joints"], batch["joints"])
        parts["skin"] = skin_loss(out["weights"], batch["weights"])
        parts["bone_len"] = bone_length_loss(out["joints"], batch["joints"], parents)
    elif supervision == "selfsup":
        parts["candidate"] = joint_loss(out["joints"], batch["candidates"])
        if "rignet_weights" in batch:
            parts["skin_prior"] = skin_loss(out["weights"], batch["rignet_weights"])
    else:
        raise ValueError(f"unknown supervision mode: {supervision}")
    parts["motion_smooth"] = motion_smoothness(out["rot6d"])
    parts["skin_smooth"] = skinning_smoothness(out["weights"], batch["rest"])
    parts["edge_sparse"] = out["edge_keep"][:,1:].mean()
    parts["short_bone"] = short_bone_penalty(out["joints"], parents)

    total = (
        lw.deform*parts["deform"] +
        lw.joint*parts["joint"] +
        lw.skin*parts["skin"] +
        lw.bone_len*parts["bone_len"] +
        lw.candidate*parts["candidate"] +
        lw.skin_prior*parts["skin_prior"] +
        lw.motion_smooth*parts["motion_smooth"] +
        lw.skin_smooth*parts["skin_smooth"] +
        lw.edge_sparse*parts["edge_sparse"] +
        lw.short_bone*parts["short_bone"]
    )
    return total, parts, pred_seq


@torch.no_grad()
def metrics(batch, out, pred_seq):
    deform = (pred_seq-batch["seq"]).norm(dim=-1).mean()
    keep_mean = out["edge_keep"][:,1:].mean()
    result = dict(deform=float(deform), keep_mean=float(keep_mean))
    if "joints" in batch and "weights" in batch:
        result["mpjpe"] = float((out["joints"]-batch["joints"]).norm(dim=-1).mean())
        result["skin_l1"] = float((out["weights"]-batch["weights"]).abs().mean())
    return result


# ---------------------------------------------------------------------
# Synthetic data for sanity-check / ablation
# ---------------------------------------------------------------------

class SyntheticRigDataset(Dataset):
    """
    Generates a bent chain embedded in a point cloud.
    It is NOT a benchmark; it only verifies that the implementation trains,
    gradients flow through FK/LBS, and ablations are easy to run.
    """
    def __init__(self, n=256, V=160, J=6, T=12, noise=0.02, seed=123):
        self.n,self.V,self.J,self.T,self.noise = n,V,J,T,noise
        g = torch.Generator().manual_seed(seed)
        self.seeds = torch.randint(0, 2**31-1, (n,), generator=g)

    def __len__(self): return self.n

    def __getitem__(self, idx):
        g = torch.Generator().manual_seed(int(self.seeds[idx]))
        J,V,T = self.J,self.V,self.T
        parents = torch.tensor([-1] + list(range(J-1)))

        # joints along y with slight x curvature
        y = torch.linspace(-1,1,J)
        joints = torch.stack([0.12*torch.sin(2*y), y, torch.zeros_like(y)],dim=-1)

        # vertices sampled around chain
        seg = torch.randint(0,J,(V,),generator=g)
        base = joints[seg]
        rest = base + 0.13*torch.randn(V,3,generator=g)

        # Gaussian skinning by distance
        d = torch.cdist(rest[None], joints[None])[0]
        weights = torch.softmax(-18*d*d, dim=-1)

        # smooth temporal local rotations around z
        ts = torch.linspace(0, 2*math.pi, T)
        local_R = []
        for t in range(T):
            mats = []
            for j in range(J):
                angle = 0.0 if j == 0 else (0.16 + 0.02*j) * math.sin(float(ts[t]) + 0.3*j)
                c, s = math.cos(angle), math.sin(angle)
                mats.append(torch.tensor([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]]))
            local_R.append(torch.stack(mats))
        local_R = torch.stack(local_R)[None]  # 1,T,J,3,3
        gR,gp = forward_kinematics(joints[None],parents,local_R)
        seq = lbs(rest[None],joints[None],gR,gp,weights[None])[0]

        # emulate noisy RigNet candidates incl occasional outlier
        cand = joints + self.noise*torch.randn(joints.shape, generator=g)
        if idx % 4 == 0:
            bad = int(torch.randint(1,J,(1,),generator=g))
            cand[bad] += 0.18*torch.randn(3,generator=g)

        return {
            "rest": rest.float(),
            "seq": seq.float(),
            "joints": joints.float(),
            "weights": weights.float(),
            "candidates": cand.float(),
            "parents": parents
        }


def collate(batch):
    return {key: (batch[0][key] if key == "parents" else torch.stack([item[key] for item in batch]))
            for key in batch[0]}


class PreparedRigDataset(Dataset):
    """Load one prepared .npz sample; use one rig topology per run."""
    def __init__(self, path, max_vertices=512, max_frames=16):
        with np.load(path) as data:
            self.data = {key: data[key].copy() for key in data.files}
        required = {"rest", "seq", "candidates", "parents"}
        if not required.issubset(self.data):
            raise ValueError(f"prepared data is missing: {sorted(required - self.data.keys())}")
        if max_frames > 0:
            self.data["seq"] = self.data["seq"][:max_frames]
        if len(self.data["seq"]) < 2:
            raise ValueError("at least two motion frames are required")
        if max_vertices > 0 and len(self.data["rest"]) > max_vertices:
            ids = np.linspace(0, len(self.data["rest"]) - 1, max_vertices).astype(int)
            self.data["rest"] = self.data["rest"][ids]
            self.data["seq"] = self.data["seq"][:, ids]
            for key in ("rignet_weights", "weights"):
                if key in self.data:
                    self.data[key] = self.data[key][ids]
        if self.data["seq"].shape[1:] != self.data["rest"].shape:
            raise ValueError("seq must have shape [T,V,3] matching rest [V,3]")
        if self.data["candidates"].shape != (len(self.data["parents"]), 3):
            raise ValueError("candidates must have shape [J,3] matching parents")
        self.parents = torch.as_tensor(self.data["parents"], dtype=torch.long)

    def __len__(self):
        return 1

    def __getitem__(self, _):
        item = {key: torch.as_tensor(value, dtype=torch.float32)
                for key, value in self.data.items()
                if key in {"rest", "seq", "candidates", "joints", "weights", "rignet_weights"}}
        item["parents"] = self.parents
        return item


# ---------------------------------------------------------------------
# Train / ablation
# ---------------------------------------------------------------------

def train_one(args, mode="full"):
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if args.data:
        ds = PreparedRigDataset(args.data, args.max_vertices, args.max_frames)
        if args.loss == "supervised" and not {"joints", "weights"}.issubset(ds.data):
            raise ValueError("supervised loss needs joints and weights; prepare the NPZ with --gt-rig")
        num_joints = len(ds.parents)
        parent_ids = ds.parents.tolist()
    else:
        ds = SyntheticRigDataset(n=args.samples, V=args.vertices, J=args.joints, T=args.frames)
        parent_ids = ds[0]["parents"].tolist()
        num_joints = args.joints
    dl = DataLoader(ds,batch_size=args.batch,shuffle=True,collate_fn=collate)
    parents = (ds.parents if args.data else ds[0]["parents"]).to(device)

    model = MotionConditionedKinematicTransformer(
        num_joints, parent_ids, d=args.dim,
        layers=args.layers, heads=args.heads, k_hop=args.khop
    ).to(device)

    # Ablations
    if mode == "no_graph":
        model.graph_mask[:] = True
    if mode == "local_1hop":
        model.graph_mask[:] = build_k_hop_mask(parents.cpu(), k=1, global_tokens=False).to(device)

    lw = LossWeights()
    if mode == "no_deform":
        lw.deform = 0.0
    if mode == "no_sparse":
        lw.edge_sparse = 0.0

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    model.train()
    for epoch in range(args.epochs):
        agg = {}
        for batch in dl:
            batch = {k:(v.to(device) if torch.is_tensor(v) else v) for k,v in batch.items()}
            out = model(batch["rest"],batch["seq"],batch["candidates"])
            loss,parts,pred_seq = compute_losses(batch,out,parents,lw,args.loss)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.0)
            opt.step()
            for k,v in parts.items():
                agg[k] = agg.get(k,0.0)+float(v.detach())
        if epoch == 0 or (epoch+1) % max(1,args.epochs//5) == 0:
            print(f"[{mode}/{args.loss}] epoch {epoch+1:03d} loss={float(loss):.5f} "
                  f"deform={agg['deform']/len(dl):.5f}")

    # Report reconstruction on the loaded sample or synthetic batch.
    model.eval()
    batch = next(iter(dl))
    batch = {k:(v.to(device) if torch.is_tensor(v) else v) for k,v in batch.items()}
    out = model(batch["rest"],batch["seq"],batch["candidates"])
    _,_,pred_seq = compute_losses(batch,out,parents,lw,args.loss)
    m = metrics(batch,out,pred_seq)
    print(mode, json.dumps(m, indent=2))
    if args.save:
        torch.save({"state_dict": model.state_dict(), "parents": parents.cpu(),
                    "metrics": m, "loss": args.loss}, args.save)
        print(f"saved checkpoint: {args.save}")
    return model,m


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--device",default="cuda")
    p.add_argument("--epochs",type=int,default=20)
    p.add_argument("--samples",type=int,default=256)
    p.add_argument("--batch",type=int,default=16)
    p.add_argument("--vertices",type=int,default=160)
    p.add_argument("--joints",type=int,default=6)
    p.add_argument("--frames",type=int,default=12)
    p.add_argument("--dim",type=int,default=96)
    p.add_argument("--layers",type=int,default=3)
    p.add_argument("--heads",type=int,default=6)
    p.add_argument("--khop",type=int,default=2)
    p.add_argument("--lr",type=float,default=2e-4)
    p.add_argument("--data",type=str,help="prepared single-rig .npz; omit for synthetic sanity data")
    p.add_argument("--loss",choices=["supervised","selfsup"],default="supervised")
    p.add_argument("--max-vertices",type=int,default=512)
    p.add_argument("--max-frames",type=int,default=16)
    p.add_argument("--save",type=str,help="optional output checkpoint path")
    p.add_argument("--mode",choices=["full","no_graph","local_1hop","no_deform","no_sparse","all"],default="full")
    args=p.parse_args()

    modes = ["full","no_graph","local_1hop","no_deform","no_sparse"] if args.mode=="all" else [args.mode]
    table={}
    for m in modes:
        _, table[m] = train_one(args,m)
    print("\n=== SUMMARY ===")
    for m,v in table.items():
        print(m,v)

if __name__=="__main__":
    main()
