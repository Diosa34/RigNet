
# Motion-Conditioned Kinematic Transformer (MCKT)

Research prototype for testing an animation-aware refinement stage on top of RigNet-style joint candidates.

## Core idea

`static mesh + observed motion + candidate joints/tree -> refined joints + skinning + joint motion + edge utility`

The model combines:

1. Point-based mesh encoder.
2. Temporal motion encoder using displacement, velocity, acceleration.
3. Mesh-to-joint cross-attention.
4. Motion-to-joint cross-attention.
5. Kinematic graph-masked multi-head attention with pairwise bias.
6. Joint refinement and soft edge-utility gates.
7. Skinning prediction.
8. Differentiable forward kinematics + Linear Blend Skinning.
9. Animation/deformation reconstruction loss.

## Run sanity check

```bash
python mckt.py --mode full --epochs 20
```

Run ablations:

```bash
python mckt.py --mode all --epochs 20
```

Useful modes:

- `full`: proposed model.
- `no_graph`: fully connected self-attention instead of graph mask.
- `local_1hop`: only direct kinematic neighbours.
- `no_deform`: removes animation/deformation reconstruction loss.
- `no_sparse`: removes edge sparsity pressure.

## What to replace for a real RigNet experiment

The synthetic dataset is only an implementation sanity check. Replace `SyntheticRigDataset` with records containing:

- `rest`: rest mesh vertices `[V,3]`.
- `seq`: same mesh over an animation `[T,V,3]`, with consistent vertex correspondence.
- `joints`: GT joints if available.
- `weights`: GT skinning weights if available.
- `candidates`: RigNet-predicted joint candidates.
- `parents`: RigNet candidate tree.

For weak/self-supervised training without GT rig labels, set `joint`, `skin`, and `bone_len` weights to zero and train primarily with deformation reconstruction, temporal smoothness, skinning smoothness, and complexity terms.

## Recommended real-data metrics

Geometry:
- MPJPE / joint Chamfer or matching error.
- Bone-length relative error.
- topology precision / recall / F1 after thresholding edge utility.

Animation:
- mean and P95 vertex deformation error across frames.
- temporal acceleration / jerk error.
- endpoint trajectory error.
- volume / surface distortion where applicable.

Outliers:
- short-bone rate.
- isolated/low-utility bone count.
- edge retention precision after pruning.
- deformation increase after pruning each predicted bone.

Ablations should compare at least:
- RigNet baseline.
- RigNet + vanilla global MHA.
- RigNet + graph-masked MHA.
- + motion conditioning.
- + deformation loss.
- + sparsity/pruning regularization.
