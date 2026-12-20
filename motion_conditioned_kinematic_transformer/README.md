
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

## Run the synthetic sanity check

```bash
python mckt.py --mode full --epochs 1 --samples 8 --batch 2 \
  --vertices 32 --joints 4 --frames 4 --device cpu
```

Run ablations:

```bash
python mckt.py --mode all --epochs 20
```

## Convert DeformingThings4D animation

After obtaining the dataset, convert one `.anime` sequence to the `rest` and
`seq` arrays expected by this prototype:

```bash
python anime_to_npz.py path/to/clip.anime data/clip.npz --stride 2 --max-frames 64
```

The output contains `rest` `[V,3]` and `seq` `[T,V,3]` NumPy arrays. Vertex
correspondence is preserved. The converter does not provide RigNet candidates
or ground-truth joints/weights; those must be supplied separately. The `.anime`
format stores the first frame as the canonical mesh and subsequent frames as
vertex offsets.

Export the canonical mesh, including its triangle faces, for RigNet:

```bash
python motion_conditioned_kinematic_transformer/anime_to_obj.py \
  path/to/clip.anime path/to/rignet_input/clip_ori.obj
```

To create a tiny synthetic bending example in the same binary format:

```bash
python motion_conditioned_kinematic_transformer/make_synthetic_anime.py
python motion_conditioned_kinematic_transformer/anime_to_npz.py \
  motion_conditioned_kinematic_transformer/data/synthetic_bend.anime \
  motion_conditioned_kinematic_transformer/data/synthetic_bend.npz
```

This checks `.anime` generation and conversion only. It is not a training
dataset and has no RigNet rig labels.

## Prepare one RigNet example

Run RigNet on the OBJ for the same character and keep the matching `*_rig.txt`.
Then map the `.anime` vertex offsets to that OBJ by nearest rest-pose vertex:

```bash
python quick_start.py --input-folder path/to/rignet_input --model-id clip
```

This expects `path/to/rignet_input/clip_ori.obj` and writes
`path/to/rignet_input/clip_ori_rig.txt`. Then map the animation to the same OBJ:

```bash
python motion_conditioned_kinematic_transformer/prepare_sample.py \
  motion_conditioned_kinematic_transformer/data/clip.npz \
  path/to/rignet_input/clip_ori.obj \
  path/to/rignet_input/clip_ori_rig.txt \
  motion_conditioned_kinematic_transformer/data/clip_prepared.npz
```

The prepared file contains `rest`, `seq`, `candidates`, `parents`,
`rignet_weights`, `joint_names`, and nearest-vertex distances. Use the OBJ that
was used to create the RigNet rig, so its vertex count/order matches the rig's
skin rows. Inspect the reported transfer distances: large values mean the
animation and OBJ shapes do not match well.

To run one short self-supervised MCKT smoke experiment on that prepared rig:

```bash
python motion_conditioned_kinematic_transformer/mckt.py \
  --data motion_conditioned_kinematic_transformer/data/clip_prepared.npz \
  --loss selfsup --epochs 1 --batch 1 --max-vertices 256 --max-frames 8 \
  --device cpu --save motion_conditioned_kinematic_transformer/data/clip_mckt.pt
```

The supervised mode is available with `--loss supervised` only when the NPZ
contains `joints` and `weights`. To add them, pass `--gt-rig path/to/reference_rig.txt`
to `prepare_sample.py`; the reference must match the RigNet rig in joint names,
hierarchy, and OBJ vertex count. DeformingThings4D itself does not supply these
MCKT-compatible fields in its `.anime` files.

### Choosing supervision

DeformingThings4D supplies animated meshes, while a RigNet prediction supplies
initial joints and weights. Those RigNet outputs are **not ground truth**.
For a first experiment, use deformation reconstruction plus regularization and
keep the RigNet outputs as candidates. Only enable joint/weight supervision if
you have independently verified reference rigs for the same meshes, with the
same joint topology and vertex correspondence. Treating RigNet predictions as
ground truth measures imitation of RigNet, not improvement over it.

Useful modes:

- `full`: proposed model.
- `no_graph`: fully connected self-attention instead of graph mask.
- `local_1hop`: only direct kinematic neighbours.
- `no_deform`: removes animation/deformation reconstruction loss.
- `no_sparse`: removes edge sparsity pressure.

## Current limits

The real-data loader accepts one prepared NPZ and one fixed rig topology per
run. It does not yet batch characters with different joint counts or trees.
Use `--loss selfsup` for DeformingThings4D. The supervised mode requires
reference `joints` and `weights` added with `prepare_sample.py --gt-rig`.
The synthetic dataset remains a quick implementation sanity check, not a
benchmark.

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
