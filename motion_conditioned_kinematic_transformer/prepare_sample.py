"""Combine one converted animation, its OBJ, and a RigNet *_rig.txt result."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np


def read_obj(path):
    return np.asarray([
        [float(x) for x in line.split()[1:4]]
        for line in Path(path).read_text().splitlines()
        if line.startswith("v ")
    ], dtype=np.float32)


def read_rig(path):
    joints, edges, root, skin = {}, [], None, {}
    for line in Path(path).read_text().splitlines():
        words = line.split()
        if not words:
            continue
        if words[0] == "joints":
            joints[words[1]] = [float(x) for x in words[2:5]]
        elif words[0] == "hier":
            edges.append((words[1], words[2]))
        elif words[0] == "root":
            root = words[1]
        elif words[0] == "skin":
            skin[int(words[1])] = dict(zip(words[2::2], map(float, words[3::2])))

    if root not in joints:
        raise ValueError("Rig file must contain joints and a valid root")
    children = defaultdict(list)
    for parent, child in edges:
        children[parent].append(child)
    order, parents = [root], [-1]
    for name in order:
        for child in children[name]:
            order.append(child)
            parents.append(order.index(name))
    if set(order) != set(joints):
        raise ValueError("Rig hierarchy must connect every joint to the root")

    weights = np.zeros((len(skin), len(order)), dtype=np.float32)
    for vertex, values in skin.items():
        if vertex < 0 or vertex >= len(weights):
            raise ValueError("Rig skin vertex ids must be contiguous from zero")
        for name, value in values.items():
            if name in order:
                weights[vertex, order.index(name)] = value
    return np.asarray([joints[name] for name in order], np.float32), np.asarray(parents), weights, order


def transfer_motion(rest, seq, target, chunk=2048):
    offsets = seq - rest[None]
    mapped = np.empty((len(target), len(seq), 3), dtype=np.float32)
    nearest = np.empty(len(target), dtype=np.float32)
    target_chunk = max(1, min(128, chunk))
    for start in range(0, len(target), target_chunk):
        points = target[start:start + target_chunk]
        best = np.full(len(points), np.inf, dtype=np.float32)
        ids = np.zeros(len(points), dtype=np.int64)
        for source in range(0, len(rest), chunk):
            delta = points[:, None] - rest[None, source:source + chunk]
            d2 = (delta * delta).sum(axis=2)
            local = d2.argmin(axis=1)
            value = d2[np.arange(len(points)), local]
            take = value < best
            best[take] = value[take]
            ids[take] = source + local[take]
        nearest[start:start + len(points)] = np.sqrt(best)
        mapped[start:start + len(points)] = offsets[:, ids].transpose(1, 0, 2)
    return target, target[None] + mapped.transpose(1, 0, 2), nearest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("motion", type=Path, help="converted .npz with rest and seq")
    parser.add_argument("mesh", type=Path, help="OBJ used for the RigNet prediction")
    parser.add_argument("rig", type=Path, help="RigNet *_rig.txt result")
    parser.add_argument("output", type=Path, help="prepared .npz output")
    parser.add_argument("--gt-rig", type=Path, help="optional reference rig with matching joints and topology")
    args = parser.parse_args()

    with np.load(args.motion) as data:
        anime_rest, anime_seq = data["rest"].astype(np.float32), data["seq"].astype(np.float32)
    rest = read_obj(args.mesh)
    candidates, parents, rig_weights, names = read_rig(args.rig)
    if len(rig_weights) != len(rest):
        raise ValueError("Rig skin vertex count does not match OBJ; use the OBJ paired with this *_rig.txt")
    rest, seq, distance = transfer_motion(anime_rest, anime_seq, rest)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fields = dict(rest=rest, seq=seq, candidates=candidates, parents=parents,
                  rignet_weights=rig_weights, joint_names=np.asarray(names),
                  nearest_distance=distance)
    if args.gt_rig:
        gt_joints, gt_parents, gt_weights, gt_names = read_rig(args.gt_rig)
        if set(gt_names) != set(names) or gt_weights.shape[0] != len(rest):
            raise ValueError("GT rig must have the same joint names and OBJ vertex count")
        gt_parent_name = {name: (gt_names[gt_parents[i]] if gt_parents[i] >= 0 else None)
                          for i, name in enumerate(gt_names)}
        pred_parent_name = {name: (names[parents[i]] if parents[i] >= 0 else None)
                            for i, name in enumerate(names)}
        if gt_parent_name != pred_parent_name:
            raise ValueError("GT rig must have the same hierarchy as the RigNet rig")
        gt_index = {name: i for i, name in enumerate(gt_names)}
        fields["joints"] = np.asarray([gt_joints[gt_index[name]] for name in names], np.float32)
        fields["weights"] = gt_weights[:, [gt_index[name] for name in names]]
    np.savez_compressed(args.output, **fields)
    print(f"saved {args.output}: rest={rest.shape}, seq={seq.shape}, joints={len(names)}")
    print(f"nearest anime-vertex distance: mean={distance.mean():.6g}, max={distance.max():.6g}")


if __name__ == "__main__":
    main()
