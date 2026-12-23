"""Stream real validation frames for V3 routing from a completed, immutable weight."""
import argparse
import importlib
import json
from pathlib import Path

import numpy as np
import torch

from .checkpoint import load_weight_for_eval_with_report
from .condition_data import ConditionReader, prepare_dataset
from .reports import atomic_write_json, ingest_eval_summary
from .route import ResidualAccumulator, teacher_availability_status
from .tables import _nearest_different_class


def mixed_children(mapping, labels):
    """Actual parent index and known child labels, with unknowns excluded."""
    count = int(mapping.max()) + 1
    bits = np.zeros(count, dtype=np.int64)
    valid = (labels >= 0) & (labels < 16)
    np.bitwise_or.at(bits, mapping[valid], np.left_shift(1, labels[valid]))
    return ((bits & (bits - 1)) != 0)[mapping]


def geometry_facts(frame, chains):
    """Read actual fragment parent maps, then map union support back to raw rows."""
    nrep = len(frame["segment"])
    inverse = np.asarray(frame.get("inverse", np.arange(nrep)), dtype=np.int64)
    labels = np.asarray(frame["segment"]).reshape(-1)
    mixed = np.zeros(nrep, bool)
    isolation = np.zeros(nrep, bool)
    cross_block = np.zeros(nrep, bool)
    seen = np.zeros(nrep, bool)
    for fragment, chain in zip(frame["fragment_list"], chains):
        index = np.asarray(fragment["index"], dtype=np.int64)
        if len(chain) != 4 or len(chain[0]) != len(index):
            raise RuntimeError("Replay requires four actual SerializedPooling parent links")
        coords = np.asarray(fragment["image_coord"])
        views = np.asarray(fragment["image_mask"], dtype=bool) & np.isfinite(coords).all(-1)
        views &= (coords[..., 0] >= 0) & (coords[..., 0] < 672) & (coords[..., 1] >= 0) & (coords[..., 1] < 378)
        visible = views.any(-1)
        selected_camera = np.where(views, np.arange(6), -1).max(-1)
        mapping = np.arange(len(index))
        for level, edge in enumerate(chain):
            # Isolation is assessed among immediate siblings of the actual pooling operation.
            # A parent is visually valid when any of its children provides legal evidence.
            parent_visible = np.bincount(edge, weights=visible.astype(int)) > 0
            mapping = edge[mapping]
            if level < 2:
                mixed[index] |= mixed_children(mapping, labels[index])
            groups = int(mapping.max()) + 1
            outside = np.bincount(edge, weights=(~visible).astype(int), minlength=len(parent_visible))
            isolation[index] |= parent_visible[mapping] & (outside[mapping] > 0) & views.any(-1)
            if level == 2:
                for camera in range(6):
                    rows = np.flatnonzero(selected_camera == camera)
                    if not len(rows):
                        continue
                    blocks = (coords[rows, camera, 1] // 14).astype(int) * 48 + (coords[rows, camera, 0] // 14).astype(int)
                    keys = np.unique(np.stack((mapping[rows], blocks), axis=-1), axis=0)
                    counts = np.bincount(keys[:, 0], minlength=groups)
                    cross_block[index[rows]] |= counts[mapping[rows]] >= 2
            visible = parent_visible
        seen[index] = True
    return mixed[inverse], isolation[inverse], cross_block[inverse], seen[inverse]


def projection_facts(reader, attributes, labels):
    """The near-depth mixed-block criterion uses original echoes and actual camera geometry."""
    uv = reader.scaled_uv
    depth = attributes["v3_depth"]
    known = attributes["v3_known"]
    legal = reader.raw_legal
    write_legal = legal & ~attributes["v3_reject"] if getattr(reader, "depth_gate", False) else legal
    hit = np.zeros(len(labels), bool)
    identical = np.zeros(len(labels), bool)
    for camera in range(6):
        valid = known[:, camera] & legal[:, camera] & ~attributes["v3_reject"][:, camera] & (labels >= 0) & (labels < 16)
        rows = np.flatnonzero(valid)
        if not len(rows):
            continue
        local_uv = uv[rows, camera]
        block = (local_uv[:, 1] // 14).astype(int) * 48 + (local_uv[:, 0] // 14).astype(int)
        neighbor, _, dz = _nearest_different_class(local_uv, depth[rows, camera], labels[rows], rows, 7,
                                                   block_ids=block)
        near = (neighbor >= 0) & (dz <= 0.30)
        hit[rows] |= near
        # Latest legal camera determines the actual discrete DINO block assignment.
        selected = ~write_legal[rows, camera + 1:].any(-1)
        if (neighbor >= 0).any():
            counterpart = rows[np.maximum(neighbor, 0)]
            same_selected = ~write_legal[counterpart, camera + 1:].any(-1)
            identical[rows] |= near & selected & same_selected
    # No legal view rules out A. A missing depth observation in an otherwise legal view
    # is unknown unless another view has already established the positive slice.
    observed = (~legal | known).all(-1) | hit
    return hit, identical, observed


def visible_fragmentation(reader, labels, prediction):
    """Same-class, reliably visible near-depth neighbors split across visual blocks."""
    from scipy.spatial import cKDTree

    hit = np.zeros(len(labels), dtype=bool)
    attributes = reader.attributes
    legal = reader.raw_legal
    known = attributes["v3_known"]
    for camera in range(6):
        uv = reader.scaled_uv[:, camera]
        depth = attributes["v3_depth"][:, camera]
        reliable = legal[:, camera] & known[:, camera] & ~attributes["v3_reject"][:, camera]
        block = np.floor(np.where(np.isfinite(uv), uv, 0) / 14).astype(np.int64)
        values = np.column_stack((uv / 7, depth / .30))
        for label in np.unique(labels[reliable & (labels >= 0) & (labels < 16)]):
            same = reliable & (labels == label)
            right = np.flatnonzero(same & (prediction == label))
            wrong = np.flatnonzero(same & (prediction != label) & ~hit)
            if not len(right) or not len(wrong):
                continue
            tree = cKDTree(values[right])
            for row, neighbors in zip(wrong, tree.query_ball_point(values[wrong], np.sqrt(2))):
                if not neighbors:
                    continue
                candidate = right[np.asarray(neighbors)]
                near = (np.square(uv[candidate] - uv[row]).sum(-1) <= 49) & (np.abs(depth[candidate] - depth[row]) <= .30)
                across = (block[candidate] != block[row]).any(-1)
                hit[row] = bool((near & across).any())
    return hit, ((~legal | known).all(-1) | hit)


def gradient_observations(run_dir):
    """Collect actual fixed-batch deep checks, retaining missing/failed epochs."""
    path = run_dir / "diagnostics.jsonl"
    if not path.is_file():
        return {}
    result = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        epoch = row.get("epoch")
        if epoch is None:
            continue
        cosine = (row.get("grad") or {}).get("cosine")
        result[str(epoch)] = cosine if isinstance(cosine, (int, float)) and np.isfinite(cosine) else None
    return result


def projection_pool_difference(point, output, child_valid):
    """Replay valid-only pooling on the same real features/parent IDs."""
    inverse = output["pooling_inverse"].long()
    rows = len(output["feat"])
    counts = torch.bincount(inverse[child_valid], minlength=rows)
    all_counts = torch.bincount(inverse, minlength=rows)
    mixed = (counts > 0) & (counts < all_counts)
    if not bool(mixed.any()):
        return counts > 0, False
    values = point["image_feat"]
    indices = inverse[:, None].expand_as(values)
    shape = (rows, values.shape[-1])
    original = values.new_full(shape, float("-inf")).scatter_reduce_(0, indices, values, reduce="amax")
    repeat = values.new_full(shape, float("-inf")).scatter_reduce_(0, indices, values, reduce="amax")
    masked = values.new_full(shape, float("-inf")).scatter_reduce_(
        0, indices, values.masked_fill(~child_valid[:, None], float("-inf")), reduce="amax")
    noise = (original[mixed] - repeat[mixed]).abs().max()
    change = (output["image_feat"][mixed] - masked[mixed]).abs().max()
    return counts > 0, bool(change > noise)


def load_runtime(config_path, paths_file, output):
    from experiments.fusion._ditr_base import paths as path_module, pipeline, setup
    from .host_conditions import install_host_conditions

    protocol = json.loads(config_path.read_text(encoding="utf-8"))
    paths = path_module.load(paths_file)
    path_module.enter_upstream(paths)
    from pointcept.engines.defaults import default_setup
    from pointcept.models import build_model
    from pointcept.utils.env import set_seed
    api = importlib.import_module("pointcept.models.point_transformer_v3.point_transformer_v3m1_image")
    cfg, _ = setup.build_config(paths, protocol, output, evaluate=True)
    cfg = default_setup(cfg)
    set_seed(protocol["protocol"]["seed"])
    model = build_model(cfg.model)
    family = protocol["v3"]["family"]
    if family == "point_independent_correction":
        from experiments.fusion.point_independent_correction import model as f05a
        fusion = protocol["fusion"]
        f05a.install(model, api, loss_weight=fusion["point_loss_weight"], width=fusion["projection_width"],
                    hidden=fusion["hidden_width"], conditions=protocol["v3"]["conditions"], protocol=protocol)
    else:
        if family == "invalid_visual_isolation":
            from experiments.fusion.invalid_visual_isolation import model as host
            host.install(model, api, protocol["v3"]["treatment"], host.LevelStats(enabled=False))
        elif family == "scale_division":
            from experiments.fusion.scale_division import model as host
            host.install(model, api, protocol["v3"]["treatment"], host.LevelStats(enabled=False))
        elif family != "ditr_base":
            raise ValueError(f"Unsupported routing host: {family}")
        install_host_conditions(model, api, protocol)
    pipeline.freeze_vision(model)
    return protocol, paths, cfg, model.cuda().eval(), api


def load_run(config_path, paths_file, output):
    from experiments.fusion._ditr_base import pipeline, record

    protocol, paths, cfg, model, api = load_runtime(config_path, paths_file, output)
    from pointcept.datasets import build_dataset

    cfg.data.test.test_cfg.aug_transform = record.tta_pipelines(protocol, 1)
    dataset = pipeline.condition_dataset(build_dataset(cfg.data.test), "clean")
    prepare_dataset(dataset, protocol, evaluation=True)
    if not isinstance(dataset.get_data, ConditionReader):
        dataset.get_data = ConditionReader(dataset, reliability=False, origin=False)
    elif dataset.get_data.reliability is None:
        dataset.get_data.reliability = False
    mapping = record.frame_scene_map(paths, [dataset.get_data_name(i) for i in range(len(dataset))])
    return protocol, model, api, dataset, mapping


def load_weights(model, protocol, run_dir):
    state, identity = load_weight_for_eval_with_report(run_dir / "model/model_last.pth", "last", protocol, tta=1)
    model.load_state_dict({name.removeprefix("module."): value for name, value in state["state_dict"].items()}, strict=True)
    return identity


def replay_run(config_path, paths_file, run_dir, output, *, max_frames=None):
    from experiments.fusion._ditr_base import record

    output.mkdir(parents=True, exist_ok=True)
    protocol, model, api, dataset, scene_mapping = load_run(config_path, paths_file, output / "config")
    identity = load_weights(model, protocol, run_dir)
    device = torch.device("cuda:0")
    residual = ResidualAccumulator()
    cross = ResidualAccumulator()
    isolation_count = identical_count = near_errors = 0
    isolation_scenes = set()
    overlap = {f"{image}:{other}": 0 for image in ("A", "visible_fragmentation") for other in ("C", "C0", "D")}
    chain = []
    handles = []
    projection_state = {"active": False, "changed": False, "valid": None}
    diagnostic_scenes = set()
    baseline = protocol["v3"]["model"] == "D0-V3"

    def pooling_hook(level, inputs, point):
        chain.append(point["pooling_inverse"].detach().cpu().numpy())
        if not projection_state["active"] or projection_state["changed"]:
            return
        source = inputs[0]
        if level == 0:
            uv = source["image_coord"]
            valid = source["image_mask"].bool() & torch.isfinite(uv).all(-1)
            valid &= (uv[..., 0] >= 0) & (uv[..., 0] < 672) & (uv[..., 1] >= 0) & (uv[..., 1] < 378)
            projection_state["valid"] = valid.any(-1)
        projection_state["valid"], projection_state["changed"] = projection_pool_difference(
            source, point, projection_state["valid"])

    level = 0
    for layer in model.backbone.enc.modules():
        if isinstance(layer, api.SerializedPooling):
            handles.append(layer.register_forward_hook(lambda _m, args, point, level=level: pooling_hook(level, args, point)))
            level += 1
    late = protocol["v3"]["family"] == "point_independent_correction"
    if late:
        from experiments.fusion.point_independent_correction.evaluate import frame_outputs
    try:
        with torch.inference_mode():
            for index in range(min(max_frames or len(dataset), len(dataset))):
                frame = dataset[index]
                reader = dataset.get_data
                coord, frustum, labels = reader.original
                labels = np.asarray(labels).reshape(-1)
                scene = scene_mapping[dataset.get_data_name(index)]
                chain.clear()
                projection_state["active"] = baseline and scene not in diagnostic_scenes
                if projection_state["active"]:
                    diagnostic_scenes.add(scene)
                if late:
                    frame.update(original_mask=frustum, original_views=reader.origin_legal_views)
                    heads = frame_outputs(model, frame, device, camera_names=reader.camera_names)
                    prediction = heads["fused"].argmax(-1).cpu().numpy()
                    point = heads["point"].argmax(-1).cpu().numpy()
                    geometry = list(chain)
                else:
                    # Serialized order shuffling uses torch's CPU RNG even in eval mode.
                    # Reuse the clean draw for the none intervention and restore the state
                    # afterwards so subsequent clean frames match the formal evaluation.
                    cpu_rng = torch.random.get_rng_state()
                    cuda_rng = torch.cuda.get_rng_state(device)
                    prediction = record.frame_probabilities(model, frame, device, with_loss=False)[0].argmax(-1).cpu().numpy()
                    geometry = list(chain)
                    projection_state["active"] = False
                    none = dict(frame, fragment_list=[dict(fragment, image_mask=torch.zeros_like(fragment["image_mask"])) for fragment in frame["fragment_list"]])
                    with torch.random.fork_rng(devices=[device]):
                        torch.random.set_rng_state(cpu_rng)
                        torch.cuda.set_rng_state(cuda_rng, device)
                        point = record.frame_probabilities(model, none, device, with_loss=False)[0].argmax(-1).cpu().numpy()
                if len(geometry) != len(frame["fragment_list"]) * 4:
                    raise RuntimeError("Incomplete real parent chain collection")
                mixed, isolation, f04b, seen = geometry_facts(frame, [geometry[i:i+4] for i in range(0, len(geometry), 4)])
                error = (labels >= 0) & (labels < 16) & (prediction != labels)
                a, same_vector, a_known = projection_facts(reader, reader.attributes, labels)
                near_errors += int((error & a).sum())
                identical_count += int((error & a & same_vector).sum())
                b = ~reader.raw6.any(-1) & (np.linalg.norm(coord, axis=-1) >= 30)
                c = mixed & (point != labels)
                d = point == labels if late else np.zeros(len(labels), bool)
                z = d & (reader.attributes["v3_reject"] & reader.raw_legal).any(-1)
                _, cell, cell_count = np.unique(np.floor(coord / np.array(.05)).astype(np.int64), axis=0,
                                                return_inverse=True, return_counts=True)
                c0 = cell_count[cell] > 1
                fragmentation, fragmentation_known = visible_fragmentation(reader, labels, prediction)
                full = np.ones(len(labels), bool)
                known = np.stack((a_known, full, seen, full if late else np.zeros_like(full)), axis=1)
                hit = np.stack((a, b, c, d), axis=1) & known & error[:, None]
                z_known = known[:, 3] & (~d | (~reader.raw_legal | reader.attributes["v3_known"]).all(-1) | z)
                residual.add_frame(labels, prediction, known, hit, scene_token=scene,
                                   slices={"C0": (full, error & c0), "Z": (z_known, error & z),
                                           "visible_fragmentation": (fragmentation_known, error & fragmentation),
                                           "D_none_proxy": (full, error & (point == labels)) if not late else (np.zeros_like(full), np.zeros_like(full))})
                for image, image_hit in (("A", a), ("visible_fragmentation", fragmentation)):
                    for other, other_hit in (("C", c & seen), ("C0", c0), ("D", d)):
                        overlap[f"{image}:{other}"] += int((error & image_hit & other_hit).sum())
                cross.add_frame(labels, prediction, np.stack((seen, full, full, full), axis=1),
                                np.stack((error & f04b, np.zeros_like(full), np.zeros_like(full), np.zeros_like(full)), axis=1), scene_token=scene)
                count = int(isolation.sum())
                if count:
                    isolation_count += count
                    isolation_scenes.add(scene)
                if (index + 1) % 100 == 0:
                    print(f"[routing] {index + 1}/{len(dataset)}", flush=True)
    finally:
        for handle in handles:
            handle.remove()
    # Earlier hosts have discrete, last-legal-camera DINO assignment. Once a
    # continuous visual branch exists, block identity cannot prove vector identity.
    visual_methods = {"I-continuous", "I08a", "I-layer", "I-control", "PI", "I+D2"}
    discrete = not (visual_methods & set(protocol["v3"]["conditions"]))
    ratio = identical_count / near_errors if near_errors and discrete else None
    result = residual.result(readouts={"block_vector_identical_ratio": ratio})
    result.update(identity=identity, protocol_hash=protocol["v3"]["protocol_hash"], run_id=protocol["v3"]["run_id"],
                  isolation={"scenes": len(isolation_scenes), "affected_visible_points": isolation_count},
                  overlap=overlap, gradient_observations=gradient_observations(run_dir) if late else {},
                  projection_replay_changed=projection_state["changed"] if baseline else None,
                  projection_replay_scenes=len(diagnostic_scenes),
                  f04b=cross.result()["slices"]["A"])
    if max_frames is None:
        if result["n_frames"] != 6019 or len(set(scene_mapping.values())) != 150:
            raise RuntimeError("Routing requires all 6019 development frames and 150 scenes")
        head = "fused" if late else "main"
        receipt = ingest_eval_summary(run_dir / "eval/last/tta1/clean" / head / "summary.json")
        if not np.array_equal(receipt.matrix, np.asarray(result["matrix"])):
            raise RuntimeError("Routing replay confusion does not match the completed clean evaluation")
    atomic_write_json(output / "routing.json", result)
    return result


def collect_teacher_availability(config_path, paths_file, run_dir, output):
    """Check actual training-side anchors and the host's true 10cm parent mapping."""
    from experiments.fusion._ditr_base import paths as path_module
    from .conditions.point_conditions import build_neighbor_graph

    output.mkdir(parents=True, exist_ok=True)
    protocol, paths, cfg, model, api = load_runtime(config_path, paths_file, output / "teacher_config")
    identity = load_weights(model, protocol, run_dir)
    from pointcept.datasets import build_dataset
    from pointcept.datasets.utils import collate_fn

    dataset = build_dataset(cfg.data.train)
    # Retain real configured training transforms, while carrying depth evidence
    # needed for the proposed teacher graph. Scan distinct frames (not loop copies).
    evidence_protocol = dict(protocol, condition_recipe={"components": ["B3"]})
    prepare_dataset(dataset, evidence_protocol)
    sample_to_scene = {str(row["token"]): str(row["scene_token"])
                       for row in json.loads(path_module.samples_file(paths).read_text(encoding="utf-8"))}
    scene_to_rows = {}
    for index, row in enumerate(dataset.data_list):
        scene_to_rows.setdefault(sample_to_scene[str(row["token"])], []).append(index)
    if len(scene_to_rows) != 700:
        raise RuntimeError(f"Teacher scan requires the 700 training scenes, got {len(scene_to_rows)}")

    # Visit scenes in rounds to establish broad support rapidly without
    # skipping remaining training frames if the threshold is not met.
    pooling = next(layer for layer in model.backbone.enc.modules() if isinstance(layer, api.SerializedPooling))
    parents = []
    handle = pooling.register_forward_hook(lambda _m, _a, point: parents.append(point["pooling_inverse"].detach().cpu()))
    device = torch.device("cuda:0")
    scenes, anchors, visited = set(), 0, 0
    try:
        with torch.inference_mode():
            for step in range(max(map(len, scene_to_rows.values()))):
                for scene, rows in sorted(scene_to_rows.items()):
                    if step >= len(rows):
                        continue
                    sample = dataset[rows[step]]
                    data = collate_fn([sample])
                    parents.clear()
                    model({key: value.to(device) if torch.is_tensor(value) else value for key, value in data.items()})
                    if len(parents) != 1:
                        raise RuntimeError("Host did not expose exactly one true 5cm→10cm parent mapping")
                    uv = data["image_coord"]
                    legal = data["image_mask"].bool() & torch.isfinite(uv).all(-1)
                    legal &= (uv[..., 0] >= 0) & (uv[..., 0] < 672) & (uv[..., 1] >= 0) & (uv[..., 1] < 378)
                    if "F05a-Z" in protocol["v3"]["conditions"]:
                        legal &= ~(data["v3_known"].bool() & data["v3_reject"].bool())
                    camera = (torch.arange(6).expand_as(legal).masked_fill(~legal, -1)).max(-1).values
                    selected = camera.clamp_min(0)
                    row = torch.arange(len(camera))
                    reliable = (camera >= 0) & data["v3_known"][row, selected].bool() & ~data["v3_reject"][row, selected].bool()
                    block_uv = uv[row, selected]
                    block = selected * (27 * 48) + (block_uv[:, 1] / 14).long() * 48 + (block_uv[:, 0] / 14).long()
                    graph = build_neighbor_graph(data["v3_raw_geometry"], parents[0], torch.zeros_like(camera), camera, reliable, block)
                    visited += 1
                    if graph.stats["anchors"]:
                        scenes.add(scene)
                        anchors += int(graph.stats["anchors"])
                    if len(scenes) >= 10 and anchors >= 1000:
                        break
                if len(scenes) >= 10 and anchors >= 1000:
                    break
    finally:
        handle.remove()
    result = teacher_availability_status({"train_anchor_scenes": len(scenes), "anchor_pairs_with_ge2_candidates": anchors})
    result.update(frames_scanned=visited, exhausted=(visited == len(dataset.data_list)),
                  run_id=protocol["v3"]["run_id"], protocol_hash=protocol["v3"]["protocol_hash"], identity=identity)
    atomic_write_json(output / "teacher.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--paths", required=True, type=Path)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--teacher-availability", action="store_true")
    args = parser.parse_args()
    action = collect_teacher_availability if args.teacher_availability else replay_run
    action(args.config.resolve(), args.paths.resolve(), args.run_dir.resolve(), args.out.resolve())


if __name__ == "__main__":
    main()
