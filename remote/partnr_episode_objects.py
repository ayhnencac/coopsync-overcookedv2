"""Check the official episode's movable object meshes, collision assets and transforms."""
import ast
import __future__
import gzip
import sys
import os
from itertools import zip_longest
import json
from pathlib import Path

import habitat_sim
import magnum as mn
import numpy as np

data = Path('data').resolve()
episode = json.load(gzip.open(data/'datasets/partnr_episodes/v0_0/val_mini.json.gz'))['episodes'][0]
cfg = habitat_sim.SimulatorConfiguration()
house = data/'hssd-hab'
cfg.scene_dataset_config_file = str(house/'hssd-hab-partnr.scene_dataset_config.json')
cfg.scene_id = episode['scene_id']
cfg.enable_physics = True
rgb_mode = "--rgb" in sys.argv
cfg.create_renderer = rgb_mode
agents = [habitat_sim.agent.AgentConfiguration() for _ in range(2)]
if rgb_mode:
    for agent_config in agents:
        camera = habitat_sim.CameraSensorSpec()
        camera.uuid = "rgb"
        camera.sensor_type = habitat_sim.SensorType.COLOR
        camera.resolution = [128, 128]
        labels = habitat_sim.CameraSensorSpec()
        labels.uuid = "instance"
        labels.sensor_type = habitat_sim.SensorType.SEMANTIC
        labels.resolution = camera.resolution
        agent_config.sensor_specifications = [camera, labels]
with habitat_sim.Simulator(habitat_sim.Configuration(cfg, agents)) as sim:
    templates = sim.get_object_template_manager()
    objects = sim.get_rigid_object_manager()
    loaded = {}
    for filename, matrix in episode['rigid_objs']:
        paths = [Path(p)/filename for p in episode['additional_obj_config_paths']]
        path, = [p.resolve() for p in paths if p.is_file()]
        tid, = templates.load_configs(str(path))
        obj = objects.add_object_by_template_id(tid)
        loaded[filename.split(".")[0]] = obj
        expected = np.asarray(matrix)
        obj.transformation = mn.Matrix4(*[mn.Vector4(col) for col in expected.T])
        assert np.allclose(np.asarray(obj.transformation),expected,atol=1e-4)
        assert np.allclose(np.asarray(obj.translation),expected[:3,3],atol=1e-4)
    print(json.dumps(dict(scene=episode['scene_id'], objects=len(objects.get_object_handles()),
                          predicates=len(episode['evaluation_propositions']))),flush=True)

    # Use the exact upstream geometry functions without importing visualization dependencies.
    props = episode['evaluation_propositions']
    target = props[0]['args']['receptacle_handles'][0].split('_:')[0]
    candidates = objects.get_object_handles(target)
    assert len(candidates) == 1, candidates
    table = objects.get_object_by_handle(candidates[0])
    print(json.dumps(dict(table=table.handle)), flush=True)
    source = Path("../partnr-planner-main/third_party/habitat-lab/habitat-lab/habitat/sims/habitat_simulator/sim_utilities.py")
    names = {"get_bb_corners", "get_global_keypoints_from_bb", "object_keypoint_cast", "above"}
    module = ast.parse(source.read_text())
    module.body = [fn for fn in module.body if isinstance(fn, ast.FunctionDef) and fn.name in names]
    assert len(module.body) == len(names)
    namespace = {"habitat_sim": habitat_sim, "mn": mn}
    exec(compile(module, str(source), "exec", flags=__future__.annotations.compiler_flag), namespace)
    def over_table(obj):
        return table.object_id in namespace["above"](sim, obj)
    targets = [loaded[p['args']['object_handles'][0].split('_:')[0]] for p in props]
    for target_id, target_object in enumerate(targets, start=9001):
        target_object.semantic_id = target_id
    pf = sim.pathfinder
    assert pf.is_loaded or sim.recompute_navmesh(pf, habitat_sim.NavMeshSettings())
    seed = int(os.environ.get("ROUTE_SEED", 42))
    pf.seed(seed)
    routes = []
    for index, obj in enumerate(targets[:2]):
        goal = pf.snap_point(obj.translation)
        route = habitat_sim.ShortestPath()
        route.requested_end = goal
        for attempt in range(200):
            start = pf.get_random_navigable_point()
            route.requested_start = start
            if pf.find_path(route) and 2 < route.geodesic_distance < 10:
                break
        else:
            raise RuntimeError("No reachable starting point")
        state = habitat_sim.AgentState()
        state.position = start
        agent = sim.initialize_agent(index, state)
        follower = sim.make_greedy_follower(index, goal_radius=0.4)
        actions = follower.find_path(goal)
        routes.append((agent, goal, actions, route.geodesic_distance, obj.translation))
    if rgb_mode:
        previous = [sim.get_sensor_observations(i)["rgb"][:,:,:3].copy() for i in range(2)]
        frame_changes = [[], []]
        target_pixels = [[], []]
        samples = [[], []]
    for joint_action in zip_longest(*(r[2] for r in routes)):
        for index, action in enumerate(joint_action):
            if action is not None:
                routes[index][0].act(action)
        if rgb_mode:
            for index in range(2):
                observation = sim.get_sensor_observations(index)
                frame = observation["rgb"][:,:,:3]
                if "ROUTE_SEED" in os.environ:
                    samples[index].append(frame.copy())
                target_pixels[index].append([int(np.count_nonzero(observation["instance"] == label))
                                             for label in range(9001, 9001+len(targets))])
                assert frame.shape == (128, 128, 3)
                frame_changes[index].append(float(np.abs(frame.astype(float)-previous[index]).mean()))
                previous[index] = frame.copy()
    for index, (agent, goal, actions, initial_distance, obj_position) in enumerate(routes):
        distance = float(np.linalg.norm(agent.get_state().position - goal))
        print(json.dumps(dict(agent=index, initial_geodesic=initial_distance,
                              actions=sum(a is not None for a in actions),
                              final_distance=distance,
                              object_offset=float(np.linalg.norm(goal-np.asarray(obj_position))))), flush=True)
        assert distance < 0.5
        if rgb_mode:
            counts = np.asarray(target_pixels[index])
            print(json.dumps(dict(agent=index, target_visible_frames=(counts > 0).sum(0).tolist(),
                                  max_target_pixels=counts.max(0).tolist())), flush=True)
            changes = np.asarray(frame_changes[index])
            assert (changes > 1).any()
            print(json.dumps(dict(agent=index, observations=len(changes)+1,
                                  changed=int((changes > 1).sum()))), flush=True)
    if rgb_mode:
        counts = np.asarray(target_pixels)
        if "ROUTE_SEED" in os.environ:
            out = Path("routes")
            out.mkdir(exist_ok=True)
            np.savez_compressed(out / f"route-{seed}.npz", rgb=np.asarray(samples), pixels=counts)
        for threshold in (1, 16, 64):
            a, b = counts >= threshold
            print(json.dumps(dict(min_pixels=threshold, only_a=int((a & ~b).sum()),
                                  only_b=int((b & ~a).sum()), both=int((a & b).sum()),
                                  neither=int((~a & ~b).sum()))), flush=True)
    before = [over_table(o) for o in targets]
    center = table.transformation.transform_point(table.aabb.center())
    for i,obj in enumerate(targets):
        obj.translation = center + mn.Vector3((i-1)*0.12,1,0)
    after = [over_table(o) for o in targets]
    print(json.dumps(dict(before=before,after=after)),flush=True)
    assert before == [False]*3 and after == [True]*3
