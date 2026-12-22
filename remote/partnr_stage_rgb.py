"""Verify two RGB sensors against the bare stage geometry of a PARTNR house."""
import json
import sys
from pathlib import Path
import habitat_sim
import numpy as np

stage = Path("data/hssd-hab/stages/102817140.glb").resolve()
config = habitat_sim.SimulatorConfiguration()
config.scene_id = str(stage)
furnished = '--furnished' in sys.argv
if furnished:
    dataset = stage.parent.parent
    config.scene_dataset_config_file = str(dataset/'hssd-hab-partnr.scene_dataset_config.json')
    config.scene_id = '102817140'
    config.enable_physics = True
    scene = json.loads((dataset/'scenes-partnr-filtered/102817140.scene_instance.json').read_text())
agents = []
for _ in range(2):
    agent = habitat_sim.agent.AgentConfiguration()
    sensor = habitat_sim.CameraSensorSpec()
    sensor.uuid = 'rgb'
    sensor.sensor_type = habitat_sim.SensorType.COLOR
    sensor.resolution = [128,128]
    agent.sensor_specifications = [sensor]
    agents.append(agent)
with habitat_sim.Simulator(habitat_sim.Configuration(config,agents)) as sim:
    if furnished:
        rigid = len(sim.get_rigid_object_manager().get_object_handles())
        articulated = len(sim.get_articulated_object_manager().get_object_handles())
        print(json.dumps(dict(rigid=rigid,articulated=articulated)),flush=True)
        assert rigid == len(scene['object_instances'])
        assert articulated == len(scene['articulated_object_instances'])
    assert sim.pathfinder.is_loaded or sim.recompute_navmesh(sim.pathfinder, habitat_sim.NavMeshSettings())
    sim.pathfinder.seed(42)
    for i in range(2):
        state = habitat_sim.AgentState()
        state.position = sim.pathfinder.get_random_navigable_point()
        sim.initialize_agent(i,state)
        rgb = sim.get_sensor_observations(i)['rgb'][:,:,:3]
        assert rgb.shape == (128,128,3) and rgb.std() > 1
        np.save('{}-view-{}.npy'.format('furnished' if furnished else 'stage',i),rgb)
        print(json.dumps(dict(agent=i,shape=rgb.shape,sd=float(rgb.std()))),flush=True)
