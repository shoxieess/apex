import numpy as np
import pytest

from uav_search.demo import demo_evidence


@pytest.mark.parametrize('missing', [None, 'actions', 'motion', 'semantic_map'])
def test_demo_requires_closed_loop_execution_not_navigation_accuracy(missing):
    frames = [{'position': [x, 0, -10], 'elapsed_s': x}
              for x in ([0, 0, 0] if missing == 'motion' else [0, 2, 4])]
    maps = {name: np.ones((2, 2, 2, 2) if name == 'attraction' else (2, 2, 2))
            for name in ['attraction', 'exploration', 'obstacle']}
    if missing == 'semantic_map':
        maps['attraction'] *= 0
    status = {'completed_actions': 0 if missing == 'actions' else 3,
              'planning_cycles': 2, 'detection_cycles': 4,
              'detection_success': False}
    result = demo_evidence(frames, maps, status)
    assert result['pipeline_operational'] == (missing is None)


@pytest.mark.parametrize('completed', [0, 3])
def test_recorded_ppo_inferences_are_separate_from_guided_flight_commands(completed):
    frames = [{'position': [x, 0, -10], 'elapsed_s': x} for x in [0, 2, 4]]
    maps = {name: np.ones((2, 2, 2, 2) if name == 'attraction' else (2, 2, 2))
            for name in ['attraction', 'exploration', 'obstacle']}
    status = {'completed_actions': completed, 'ppo_actions': 0,
              'policy_inferences_recorded': 3, 'planning_cycles': 2, 'detection_cycles': 4}
    result = demo_evidence(frames, maps, status)
    assert result['pipeline_operational'] == bool(completed)
    assert result['policy_inferences_recorded'] == 3
    assert result['ppo_actions'] == 0
