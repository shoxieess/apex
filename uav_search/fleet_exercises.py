"""Simulation-only driver for checking link loss, recovery and planner cancellation."""

import asyncio
import time

from uav_search.fleet_contracts import TaskCancel


async def exercise_degraded(runner):
    first, second = sorted(runner.vehicles)

    async def wait_for(predicate):
        while not runner.stopped():
            if predicate():
                return True
            await asyncio.sleep(.1)
        return False

    if not await wait_for(lambda: all(runner.moves.values())):
        return
    runner.set_sharing(second, False, 'injected_map_link_loss')
    frozen = runner.memory.local[second].depth_sequence
    if not await wait_for(lambda: runner.memory.local[second].depth_sequence >= frozen + 2):
        return
    runner.set_sharing(second, True, 'injected_map_link_restored')
    # Wait for a healthy decision to use the recovered publication before isolating control.
    restored_version = runner.memory.version

    def saw_restored_map():
        return any(event['kind'] == 'search_decision' and event['uav_id'] == first
                   and event['map_version'] >= restored_version and event['sources'][second]['depth'] > frozen
                   for event in runner.ports.events_after(0))

    if not await wait_for(saw_restored_map):
        return
    runner.fault(second, 'injected_vehicle_link_loss')
    steps_before = runner.moves[first]
    geometry_before = runner.memory.local[first].depth_sequence
    if not await wait_for(lambda: runner.moves[first] > steps_before
                         and runner.memory.local[first].depth_sequence > geometry_before):
        return
    runner.ports.cancel(TaskCancel('exercise-planner-cancel', runner.task.key,
                                   'degraded operation verified', time.time() + 10.))
