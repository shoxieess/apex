"""Optional local JSONL adapter for the planner and RSI integration contract."""

import asyncio
import json

from uav_search.fleet_contracts import ExecutionDirective, TaskAssignment, TaskCancel


def submit_message(ports, message):
    if message['schema_version'] != 1:
        raise ValueError('Unsupported fleet message schema')
    command_id = message['command_id']
    if not isinstance(command_id, str) or not command_id.strip() or len(command_id) > 128:
        raise ValueError('Invalid command ID')
    route = message['source'], message['kind']
    if route == ('planner', 'TaskAssignment'):
        assignment = TaskAssignment.from_dict(message['assignment'])
        if assignment.expires_at is None:
            raise ValueError('Planner assignments require an expiry')
        return ports.submit(command_id, assignment)
    if route not in (('planner', 'TaskCancel'), ('rsi', 'ExecutionDirective')):
        raise ValueError('Message type is not allowed for this source')
    mission_id, task_id, revision = message['task_key']
    if (not isinstance(mission_id, str) or not isinstance(task_id, str) or type(revision) is not int
            or not isinstance(message['reason'], str)):
        raise ValueError('Invalid task identity or reason')
    expiry = float(message['expires_at'])
    key = mission_id, task_id, revision
    if route == ('planner', 'TaskCancel'):
        return ports.cancel(TaskCancel(command_id, key, message['reason'], expiry))
    return ports.directive(ExecutionDirective(command_id, key, message['action'], message['reason'], expiry,
                                              message.get('observation_id'), message.get('uav_id')))


async def follow_commands(ports, path):
    """Read complete appended lines and leave a partially written command pending."""
    with path.open('rb') as handle:
        while True:
            offset = handle.tell()
            line = handle.readline()
            if not line.endswith(b'\n'):
                handle.seek(offset)
                await asyncio.sleep(.15)
                continue
            try:
                submit_message(ports, json.loads(line))
            except (KeyError, TypeError, ValueError, OverflowError) as error:
                ports.emit('external_message_rejected', byte_offset=offset, reason=str(error))
