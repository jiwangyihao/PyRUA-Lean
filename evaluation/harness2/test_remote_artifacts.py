"""Exercise RoboCasa's public artifact calls through the same JSON boundary as a real run."""
import json
from types import SimpleNamespace

from episode import RemoteBackend
from remote_bridge import Simulator
from pyrualean.robocasa import RobocasaRobot


def test_success_criteria_reads_session_file_without_redirecting_step_reads(tmp_path):
    (tmp_path / 'success_criteria.md').write_text('the episode predicate')
    (tmp_path / 'step-2').mkdir()
    (tmp_path / 'step-2/success_criteria.md').write_text('step-specific bytes')

    class Files:
        def artifact(self, name, step=-1):
            directory = tmp_path if step is None else tmp_path / f'step-{step}'
            return (directory / name).read_bytes()

    bridge = Simulator(SimpleNamespace(root=tmp_path))
    bridge.toolkit, bridge.episode, bridge.backend = object(), 'fixture', Files()
    client = RemoteBackend('http://127.0.0.1', 'fixture', 'unused-in-process')
    client.rpc = lambda op, **args: bridge.dispatch(json.loads(json.dumps(dict(op=op, episode='fixture', **args))))
    robot = RobocasaRobot(client, primitives='no-vla')
    assert robot.success_criteria() == 'the episode predicate'
    assert robot.artifact('success_criteria.md', step=2) == b'step-specific bytes'
