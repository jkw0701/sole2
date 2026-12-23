"""sole_ctrl on a simulated robot in real time, and what it does when something breaks.

Needs an export of trained networks in outputs/robot and the programs of deploy/controller:
cmake --build outputs/controller_build --target sole_ctrl dds_bridge
"""

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
READY = (ROOT / "outputs/robot/robot.json").exists() and all(
    (ROOT / "outputs/controller_build" / name).exists() for name in ("sole_ctrl", "dds_bridge")
)
TOO_BUSY = 3
"""Exit code of a test that failed because the simulator could not keep up with the clock."""
RUNS = {
    "walks up stairs with its own maps": ["--kind", "stairs_up", "--level", "2"],
    "goes where the sticks point": ["--kind", "rough", "--level", "2", "--tour"],
    "refuses another kind of robot": ["--flat", "--fault", "type"],
    "refuses to share the motors": ["--flat", "--fault", "other"],
    "goes limp without data": ["--flat", "--fault", "data"],
    "goes limp when it falls": ["--flat", "--fault", "fall"],
    "goes limp when a torque is not a number": ["--flat", "--fault", "numbers"],
    "stands when the maps stop": ["--kind", "rough", "--level", "2", "--fault", "maps"],
}


def start(name: str, log: Path) -> subprocess.Popen:
    command = [sys.executable, "scripts/live_test.py", "outputs/robot", "--log", str(log)]
    return subprocess.Popen(
        command + RUNS[name], cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
    )


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """All at once, three at a time: each is a network of its own and takes 20 to 40 s."""
    out, waiting, running = {}, list(RUNS), {}
    while waiting or running:
        while waiting and len(running) < 3:
            name = waiting.pop(0)
            running[name] = start(name, tmp_path_factory.mktemp("log"))
        name = next(iter(running))
        text, _ = running[name].communicate(timeout=90)
        out[name] = running.pop(name).returncode, text
    return out


@pytest.mark.skipif(not READY, reason="needs outputs/robot and outputs/controller_build")
@pytest.mark.parametrize("name", RUNS)
def test_the_robots_programs(runs, name, tmp_path):
    code, text = runs[name]
    if code == TOO_BUSY:  # once more, alone
        again = start(name, tmp_path)
        text, _ = again.communicate(timeout=90)
        code = again.returncode
    if code == TOO_BUSY:
        pytest.skip("this computer is too busy to simulate in real time")
    assert code == 0, text[-1500:]
