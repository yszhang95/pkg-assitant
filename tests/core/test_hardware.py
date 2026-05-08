from pkg_assistant.core.hardware.probe import probe_hardware
from pkg_assistant.core.hardware.schemas import HardwareInfo


def test_probe_hardware_returns_hardwareinfo():
    hw = probe_hardware()
    assert isinstance(hw, HardwareInfo)
    assert hw.cpu_count_logical >= 1
    assert hw.cpu_count_physical >= 1
    assert hw.ram_total_gb > 0
    assert hw.python_version
    assert isinstance(hw.gpus, list)
    assert hw.total_vram_gb >= 0
