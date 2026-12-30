"""Runs a command as the user aod-agent, in a systemd service of its own.

It has no network, cannot see /home or /data, and has no GPU unless it is given one. What it needs is mounted in an otherwise empty /home."""
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

USER = "aod-agent"
MAX_OUTPUT = 20_000

PROPERTIES = {
    "User": USER, "UMask": "0000", "NoNewPrivileges": "yes", "CapabilityBoundingSet": "", "RestrictSUIDSGID": "yes", "RestrictNamespaces": "yes",
    "WorkingDirectory": "/home/work", "TemporaryFileSystem": "/home:mode=0755", "InaccessiblePaths": "-/data", "ProtectSystem": "strict",
    "ProtectProc": "invisible", "ProtectKernelTunables": "yes", "ProtectControlGroups": "yes", "PrivateTmp": "yes", "PrivateIPC": "yes",
    "PrivateNetwork": "yes", "PrivateDevices": "yes", "DevicePolicy": "closed",
    "MemoryMax": "16G", "CPUQuota": "200%", "TasksMax": "512", "KillMode": "control-group",
}
ENVIRONMENT = {
    "HOME": "/tmp", "PATH": "/home/python/bin:/usr/bin:/bin", "PYTHONPATH": "/home/packages", "PYTHONDONTWRITEBYTECODE": "1", "LANG": "C.UTF-8",
    "MPLCONFIGDIR": "/tmp", "MPLBACKEND": "Agg", "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2", "TORCHINDUCTOR_CACHE_DIR": "/home/cache",
    "CUDA_VISIBLE_DEVICES": "",
}


@dataclass
class Mount:
    source: Path
    target: str              # inside /home
    writable: bool = False


PYTHON = [
    Mount(Path(sys.base_prefix).resolve(), "python"),
    Mount(Path(next(p for p in sys.path if p.endswith("site-packages"))), "packages"),
]


def run(command, mounts, seconds, gpu=None):
    """Returns (exit code, output). Starts in /home/work."""
    properties = [f"{k}={v}" for k, v in {**PROPERTIES, "RuntimeMaxSec": int(seconds)}.items()]
    environment = dict(ENVIRONMENT)
    if gpu is not None:
        properties += gpu_properties(gpu)
        environment["CUDA_VISIBLE_DEVICES"] = gpu_uuid(gpu)
    for m in [*mounts, *PYTHON]:
        properties.append(f"{'BindPaths' if m.writable else 'BindReadOnlyPaths'}={m.source}:/home/{m.target}")

    service = ["sudo", "-n", "systemd-run", "--quiet", "--wait", "--pipe", "--collect"]
    service += [f"--property={p}" for p in properties] + [f"--setenv={k}={v}" for k, v in environment.items()]
    done = subprocess.run([*service, "/bin/bash", "-c", command], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    return done.returncode, shorten(done.stdout.decode(errors="replace"))


def gpu_properties(gpu):
    """Access to this GPU and no other. The group that may open GPUs is added for this process only."""
    devices = [f"nvidia{gpu}", "nvidiactl", "nvidia-uvm", "nvidia-uvm-tools"]
    group = Path(f"/dev/nvidia{gpu}").group()
    return ["PrivateDevices=no", f"SupplementaryGroups={group}", *(f"DeviceAllow=/dev/{d} rw" for d in devices)]


def gpu_uuid(gpu):
    query = ["nvidia-smi", f"--id={gpu}", "--query-gpu=uuid", "--format=csv,noheader"]
    return subprocess.run(query, capture_output=True, text=True, check=True).stdout.strip()


def shorten(text):
    half = MAX_OUTPUT // 2
    return text if len(text) <= MAX_OUTPUT else f"{text[:half]}\n... cut ...\n{text[-half:]}"
