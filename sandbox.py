"""Runs a command as the user aod-agent: no network, no view of /home or /data, and no GPU unless it is given one."""
import subprocess, sys
from pathlib import Path

PYTHON, PACKAGES = Path(sys.base_prefix).resolve(), next(p for p in sys.path if p.endswith("site-packages"))


def run(cmd, mounts, seconds, gpu=None, limit=20_000):
    """mounts: {path inside /home: (path outside, writable)}. Starts in /home/work. Returns (exit code, output)."""
    props = dict(User="aod-agent", UMask="0000", WorkingDirectory="/home/work", PrivateNetwork="yes", DevicePolicy="closed", PrivateDevices="yes", PrivateTmp="yes",
                 PrivateIPC="yes", NoNewPrivileges="yes", CapabilityBoundingSet="", ProtectSystem="strict", ProtectProc="invisible", ProtectKernelTunables="yes",
                 ProtectControlGroups="yes", RestrictSUIDSGID="yes", RestrictNamespaces="yes", TemporaryFileSystem="/home:mode=0755", InaccessiblePaths="-/data",
                 MemoryMax="16G", CPUQuota="200%", TasksMax="512", RuntimeMaxSec=int(seconds), KillMode="control-group")
    env = dict(HOME="/tmp", PATH="/home/python/bin:/usr/bin:/bin", PYTHONPATH="/home/packages", PYTHONDONTWRITEBYTECODE="1", MPLCONFIGDIR="/tmp", MPLBACKEND="Agg",
               OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", LANG="C.UTF-8", TORCHINDUCTOR_CACHE_DIR="/home/cache", CUDA_VISIBLE_DEVICES="")
    allow = []
    if gpu is not None:
        uuid = subprocess.run(["nvidia-smi", f"--id={gpu}", "--query-gpu=uuid", "--format=csv,noheader"], capture_output=True, text=True, check=True).stdout.strip()
        props |= dict(PrivateDevices="no", SupplementaryGroups=Path(f"/dev/nvidia{gpu}").group())  # the group that may open GPUs, for this process only
        env |= dict(CUDA_VISIBLE_DEVICES=uuid)
        allow = [f"DeviceAllow=/dev/{d} rw" for d in (f"nvidia{gpu}", "nvidiactl", "nvidia-uvm", "nvidia-uvm-tools")]
    binds = [f"Bind{'' if rw else 'ReadOnly'}Paths={src}:/home/{dst}" for dst, (src, rw) in {**mounts, "python": (PYTHON, False), "packages": (PACKAGES, False)}.items()]
    p = subprocess.run(["sudo", "-n", "systemd-run", "--quiet", "--wait", "--pipe", "--collect", *(f"--property={x}" for x in [*(f"{k}={v}" for k, v in props.items()), *allow, *binds]),
                        *(f"--setenv={k}={v}" for k, v in env.items()), "/bin/bash", "-c", cmd], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    out = p.stdout.decode(errors="replace")
    return p.returncode, out if len(out) <= limit else out[:limit // 2] + "\n... cut ...\n" + out[-limit // 2:]
