"""Run an agent's shell command as the low-privilege user: no GPU, no network, no view of this machine's homes or data."""
import subprocess, sys, uuid
from pathlib import Path

USER = "aod-agent"
VENV, PYROOT = Path(sys.prefix), Path(sys.base_prefix).resolve()
LIMIT = 20_000


def gpu_uuid(i):
    return subprocess.run(["nvidia-smi", f"--id={i}", "--query-gpu=uuid", "--format=csv,noheader"], capture_output=True, text=True, check=True).stdout.strip()


def command(work, cmd, timeout, gpu=None, mounts=(), setenv=None):
    """gpu: index of the one GPU it may use. mounts: extra (source, target, writable)."""
    unit = f"aod-sbx-{uuid.uuid4().hex[:12]}"
    props = dict(User=USER, Group=USER, UMask="0000", WorkingDirectory="/home/work", PrivateNetwork="yes", DevicePolicy="closed", PrivateDevices="yes",
                 NoNewPrivileges="yes", CapabilityBoundingSet="", ProtectSystem="strict", ProtectProc="invisible", PrivateTmp="yes",
                 PrivateIPC="yes", ProtectKernelTunables="yes", ProtectControlGroups="yes", RestrictSUIDSGID="yes", RestrictNamespaces="yes",
                 InaccessiblePaths="/data", MemoryMax="10G", CPUQuota="150%", TasksMax="256", RuntimeMaxSec=str(timeout), KillMode="control-group")
    if gpu is not None:
        props |= dict(PrivateDevices="no", MemoryMax="40G", CPUQuota="400%", DeviceAllow="/dev/nvidiactl rw",
                      SupplementaryGroups=Path(f"/dev/nvidia{gpu}").group())  # the group that may open GPUs, for this process only
    args = ["sudo", "-n", "systemd-run", "--quiet", "--wait", "--pipe", "--collect", f"--unit={unit}"]
    args += [f"--property={k}={v}" for k, v in props.items()]
    if gpu is not None:
        args += [f"--property=DeviceAllow={d} rw" for d in (f"/dev/nvidia{gpu}", "/dev/nvidia-uvm", "/dev/nvidia-uvm-tools")]
    args += [f"--property=Bind{'' if rw else 'ReadOnly'}Paths={src}:{dst}" for src, dst, rw in mounts]
    # An empty /home holds only the workspace and Python. The venv points at PYROOT, so mount that at a fixed place and use PYTHONPATH.
    args += ["--property=TemporaryFileSystem=/home:mode=0755", f"--property=BindPaths={work}:/home/work",
             f"--property=BindReadOnlyPaths={PYROOT}:/home/python {VENV}/lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages:/home/site"]
    env = dict(HOME="/tmp", PATH="/home/python/bin:/usr/bin:/bin", PYTHONPATH="/home/site", PYTHONDONTWRITEBYTECODE="1", MPLCONFIGDIR="/tmp", MPLBACKEND="Agg",
               OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", LANG="C.UTF-8", CUDA_VISIBLE_DEVICES="" if gpu is None else gpu_uuid(gpu)) | (setenv or {})
    args += [f"--setenv={k}={v}" for k, v in env.items()]
    return args + ["/bin/bash", "-c", cmd]


def run(work, cmd, timeout=300):
    timeout = max(1, min(int(timeout), 1200))
    try:
        r = subprocess.run(command(work, cmd, timeout), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout + 30)
        code, out = r.returncode, r.stdout.decode(errors="replace")
    except subprocess.TimeoutExpired as e:
        code, out = 124, (e.stdout or b"").decode(errors="replace")
    if len(out) > LIMIT:
        out = out[:LIMIT // 2] + f"\n... {len(out) - LIMIT} characters cut ...\n" + out[-LIMIT // 2:]
    return code, out


def make_workspace(work):
    """Writable by the sandbox user. Parents under /data are private to the owner, so only the sandbox mount reaches it.
    The sticky bit plus our ownership stop the agent from swapping wiki/ or results/ for a symlink that we would then follow."""
    work = Path(work)
    for d, mode in (("", 0o1777), ("wiki", 0o777), ("results", 0o755), ("code", 0o755)):
        (work / d).mkdir(parents=True, exist_ok=True)
        (work / d).chmod(mode)
