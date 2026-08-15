"""Start the planner server for the caller, so a run is one command instead of three.

Why a subprocess and not an in-process model, now that both agents want `jaeho_qwen`: the two
checkpoints were trained by two different clones of Qwen-VL-Series-Finetune, and both clones ship a
top-level `dataset` package. Their `data_utils` are *not* interchangeable -- jaeho's `get_image_info`
runs `_pad_extreme_aspect` first and junhwan's has no such function -- so whichever import lands
first silently decides how the other agent's images are preprocessed. A separate process keeps each
agent resolving to the code that trained it.

The server is launched with the same `run_planner.sh` a person would use, waited on until /health
answers, and terminated when the run ends (including on exception, via the context manager).
"""
from __future__ import annotations

import atexit
import os
import signal
import subprocess
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
LAUNCHER = os.path.join(HERE, "servers", "run_planner.sh")


class ManagedPlanner:
    """Owns a planner server for the lifetime of a run."""

    def __init__(self, *, gpu: int, port: int, model: str | None = None,
                 log_path: str | None = None, timeout: float = 1800.0):
        self.url = f"http://127.0.0.1:{port}"
        self.timeout = timeout
        env = dict(os.environ, PLANNER_GPU=str(gpu), PLANNER_PORT=str(port))
        env.pop("CUDA_VISIBLE_DEVICES", None)   # the launcher sets it from PLANNER_GPU
        if model:
            env["PLANNER_MODEL"] = model
        self.log = open(log_path, "w") if log_path else subprocess.DEVNULL
        print(f"[planner] launching on GPU {gpu}, port {port}"
              + (f", log {log_path}" if log_path else ""))
        # its own process group, so terminating it does not depend on how this script was started
        self.proc = subprocess.Popen(["bash", LAUNCHER], env=env,
                                     stdout=self.log, stderr=subprocess.STDOUT,
                                     start_new_session=True)
        atexit.register(self.stop)

    def wait_ready(self) -> None:
        deadline = time.time() + self.timeout
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"planner exited with code {self.proc.returncode}; see its log")
            try:
                with urllib.request.urlopen(f"{self.url}/health", timeout=5) as r:
                    if r.status == 200:
                        print(f"[planner] ready at {self.url}")
                        return
            except Exception:
                time.sleep(5)
        raise TimeoutError(f"planner not ready after {self.timeout:.0f}s")

    def stop(self) -> None:
        proc = getattr(self, "proc", None)
        if proc is None or proc.poll() is not None:
            return
        print("[planner] stopping")
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            proc.wait(timeout=30)
        except Exception:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                pass
        finally:
            if self.log is not subprocess.DEVNULL:
                self.log.close()

    def __enter__(self):
        self.wait_ready()
        return self

    def __exit__(self, *exc):
        self.stop()
        return False
