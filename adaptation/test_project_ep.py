import os, sys, runpy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, os.environ["DEEPINFER_TEST_REPO"])
from deepep_dtk import EPBuffer
import deepinfer.model_executor.parallel_utils.dtk_gpu_ep as adapter


class GuardedEPBuffer(EPBuffer):
    def dispatch(self, *args, **kwargs):
        import torch

        old = torch.cuda.get_sync_debug_mode()
        torch.cuda.set_sync_debug_mode(2)
        try:
            return super().dispatch(*args, **kwargs)
        finally:
            torch.cuda.set_sync_debug_mode(old)

    def combine(self, *args, **kwargs):
        import torch

        old = torch.cuda.get_sync_debug_mode()
        torch.cuda.set_sync_debug_mode(2)
        try:
            return super().combine(*args, **kwargs)
        finally:
            torch.cuda.set_sync_debug_mode(old)


adapter.EPBuffer = GuardedEPBuffer
runpy.run_path(
    str(Path(os.environ["DEEPINFER_TEST_REPO"]) / "deployment/dtk-fp8/tests/test_gpu_ep_adapter.py"),
    run_name="__main__",
)
