"""HCU target specialization of the shared native LLVM plan consumer."""

from .timeline_metax_compile import MetaxLLVMTransform


class HcuLLVMTransform(MetaxLLVMTransform):
    recorder_backend = "hcu"
