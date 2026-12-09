from .torch_v3 import (
    XenoV3Linear,
    XenoV3SpearSwiGLUFFN,
    detect_isa,
    load_xeno_v3_lib,
    repack_all_xeno_v3,
    spear_mhc_sinkhorn,
    spear_rmsnorm,
    spear_softmax,
    spear_v3_swiglu,
    verify_all_xeno_v3_bit_exact,
)

__version__ = "0.7.0"

__all__ = [
    "__version__",
    "XenoV3Linear",
    "XenoV3SpearSwiGLUFFN",
    "detect_isa",
    "load_xeno_v3_lib",
    "repack_all_xeno_v3",
    "spear_mhc_sinkhorn",
    "spear_rmsnorm",
    "spear_softmax",
    "spear_v3_swiglu",
    "verify_all_xeno_v3_bit_exact",
]
