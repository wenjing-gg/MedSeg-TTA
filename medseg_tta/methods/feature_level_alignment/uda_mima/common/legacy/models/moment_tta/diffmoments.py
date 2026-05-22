from importlib import import_module as _import_module

_module = _import_module("medseg_tta.methods.prior_estimation.pass.common.legacy.models.moment_tta.diffmoments")
__all__ = getattr(_module, "__all__", [name for name in vars(_module) if not name.startswith("_")])
globals().update({name: getattr(_module, name) for name in __all__})
