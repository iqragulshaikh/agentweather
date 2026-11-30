"""Model registry: Hopsworks in production, a local folder for testing.

Convention: the LATEST registered version of 'aw_<metric>' is the champion. A new
version is registered only when the champion changes (or its weights are refreshed).
Every artifact folder holds bundle.joblib (the model) and champion.json (its config
and validation scores).
"""
import shutil
from pathlib import Path

PREFIX = "aw_"
METRICS = ["aqi", "humidity", "temp_c", "wind_speed_ms", "uv_index", "wind_dir_deg",
           "rain_prob", "precip_mm"]


class RegistryError(RuntimeError):
    pass


class LocalRegistry:
    def __init__(self, root="registry_local"):
        self.root = Path(root)

    def _versions(self, name):
        d = self.root / name
        return sorted(int(p.name[1:]) for p in d.glob("v*") if p.name[1:].isdigit()) if d.exists() else []

    def latest(self, name, allow_missing=False):
        v = self._versions(name)
        if v:
            return self.root / name / f"v{v[-1]}"
        if allow_missing:
            return None
        raise RegistryError(f"no model '{name}' in the registry. First run? use --init")

    def register(self, name, src_dir, metrics, description):
        v = max(self._versions(name), default=0) + 1
        shutil.copytree(src_dir, self.root / name / f"v{v}")
        return v


class HopsworksRegistry:
    """Uses only calls that are documented: mr.python.create_model(...), model.save(dir),
    mr.get_best_model(name, metric, 'max'), model.download()."""

    def __init__(self):
        from src.features.hops import get_project
        self.mr = get_project().get_model_registry()

    def latest(self, name, allow_missing=False):
        try:
            model = self.mr.get_best_model(name, "registered_at", "max")   # newest registration
            return Path(model.download())
        except Exception as e:
            if allow_missing:
                return None
            raise RegistryError(f"could not read '{name}' from the registry "
                                f"({type(e).__name__}: {e}). First run? use --init") from e

    def register(self, name, src_dir, metrics, description):
        model = self.mr.python.create_model(name=name, metrics=metrics, description=description)
        model.save(str(src_dir))
        return getattr(model, "version", None)


def open_registry(kind):
    return HopsworksRegistry() if kind == "hopsworks" else LocalRegistry()


def load_bundles(reg):
    """All champion bundles, keyed by metric (what predict.forecast_frame expects)."""
    import joblib
    out = {}
    for m in METRICS:
        out[m] = joblib.load(reg.latest(PREFIX + m) / "bundle.joblib")
    return out