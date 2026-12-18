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
    def __init__(self):
        from src.features.hops import get_project
        self.mr = get_project().get_model_registry()

    def latest(self, name, allow_missing=False):
        try:
            model = self.mr.get_best_model(name, "registered_at", "max")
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
    import joblib
    return {m: joblib.load(reg.latest(PREFIX + m) / "bundle.joblib") for m in METRICS}


def load_champions(reg):
    """(bundles, infos): every champion bundle and its champion.json, keyed by metric.
    One download per model (the agents need both)."""
    import json

    import joblib
    bundles, infos = {}, {}
    for m in METRICS:
        d = reg.latest(PREFIX + m)
        bundles[m] = joblib.load(d / "bundle.joblib")
        infos[m] = json.loads((d / "champion.json").read_text())
    return bundles, infos
