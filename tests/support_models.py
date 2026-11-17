import yaml

from rivwq.validation import amendments, budget, features, splits

REPO_ROOT = splits.REPO_ROOT
MODELS_PATH = REPO_ROOT / "config" / "models.yaml"
SITES_PATH = REPO_ROOT / "config" / "sites.yaml"
LOCK_PATH = REPO_ROOT / "uv.lock"
POINTER_SECTIONS = ["validation_pointers", "amendment_pointers"]


def models_text() -> str:
    return MODELS_PATH.read_text(encoding="utf-8")


def models_config() -> dict:
    return yaml.safe_load(models_text())


def validation_settings() -> dict:
    return splits.load_config()


def amendment_settings() -> dict:
    return amendments.load_amendments()


def budget_settings() -> dict:
    return budget.load_config()


def sites_settings() -> dict:
    return yaml.safe_load(SITES_PATH.read_text(encoding="utf-8"))


def pointer_names(config: dict) -> dict[str, str]:
    result = {}
    for section in POINTER_SECTIONS:
        result.update(config[section]["names"])
    return result


def resolved(config: dict) -> dict:
    result = {}
    for section in POINTER_SECTIONS:
        result.update(amendments.named_values(config[section], REPO_ROOT))
    return result


def registry() -> list[features.FeatureSet]:
    return features.build_registry(validation_settings(), amendment_settings())
