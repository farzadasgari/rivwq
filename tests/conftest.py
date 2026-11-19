import pytest

from tests import support_runner_models


@pytest.fixture(scope="session")
def model_sources(tmp_path_factory):
    return support_runner_models.write_sources(tmp_path_factory.mktemp("model_sources"))
