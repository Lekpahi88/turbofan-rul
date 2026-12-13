import pytest
from synthetic import write_fake_subset


@pytest.fixture(scope="session")
def data_dir(tmp_path_factory):
    return write_fake_subset(tmp_path_factory.mktemp("cmapss"))
