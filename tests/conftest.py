"""The offline tests never fetch templates.  Tests that need a set which is not on this machine are skipped, with the reason."""
import importlib.util
import os
import socket
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))      # before the first import: this checkout, not an installed copy
from sncandler import sedgrids

os.environ["SNCANDLER_NO_DOWNLOAD"] = "1"
os.environ.setdefault("SNCANDLER_SED", str(sedgrids.cache_folder()))      # some tests use a cache folder of their own
os.environ["SNCANDLER_PRIVATE"] = os.devnull  # never merge the researcher's private table into a test


@pytest.fixture(scope="session", autouse=True)
def offline_tests():
    """Keep local fake servers working. A missing sncosmo model is a skip, an unexpected request fails."""
    resolve = socket.getaddrinfo

    def local_only(host, *args, **kwargs):
        if host not in (None, "localhost", "127.0.0.1", "::1"):
            pytest.fail("offline test attempted an external connection")
        return resolve(host, *args, **kwargs)

    def no_model_download(path):
        pytest.skip(f"sncosmo file not cached: {path}")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(socket, "getaddrinfo", local_only)
        if importlib.util.find_spec("sncosmo") is not None:
            from sncosmo import builtins
            patch.setattr(builtins.DATADIR, "_get_url", no_model_download)
        yield


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    report = (yield).get_result()
    if call.excinfo is not None and call.excinfo.errisinstance(sedgrids.Missing):
        report.outcome = "skipped"
        report.longrepr = (str(item.path), item.location[1] or 0, "templates not on this machine: sncandler data --sed --get")
