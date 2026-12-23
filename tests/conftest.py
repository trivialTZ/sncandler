"""The offline tests never fetch templates.  Tests that need a set which is not on this machine are skipped, with the reason."""
import os

import pytest

from sncandler import sedgrids

os.environ["SNCANDLER_NO_DOWNLOAD"] = "1"
os.environ.setdefault("SNCANDLER_SED", str(sedgrids.cache_folder()))      # some tests use a cache folder of their own


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    report = (yield).get_result()
    if call.excinfo is not None and call.excinfo.errisinstance(sedgrids.Missing):
        report.outcome = "skipped"
        report.longrepr = (str(item.path), item.location[1] or 0, "templates not on this machine: sncandler data --sed --get")
