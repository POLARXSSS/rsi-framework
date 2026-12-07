"""Record bounded pytest failure metadata for development assessments."""

import json
import sys

import pytest


_FRAME = "\x1eRSI_FAILURE_DETAILS "
_MAX_FAILURES = 16

_failures: dict[str, dict[str, str]] = {}


def _identifier(value: object) -> bool:
    return isinstance(value, str) and len(value) <= 96 and value.isidentifier()


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    test_id = report.nodeid
    if (not report.failed or call.excinfo is None or len(_failures) >= _MAX_FAILURES
            or len(test_id) > 256 or test_id in _failures):
        return

    error = call.excinfo.value
    exception_type = type(error).__name__
    if not _identifier(exception_type):
        return
    failure = {"test_id": test_id, "exception_type": exception_type}
    if type(error) is AttributeError:
        name = error.name
        object_type = type(error.obj).__name__
        if _identifier(name) and _identifier(object_type):
            failure.update(object_type=object_type, missing_attribute=name)
    _failures[test_id] = failure


def pytest_sessionfinish(session, exitstatus):
    if not _failures:
        return
    try:
        sys.stderr.write(_FRAME + json.dumps(list(_failures.values()), ensure_ascii=False) + "\n")
        sys.stderr.flush()
    except (OSError, UnicodeError):
        # A diagnostic write failure must not change the pytest result.
        pass
