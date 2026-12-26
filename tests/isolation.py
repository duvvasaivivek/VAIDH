import tempfile
from unittest.mock import patch


def isolate(case):
    directory = tempfile.TemporaryDirectory()
    case.addCleanup(directory.cleanup)
    environment = patch.dict('os.environ', {'VAIDH_WORKSPACE_DIR': directory.name, 'VAIDH_DEMO': '0'})
    environment.start()
    case.addCleanup(environment.stop)
