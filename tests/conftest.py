"""Tests run without whatever plugins happen to be installed."""

import os

os.environ['OZEN_INSTALLED_PLUGINS'] = '0'
