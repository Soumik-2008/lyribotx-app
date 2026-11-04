"""
Shared pytest fixtures/path setup for the LyriBotix backend test suite.

Tests are pure unit tests: they never touch MongoDB, Gemini, or JioSaavn.
The ML math modules are deliberately dependency-free so they can be tested
in isolation.
"""

import os
import sys

# Make `app.*` and `ml.*` importable when running pytest from backend/.
BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)
