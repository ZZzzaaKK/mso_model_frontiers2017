import brian2
import pytest

# The tests are tiny; the pure numpy backend avoids compilation overhead.
brian2.prefs.codegen.target = 'numpy'


@pytest.fixture(autouse=True)
def fresh_brian_scope():
    brian2.start_scope()
    brian2.defaultclock.dt = 20e-6 * brian2.second
    yield
