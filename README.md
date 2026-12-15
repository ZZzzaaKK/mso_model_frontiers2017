# Completed

# Next Steps

- Figures for:
  - [x] firing rate in sps depending on time
  - [ ] sensitivity depending on frequency
    - what is sensitivity? -> slope of the rate difference curve around midline 
  - [ ] best-ITD depending on frequency
- Does installing sympy change output at all?

# How to Run

The project uses [uv](https://docs.astral.sh/uv/) and Python 3.12. From the
project directory, create the local `.venv` (point your editor's interpreter at
`.venv/bin/python`):

```
uv sync
```

This builds the `cochlea` package from source, so a C compiler is needed.

Then, to run:

```
uv run examples/calc_amp_mod.py --plot
```

To run the tests:

```
uv run pytest
```

The model is simulated with [Brian 2](https://brian2.readthedocs.io/). It uses
the compiled Cython backend when a working C compiler is available (compiled
code is cached in `~/.cython`) and falls back to the much slower numpy backend
otherwise.

## Notes on the dependencies

- `cochlea` is installed from a pinned commit of its git repository, because
  the PyPI release is Python 2 only. Its extensions are built with `cython<3`
  and `numpy<2`, hence the `numpy<2` pin in `pyproject.toml`.
- `thorns` is no longer used.
- Simulation results from the old Brian 1 version (kept in `old/`) can still be
  loaded and plotted by `examples/calc_amp_mod.py`.

# Glossary

$Delta R$ = difference in firing rate between the left and right MSO neurons (in spikes per second), defined as right - left.
sps = spikes per second
