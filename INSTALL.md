## PyXplore / PyWPEM Installation

> [!NOTE]
> The `src/` directory is no longer maintained directly inside this repository.
> Install the latest release of **PyXplore** from [PyPI](https://pypi.org/project/PyXplore/) (recommended)
> or download a source archive from [GitHub Releases](https://github.com/Bin-Cao/PyWPEM/releases).

### 1. Create and activate a Python environment (Python 3.10+)

```bash
conda create -n pyxplore python=3.10 -y
conda activate pyxplore
```

### 2. Install PyXplore

From PyPI (recommended):

```bash
python -m pip install --upgrade pip
python -m pip install PyXplore
```

To upgrade to the latest release:

```bash
python -m pip install --upgrade PyXplore
```

If you cloned this repository to run the tutorials, benchmark diagnostics, or test suite:

```bash
git clone https://github.com/Bin-Cao/PyWPEM.git
cd PyWPEM
python -m pip install -r requirements.txt PyXplore pytest
```

### 3. Quick smoke tests

Verify that **PyXplore** imports cleanly:

```bash
python -c "from PyXplore import WPEM; print('PyXplore WPEM import ok')"
```

Run the IUCr refinement diagnostics audit over the repository's reference `CASES/`:

```bash
python benchmarks/run_benchmarks.py --audit-cases
```

Run the automated test suite (diagnostics, `CASES/` audit, and end-to-end `Mn2O3` WPEM refinement):

```bash
pytest tests -q
```
