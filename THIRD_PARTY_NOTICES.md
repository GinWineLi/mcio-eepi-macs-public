# Third-party notices

This repository is a research-review package. The project license does not
replace the licenses of software, images, or services obtained separately.

## Python dependencies

`uv sync` installs the dependencies declared in `pyproject.toml`; they are not
vendored into this repository. In particular, the package uses OpenAI's
OpenAI-compatible client, Pyomo, PySCIPOpt, OR-Tools, FastAPI, Uvicorn,
PyMySQL, Pydantic, Requests, tiktoken, Tenacity, tqdm, PyYAML,
python-multipart, aiofiles, and cryptography. Each distribution retains its
upstream license and notices.

## Native solver

The travel method requires a separately installed SCIP 10.x executable.
PySCIPOpt is only the Python binding and does not grant or replace SCIP's
upstream license. Users must obtain and install SCIP according to the SCIP
project's terms.

## Container images

The Compose deployment obtains `mysql:8.0` and the API image is built from
`python:3.11-slim`. Those base images and their operating-system packages keep
their respective upstream licenses.

## Project data and adapters

The travel SQL snapshot, the 60-task public sample, and the 30 expanded MCIO
records are the project materials described in `LICENSE-DATA.md`. The
Job-Shop/Bin Packing adapters and the MySQL API layer are source code covered by
`LICENSE`. No external baseline repository or vendor source is included in
this public-review package.
