# Autonomous 3D Navigation Agent

The project includes the Python environment setup and offline checks for the supplied Case A example.

## Setup

Use Python 3.10 or newer. From the project root, create the environment once.

```sh
python -m venv .venv
```

In Fish, activate the environment for each new terminal session.

```fish
source .venv/bin/activate.fish
```

For Bash or Zsh, use `source .venv/bin/activate`. Install the dependencies
after creating the environment and whenever `requirements.txt` changes.

```sh
python -m pip install -r requirements.txt
```

## Offline tests

```sh
python -m pytest -q
```

The tests check the Case A sample against its scene and the official result schema.
