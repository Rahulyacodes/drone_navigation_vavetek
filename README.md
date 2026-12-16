# Autonomous 3D Navigation Agent

The project loads and validates scene files. Route planning and the command-line interface are pending.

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

## Load a scene

From Python at the project root, load a JSON file into a read-only scene.

```python
from navigation.scene import load_scene

scene = load_scene("datasets/case_b.json")
print(scene.max_altitude)     # 4.0
print(scene.obstacles[1].id)  # O2
```

`load_scene` raises `SceneInputError` for unreadable files or malformed data.
Pydantic checks that each point has three finite numbers and each box has
ordered corners. Distance limits must be positive and clearance can be zero.
The preference defaults to `shortest` when omitted.

The loader preserves well-formed constraints even when they prevent a route.
For example, a goal above the altitude cap needs a feasibility check later.

## Offline tests

```sh
python -m pytest -q
```

The tests cover scene loading, invalid inputs, the Case A sample and the official result schema.
