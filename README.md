# quadtree

`quadtree` is a small and fast 2D quadtree library for Python 3.11+ using written in C.

## Installation

Use `pip` to install directly from GitHub:

```bash
pip install git+https://github.com/ulido/quadtree
```
## Usage

### Insert many points and query

```python
import numpy as np
import quadtree

# Generate a 100x2 array of random numbers in the range [0, 1).
rng = np.random.default_rng(0)
points = rng.uniform(0.0, 1.0, size=(100, 2))

# Create a quadtree covering (0, 1] x (0, 1] (slightly padded to include 0.0).
tree = quadtree.QuadTree((0.5, 0.5), 0.5001)

# Insert the points.
tree.insert_points(points)
print(len(tree))

# Find all neighbors within Chebyshev distance 0.1 of (0.5, 0.5).
neighbors = tree.query((0.5, 0.5), 0.1)
print(neighbors)
```

### Insert many points with integer IDs

If your code requires identifying points to objects, you can insert them with a tracking non-negative integer ID:
```python
from pprint import pprint
import numpy as np
import quadtree

# Generate a 100x2 array of random numbers in the range [0, 1).
rng = np.random.default_rng(0)
points = rng.uniform(0.0, 1.0, size=(100, 2))
# Assign consecutive IDs
ids = range(len(points))

# Create a quadtree covering (0, 1] x (0, 1]
# tree = quadtree.QuadTree((0.5, 0.5), 0.5001)
tree.insert_points_with_ids(points, ids)

# Find all neighbors with ids within 0.1 Chebyshev distance of the center point.
neighbors, neighbor_ids = tree.query((0.5, 0.5), 0.2, return_ids=True)
pprint(dict(zip(neighbor_ids, neighbors)))
```

### Self-query the tree

```python
from pprint import pprint
import numpy as np
import quadtree

# Generate a 100x2 array of random numbers in the range [0, 1).
rng = np.random.default_rng(0)
points = rng.uniform(0.0, 1.0, size=(10, 2))
# New quadtree, covering the 0 <= x, y <= 1 domain.
tree = quadtree.QuadTree((0.5, 0.5), 0.5001)
tree.insert_points(points)

# For each point in insertion order, find all other points within distance 0.1.
neighbor_list = tree.query_self(0.1)
pprint(dict(zip([tuple(p) for p in points], [[tuple(q) for q in n] for n in neighbor_list])))
```

## Development

Install development and/or optional testing dependencies (`scipy`):

```bash
pip install ".[dev,benchmark]"
```

Run tests, linting and type checking:

```bash
pytest -v
ruff check src tests benchmarks
mypy src tests benchmarks
stubtest quadtree --allowlist stubtest-allowlist.txt
```

Run benchmarks:

```bash
python benchmarks/benchmark.py
```

## Contributing

Pull requests are welcome. For major changes, please open an issue first to discuss what you would like to change.

## License

[MIT](https://choosealicense.com/licenses/mit/)
