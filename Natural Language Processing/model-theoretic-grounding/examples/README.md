# Examples

| file | what it is |
| --- | --- |
| `world.json` | a finite world with its model and natural-language description (`mtg world new --seed 42`) |
| `facts.txt` | the same world's facts, one atomic sentence per line, for `mtg world from-facts` and `mtg verify` |

```bash
mtg world from-facts examples/facts.txt
mtg verify --claim "Every teacher runs." --facts examples/facts.txt
mtg ground "No man smiles." --world-id $(python -c "import json;print(json.load(open('examples/world.json'))['id'])") --data examples
```

The `--data` flag expects a dataset *directory* containing `worlds.jsonl`; to use
a single world file, load it through the Python API:

```python
import json
from mtg import load_lexicon
from mtg.app import GroundingSystem
from mtg.worlds import World

world = World.from_json(json.load(open("examples/world.json")))
system = GroundingSystem.create(load_model=False, load_probes=False)
print(system.ground("Every teacher runs.", world).status)
```
