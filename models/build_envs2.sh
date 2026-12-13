set -e
cd "${SYSTEM_ONE_EVAL_MODELS:-$HOME/system-one-eval-models}"   # same setting as paths.MODELS
python3.12 -m venv venvs/innerjev && venvs/innerjev/bin/pip install -q --upgrade pip && venvs/innerjev/bin/pip install -q torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128 --extra-index-url https://pypi.org/simple && venvs/innerjev/bin/pip install -q -e InnerJev --extra-index-url https://download.pytorch.org/whl/cu128 && venvs/innerjev/bin/python -c "import torch,transformers,innerjev;print(\"INNERJEV ENV OK\",torch.__version__,transformers.__version__,torch.cuda.is_available())"
python3.12 -m venv venvs/gliner && venvs/gliner/bin/pip install -q --upgrade pip && venvs/gliner/bin/pip install -q torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128 --extra-index-url https://pypi.org/simple && venvs/gliner/bin/pip install -q gliner2 --extra-index-url https://download.pytorch.org/whl/cu128 && venvs/gliner/bin/python -c "import torch,gliner2,importlib.metadata as m;print(\"GLINER ENV OK\",torch.__version__,m.version(\"gliner2\"),torch.cuda.is_available())"
CUDA_VISIBLE_DEVICES="" venvs/gliner/bin/python -c "
from huggingface_hub import snapshot_download
import json
p=snapshot_download(\"fastino/GLiNER2.5-Decide\", cache_dir=\"hf\")
assert p.rstrip(\"/\").rsplit(\"/\",1)[-1].startswith(\"5a7adf72a23b\"), p
d=json.load(open(\"PINS.json\")); d[\"fastino/GLiNER2.5-Decide\"]={\"revision\":p.rstrip(\"/\").rsplit(\"/\",1)[-1],\"path\":p}; json.dump(d,open(\"PINS.json\",\"w\"),indent=2); print(\"GLINER PINNED\",p)"
echo BUILD2 DONE
