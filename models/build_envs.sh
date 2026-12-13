set -e
cd "${SYSTEM_ONE_EVAL_MODELS:-$HOME/system-one-eval-models}"   # same setting as paths.MODELS
mkdir -p venvs
# Clef and Clef-flash: versions named on the model card
python3.12 -m venv venvs/clef && venvs/clef/bin/pip install -q --upgrade pip && venvs/clef/bin/pip install -q torch==2.11.0 transformers==5.10.2 accelerate safetensors pillow numpy==2.5.3 && venvs/clef/bin/python -c "import torch,transformers;print(\"CLEF ENV OK\",torch.__version__,transformers.__version__,torch.cuda.is_available())"
# Decider: its own pinned requirements file
python3.12 -m venv venvs/decider && venvs/decider/bin/pip install -q --upgrade pip && venvs/decider/bin/pip install -q -r hf/models--perplexity-ai--pplx-decider-v1.1-27b/snapshots/3b45dead91dfa6d95aad6b95764a606fab2bf7a6/requirements.txt && venvs/decider/bin/python -c "import torch,transformers;print(\"DECIDER ENV OK\",torch.__version__,transformers.__version__)"
echo BUILD DONE
