set -e
cd "${SYSTEM_ONE_EVAL_MODELS:-$HOME/system-one-eval-models}"   # same setting as paths.MODELS
python3.12 -m venv venvs/meddecider && venvs/meddecider/bin/pip install -q --upgrade pip
venvs/meddecider/bin/pip install -q torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128 --extra-index-url https://pypi.org/simple
venvs/meddecider/bin/pip install -q "transformers>=5.18" peft flash-linear-attention accelerate
venvs/meddecider/bin/python -c "import torch,transformers,peft,fla;print(\"MEDDECIDER ENV OK\",torch.__version__,transformers.__version__,peft.__version__,fla.__version__,torch.cuda.is_available())"
python3.12 -m venv venvs/biodecision && venvs/biodecision/bin/pip install -q --upgrade pip
venvs/biodecision/bin/pip install -q vllm
venvs/biodecision/bin/python -c "import torch,transformers,vllm;print(\"BIODECISION ENV OK\",torch.__version__,transformers.__version__,vllm.__version__,torch.cuda.is_available())"
echo BUILD MEDICAL DONE
