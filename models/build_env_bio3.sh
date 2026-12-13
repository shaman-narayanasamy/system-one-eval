set -e
cd "${SYSTEM_ONE_EVAL_MODELS:-$HOME/system-one-eval-models}"   # same setting as paths.MODELS
rm -rf venvs/biodecision
python3.12 -m venv venvs/biodecision && venvs/biodecision/bin/pip install -q --upgrade pip uv
venvs/biodecision/bin/uv pip install -q --python venvs/biodecision/bin/python "https://github.com/vllm-project/vllm/releases/download/v0.32.0/vllm-0.32.0+cu129-cp38-abi3-manylinux_2_28_x86_64.whl" --torch-backend=cu129
venvs/biodecision/bin/python -c "import torch,transformers,vllm;print(\"BIODECISION ENV OK\",torch.__version__,transformers.__version__,vllm.__version__,torch.cuda.is_available())"
