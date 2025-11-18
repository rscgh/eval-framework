

# Initial setup

* first fork the https://github.com/rscgh/eval-framework.git

```bash
git clone https://github.com/rscgh/eval-framework.git
cd eval-framework
# comment out [tool.uv.extra-build-dependencies] in pyproject.toml
# change the module-name from a list to "eval_framework"
uv venv
& .venv/Scripts/Activate.ps1
uv sync --extra api --extra openai
uv pip install -e .
```


```bash
eval_framework --models src/eval_framework/llm/openrouter.py --llm-name OpenRouter_Llama3_70B --task-name "GPQA_COT" --output-dir ./eval_results --num-samples 3
```

