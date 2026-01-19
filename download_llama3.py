from modelscope import snapshot_download

print("Downloading Meta Llama 3 8B Instruct model...")
snapshot_download(
    model_id="LLM-Research/Meta-Llama-3-8B-Instruct"
)
