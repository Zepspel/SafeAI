from huggingface_hub import snapshot_download

path = snapshot_download(
    repo_id="mistralai/Mistral-7B-v0.1",
    #repo_id="Qwen/Qwen2.5-0.5B-Instruct",
    local_dir="PassLLM/.model/Qwen2.5-0.5B-Instruct"
)

print("Downloaded to:", path)


# квен еще не скачал


