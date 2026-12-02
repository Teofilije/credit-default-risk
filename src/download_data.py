from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="mohameddhameem/home-credit-default-risk",
    repo_type="dataset",
    allow_patterns=["application_train_dated/*", "bureau/*"],
    local_dir="data/raw",
)
print("Gotovo")