from pathlib import Path
from huggingface_hub import HfApi

api = HfApi()
repo_id = "xiaochuan-dev/tex-formulas"
local_dir = Path("./data/cleaned_formulas_clean")

# 遍历该目录下所有 .parquet 文件（不递归子目录）
for parquet_file in local_dir.glob("*.parquet"):
    api.upload_file(
        path_or_fileobj=str(parquet_file),
        path_in_repo=parquet_file.name,   # 直接放在仓库根目录，不带文件夹前缀
        repo_id=repo_id,
        repo_type="dataset",
        commit_message=f"Upload {parquet_file.name}",
    )
    print(f"已上传: {parquet_file.name}")

print("全部 parquet 文件上传完成！")