import kagglehub

# Download latest version
path = kagglehub.competition_download('password-guessing', output_dir=".")

print("Path to competition files:", path)