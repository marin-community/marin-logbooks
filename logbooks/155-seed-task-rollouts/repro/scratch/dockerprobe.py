import subprocess

for command in (["docker", "version"], ["docker", "info"], ["docker", "buildx", "version"]):
    result = subprocess.run(command, capture_output=True, text=True, timeout=60)
    print("CMD", " ".join(command), "RC", result.returncode)
    print((result.stdout or result.stderr)[-500:])
