import os
from pathlib import Path

profile = os.getenv("PROFILE", "cpu")
root = Path(__file__).resolve().parents[1] / "models"
binary = next((root / profile).rglob("llama-server"))
libs = {str(f.parent) for f in (root / profile).rglob("*.so*")}
os.environ["LD_LIBRARY_PATH"] = (
    ":".join(sorted(libs)) + ":" + os.getenv("LD_LIBRARY_PATH", "")
)
os.execv(
    binary,
    [
        str(binary),
        "-m",
        str(root / "qwen.gguf"),
        "--alias",
        "nimbus",
        "--host",
        os.getenv("BIND", "0.0.0.0"),
        "--port",
        os.getenv("MODEL_PORT", "8080"),
        "-t",
        os.getenv("THREADS", "6"),
        "-c",
        "32768",
        "-np",
        "8",
        "--reasoning",
        "off",
        "--cache-ram",
        "1024",
        "--checkpoint-min-step",
        "32",
        "-ub",
        "128",
        "-b",
        "512",
        "-ngl",
        "99" if profile == "gpu" else "0",
    ],
)
