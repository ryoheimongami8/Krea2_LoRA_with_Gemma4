import os
import subprocess
import sys

MUSUBI_REPO_URL = "https://github.com/kohya-ss/musubi-tuner.git"


def run_command(command, cwd=None):
    try:
        subprocess.check_call(command, shell=True, cwd=cwd)
        return True
    except Exception as e:
        print(f"Error executing command: {command}")
        print(e)
        return False


def check_git():
    try:
        subprocess.check_output(["git", "--version"])
        return True
    except Exception:
        print("[ERROR] Git is not installed or not in PATH. Please install Git for Windows: https://git-scm.com/")
        return False


def check_musubi_tuner():
    musubi_path = os.path.join(os.getcwd(), "musubi-tuner")
    key_file = os.path.join(musubi_path, "src", "musubi_tuner", "krea2_train_network.py")

    if os.path.exists(key_file):
        print("[INFO] musubi-tuner (Krea2 support) found and verified.")
        return True

    if not check_git():
        return False

    print("[SETUP] musubi-tuner not found. Cloning from GitHub...")
    if not run_command(f"git clone {MUSUBI_REPO_URL} musubi-tuner"):
        print("[ERROR] Failed to clone musubi-tuner.")
        return False

    if not os.path.exists(key_file):
        print("[ERROR] Cloned musubi-tuner does not contain Krea2 support (krea2_train_network.py missing).")
        print("[ERROR] The upstream repository may have changed. Please check https://github.com/kohya-ss/musubi-tuner")
        return False

    print("[INFO] musubi-tuner cloned successfully.")
    return True


def get_nvidia_gpu_info():
    try:
        output = subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True)
        return output.strip().split("\n")[0]
    except Exception:
        return None


def get_compute_capability():
    """Returns the compute capability (e.g. 12.0 for Blackwell) of the first NVIDIA GPU, or None."""
    try:
        output = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"], text=True
        )
        return float(output.strip().split("\n")[0])
    except Exception:
        return None


def get_pytorch_info():
    code = """
import sys
try:
    import torch
    if not torch.cuda.is_available():
        print("NO_CUDA")
        sys.exit(0)
    major, minor = torch.cuda.get_device_capability()
    arch_list = torch.cuda.get_arch_list()
    cc = major * 10 + minor
    if cc >= 120 and 'sm_120' not in arch_list:
        print("NEEDS_UPGRADE")
    else:
        print("OK")
except ImportError:
    print("MISSING")
"""
    try:
        output = subprocess.check_output([sys.executable, "-c", code], text=True).strip()
        return output.split('\n')[-1]
    except Exception:
        return "MISSING"


def check_pytorch():
    gpu_name = get_nvidia_gpu_info()
    is_nvidia = gpu_name is not None
    # Very new GPU architectures (compute capability >= 12.0, e.g. Blackwell/RTX 50 series)
    # are typically not yet supported by the current PyTorch stable release and need nightly builds.
    cc = get_compute_capability()
    is_bleeding_edge = cc is not None and cc >= 12.0

    status = get_pytorch_info()

    nightly_cmd = f"\"{sys.executable}\" -m pip install --pre --upgrade torch torchvision --index-url https://download.pytorch.org/whl/nightly/cu130"
    # No --index-url: let pip pick the default PyTorch build for the current OS/Python, which
    # already bundles a broadly compatible CUDA runtime and also works fine on CPU-only machines.
    stable_cmd = f"\"{sys.executable}\" -m pip install torch torchvision"

    needs_install = False
    if status == "MISSING":
        needs_install = True
    elif is_nvidia and status == "NO_CUDA":
        print("[SETUP] NVIDIA GPU detected but PyTorch is using CPU. Re-installing GPU version...")
        needs_install = True
    elif is_bleeding_edge and status == "NEEDS_UPGRADE":
        print(f"[SETUP] GPU with compute capability {cc} detected. Upgrading to PyTorch Nightly...")
        needs_install = True

    if needs_install:
        if is_bleeding_edge:
            print("[SETUP] Installing PyTorch Nightly (CUDA 13.0)...")
            if not run_command(nightly_cmd):
                return False
        else:
            print("[SETUP] Installing PyTorch (auto-selected build)...")
            if not run_command(stable_cmd):
                return False
    else:
        print(f"[INFO] PyTorch is ready (GPU: {gpu_name if gpu_name else 'None/Other'}).")

    return True


def check_requirements():
    print("[INFO] Checking other dependencies...")
    req_path = os.path.join(os.path.dirname(__file__), "requirements.txt")
    if os.path.exists(req_path):
        run_command(f"\"{sys.executable}\" -m pip install -r \"{req_path}\"")

    musubi_path = os.path.join(os.getcwd(), "musubi-tuner")
    musubi_req_path = os.path.join(musubi_path, "pyproject.toml")
    if os.path.exists(musubi_req_path):
        print("[INFO] Installing musubi-tuner (editable) ...")
        run_command(f"\"{sys.executable}\" -m pip install -e .", cwd=musubi_path)

    return True


def check_captioner_env():
    """Gemma 4 needs transformers>=5.5 while musubi-tuner pins transformers==4.57.6,
    so the captioner lives in its own venv (venv_captioner) to avoid breaking training."""
    backend_dir = os.path.dirname(os.path.abspath(__file__))
    app_root = os.path.dirname(backend_dir)
    venv_dir = os.path.join(app_root, "venv_captioner")
    cap_python = os.path.join(venv_dir, "Scripts", "python.exe")

    if not os.path.exists(cap_python):
        print("[SETUP] Creating dedicated captioner venv (venv_captioner)...")
        if not run_command(f"\"{sys.executable}\" -m venv \"{venv_dir}\""):
            print("[ERROR] Failed to create venv_captioner.")
            return False

    def cap_check(code):
        try:
            out = subprocess.check_output([cap_python, "-c", code], text=True).strip()
            return out.split("\n")[-1]
        except Exception:
            return "MISSING"

    tf_version = cap_check("import transformers; print(transformers.__version__)")
    tf_ok = tf_version != "MISSING" and int(tf_version.split(".")[0]) >= 5
    torch_status = cap_check("import torch; print('CUDA' if torch.cuda.is_available() else 'CPU')")

    gpu_name = get_nvidia_gpu_info()
    cc = get_compute_capability()
    is_bleeding_edge = cc is not None and cc >= 12.0

    torch_needs_install = torch_status == "MISSING" or (gpu_name and torch_status == "CPU")
    if torch_needs_install:
        print("[SETUP] Installing PyTorch into venv_captioner...")
        if is_bleeding_edge:
            torch_cmd = f"\"{cap_python}\" -m pip install --pre --upgrade torch torchvision --index-url https://download.pytorch.org/whl/nightly/cu130"
        else:
            torch_cmd = f"\"{cap_python}\" -m pip install torch torchvision"
        if not run_command(torch_cmd):
            return False

    if not tf_ok:
        print("[SETUP] Installing captioner dependencies (transformers>=5.5)...")
        req = os.path.join(backend_dir, "requirements_captioner.txt")
        if not run_command(f"\"{cap_python}\" -m pip install -r \"{req}\""):
            return False
    else:
        print(f"[INFO] Captioner venv ready (transformers {tf_version}).")

    return True


if __name__ == "__main__":
    print("=" * 50)
    print("  Krea2 LoRA Factory - Environment Setup Check")
    print("=" * 50)

    success = True
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    if not check_musubi_tuner():
        success = False
    if success and not check_pytorch():
        success = False
    if success and not check_requirements():
        success = False
    if success and not check_captioner_env():
        success = False

    if success:
        gpu_name = get_nvidia_gpu_info()
        if gpu_name:
            status = get_pytorch_info()
            if status in ["NEEDS_UPGRADE", "NO_CUDA", "MISSING"]:
                print(f"[SETUP] Final verification failed (status: {status}). Re-fixing PyTorch...")
                cc = get_compute_capability()
                if cc is not None and cc >= 12.0:
                    run_command(f"\"{sys.executable}\" -m pip install --pre --upgrade torch torchvision --index-url https://download.pytorch.org/whl/nightly/cu130")
                else:
                    run_command(f"\"{sys.executable}\" -m pip install torch torchvision")

    if success:
        print("=" * 50)
        print("  Setup Check Completed Successfully!")
        print("=" * 50)
        sys.exit(0)
    else:
        print("=" * 50)
        print("  Setup Check encountered some issues.")
        print("=" * 50)
        sys.exit(1)
