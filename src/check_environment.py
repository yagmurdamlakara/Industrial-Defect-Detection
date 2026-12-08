"""Check local Python packages and optional NVIDIA/CUDA support."""
import sys


def main():
    print("=" * 60)
    print("INDUSTRIAL DEFECT DETECTION - ENVIRONMENT CHECK")
    print("=" * 60)
    print(f"Python: {sys.version}")

    packages = {
        "NumPy": "numpy",
        "OpenCV": "cv2",
        "scikit-learn": "sklearn",
        "scikit-image": "skimage",
        "Matplotlib": "matplotlib",
        "Pillow": "PIL",
    }

    for label, module_name in packages.items():
        try:
            module = __import__(module_name)
            print(f"{label}: {getattr(module, '__version__', 'installed')}")
        except ImportError:
            print(f"{label}: NOT INSTALLED")

    try:
        import torch
        print(f"PyTorch: {torch.__version__}")
        print(f"CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"GPU: {torch.cuda.get_device_name(0)}")
    except ImportError:
        print("PyTorch: not installed yet (will be added for the CNN stage).")

    print("=" * 60)


if __name__ == "__main__":
    main()
