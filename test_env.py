import os
import sys

print("Python Interpreter:", sys.executable)

try:
    import nvidia_cublas_cu11 # type: ignore
    import nvidia_cudnn_cu11 # type: ignore
    
    cublas_dir = os.path.dirname(nvidia_cublas_cu11.__file__)
    cudnn_dir = os.path.dirname(nvidia_cudnn_cu11.__file__)
    
    print("\n[SUCCESS] Runtime resolved NVIDIA packages successfully!")
    print(f"cuBLAS path: {cublas_dir}")
    print(f"cuDNN path: {cudnn_dir}")
    
    # Check if DLLs physically exist
    has_cublas_dll = any(f.endswith('.dll') for f in os.listdir(cublas_dir))
    has_cudnn_dll = any(f.endswith('.dll') for f in os.listdir(cudnn_dir))
    
    print(f"cuBLAS Binaries Present: {has_cublas_dll}")
    print(f"cuDNN Binaries Present: {has_cudnn_dll}")

except ModuleNotFoundError as e:
    print("\n[ERROR] Runtime could not find the modules. Details:")
    print(e)
