# The triangulation extension uses PyTorch's CPU tensor interface and Python
# bindings. Query the active Python package rather than a separate LibTorch SDK.
execute_process(
    COMMAND "${Python_EXECUTABLE}" -c "from torch.utils.cpp_extension import include_paths; print(';'.join(include_paths('cpu')))"
    COMMAND_ERROR_IS_FATAL ANY OUTPUT_STRIP_TRAILING_WHITESPACE
    OUTPUT_VARIABLE TORCH_INCLUDE_DIRS)
execute_process(
    COMMAND "${Python_EXECUTABLE}" -c "from torch.utils.cpp_extension import library_paths; print(';'.join(library_paths('cpu')))"
    COMMAND_ERROR_IS_FATAL ANY OUTPUT_STRIP_TRAILING_WHITESPACE
    OUTPUT_VARIABLE TORCH_LIBRARY_DIRS)
execute_process(
    COMMAND "${Python_EXECUTABLE}" -c "import torch; print(int(torch._C._GLIBCXX_USE_CXX11_ABI))"
    COMMAND_ERROR_IS_FATAL ANY OUTPUT_STRIP_TRAILING_WHITESPACE
    OUTPUT_VARIABLE TORCH_CXX11_ABI)
set(TORCH_LIBRARIES c10 torch torch_cpu torch_python)
set(Torch_FOUND TRUE)
