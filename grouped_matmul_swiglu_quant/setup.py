from setuptools import find_packages, setup


setup(
    name="cann_bench",
    version="1.0.0",
    description="Triton-Ascend operators for CANN Bench (level4 grouped_matmul_swiglu_quant)",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[
        "triton-ascend>=3.2.2",
    ],
)
