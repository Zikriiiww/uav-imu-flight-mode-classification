
FROM apache/spark:3.5.6

USER root

RUN python3 -m pip install --no-cache-dir \
    "pandas==2.0.3" \
    "numpy==1.24.4" \
    "pyarrow==12.0.1" \
    "matplotlib==3.7.5"

USER spark
