FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev && rm -rf /var/lib/apt/lists/* \
 && pip install --no-cache-dir numpy matplotlib
WORKDIR /rebirth
CMD ["sh", "-c", "python selftest.py && python analyze.py && python report.py"]
