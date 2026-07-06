FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 python3-pip git && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip3 install --no-cache-dir -r requirements.txt
COPY config.yaml .
COPY finreg_embed/ finreg_embed/
# default command shows the stages; override per stage
CMD ["python3", "-c", "print('stages: finreg_embed.extract | finreg_embed.build_dataset | finreg_embed.train | finreg_embed.evaluate | finreg_embed.reindex')"]
