# Runs the agent in a container, so the code the model writes cannot touch the rest of your server.
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir pytest && useradd -m -u 1000 agent
COPY aetherion /opt/aetherion/aetherion
ENV PYTHONPATH=/opt/aetherion PYTHONUNBUFFERED=1
RUN mkdir /srv/agent && chown agent /srv/agent
USER agent
WORKDIR /srv/agent
ENTRYPOINT ["python", "-m", "aetherion.agi"]
CMD ["live", "--run-code", "--exam-every", "20"]
