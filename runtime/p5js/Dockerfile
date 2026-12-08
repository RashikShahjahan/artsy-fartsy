FROM node:22-bookworm-slim AS library
RUN npm install --prefix /opt/p5 --ignore-scripts --no-audit --no-fund p5@1.11.3

FROM python:3.12-slim-bookworm AS renderer
ENV PLAYWRIGHT_BROWSERS_PATH=/opt/playwright PYTHONUNBUFFERED=1
RUN pip install --no-cache-dir playwright==1.51.0 Pillow==11.1.0 && python -m playwright install --with-deps chromium
COPY --from=library /opt/p5/node_modules/p5/lib/p5.min.js /opt/artsy/p5.min.js
COPY runtime/p5js/render.py /opt/artsy/render.py
RUN useradd --create-home --uid 1000 artsy && chmod -R a+rX /opt/playwright /opt/artsy
USER artsy
WORKDIR /home/artsy
ENTRYPOINT ["timeout", "--signal=KILL", "60", "python", "/opt/artsy/render.py"]

FROM library AS opencode-install
RUN npm install --prefix /opt/opencode --no-audit --no-fund opencode-ai@1.14.42

FROM renderer AS agent
USER root
RUN apt-get update && apt-get install -y --no-install-recommends git ripgrep curl \
    && rm -rf /var/lib/apt/lists/*
COPY --from=library /usr/local/bin/node /usr/local/bin/node
COPY --from=opencode-install /opt/opencode /opt/opencode
RUN ln -s /opt/opencode/node_modules/.bin/opencode /usr/local/bin/opencode
USER artsy

FROM library AS pi-install
RUN npm install --prefix /opt/pi --no-audit --no-fund @earendil-works/pi-coding-agent@1.8.0

FROM agent AS pi-agent
COPY --from=pi-install /opt/pi /opt/pi
USER root
RUN ln -s /opt/pi/node_modules/.bin/pi /usr/local/bin/pi
USER artsy

# Keep the standalone render command as the default build target.
FROM renderer
