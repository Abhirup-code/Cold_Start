# A multi-stage build, so the compiler and the wheel cache that pip needs to install
# qdrant-client never reach the image that gets shipped. The final stage copies a
# finished virtualenv and nothing else.
#
# Pinned to a point release rather than 3.13-slim, because "slim" moves and an image
# that rebuilds differently next week is not a build you can measure.
#
# Trixie rather than bookworm: Debian 13 is current, and the bookworm 3.13 line stopped
# at 3.13.13 while trixie carries 3.13.16. Pinning to the older base would mean picking
# up the CVEs fixed since, which is the opposite of what pinning is for. Renovate or
# Dependabot should move this line; it is not meant to sit still for a year.
FROM python:3.13.16-slim-trixie AS build

# Keep pip quiet, keep it from writing a cache nobody will read again, and keep the
# virtualenv off the system site-packages so copying it later copies everything.
ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /build
RUN python -m venv /venv
ENV PATH="/venv/bin:$PATH"

# Requirements before source, so editing a Python file does not invalidate the layer
# that installs 40 MB of dependencies. This is most of the difference between a rebuild
# that takes two seconds and one that takes two minutes.
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY cold_start ./cold_start
COPY pyproject.toml README.md ./
RUN pip install --no-deps .


FROM python:3.13.16-slim-trixie AS runtime

# Nothing in here needs root, and a container that runs as root is one container escape
# away from being a root shell on the host. The uid is fixed so a mounted corpus has
# predictable ownership rather than whatever the next base image happens to assign.
RUN groupadd --gid 10001 app \
    && useradd --uid 10001 --gid 10001 --no-create-home --shell /usr/sbin/nologin app

ENV PATH="/venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY --from=build /venv /venv
WORKDIR /app
COPY --chown=10001:10001 corpus ./corpus

USER 10001:10001
EXPOSE 8000

# The container's own view of whether it is working, which is not the same question as
# whether the process is alive. Compose and any orchestrator read this one.
#
# The start period has to outlast PULL_WAIT_S (180 s). uvicorn does not open the port
# until the factory returns, and the factory waits that long for the embedding model. At
# 5 s plus twelve retries, compose called the container unhealthy at about two minutes,
# while it was still inside the wait it had been told to do. A pass during the start
# period counts straight away, so a quick start is not slowed down by this.
HEALTHCHECK --interval=10s --timeout=5s --start-period=240s --retries=12 \
    CMD python -c "import urllib.request,sys; \
sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=4).status == 200 else 1)"

# A factory, not a module-level app: importing cold_start.api must not build a stack.
CMD ["uvicorn", "cold_start.api:create_app", "--factory", \
     "--host", "0.0.0.0", "--port", "8000"]
