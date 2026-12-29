# check=skip=InvalidDefaultArgInFrom
# The image that runs Basalt: its release, checked by sha256, with a Python for its server, on NVIDIA's CUDA runtime.
# src/modelhearth/_basalt_image.py sends this file to docker build on stdin, with no build context, and gives every
# ARG from [basalt] in src/modelhearth/defaults/config.toml: nothing here has a default, so a build without the pins
# stops (the first line turns off docker's warning about that). There is no "# syntax" line: it would fetch a
# Dockerfile frontend that isn't pinned.
# No apt-get either, since its packages can't be pinned by digest. So there is no FFmpeg, which Basalt needs for video
# input only.
ARG BASE_IMAGE
ARG UV_IMAGE

FROM ${UV_IMAGE} AS uv

FROM ${BASE_IMAGE} AS build
ARG VERSION
ARG RELEASE_SHA256
ARG PYTHON_VERSION
COPY --from=uv /uv /usr/local/bin/uv
ADD --checksum=sha256:${RELEASE_SHA256} \
    https://github.com/jesdga95/basalt/releases/download/v${VERSION}/basalt-v${VERSION}-linux-x64.tar.gz /tmp/basalt.tar.gz
# The release names its Python packages by exact version in requirements.txt, without hashes. These are the hashes of
# their wheels on PyPI (Python 3.12, x86-64), given to uv as constraints: a package or version the release adds that
# isn't here stops the build. All of them were at least 14 days old when added.
COPY <<EOF /tmp/hashes.txt
numpy==2.5.3 --hash=sha256:b7e18c623bb5c95acb3b3328861272816ba199fb531921c5d6d0b675f1fde9e3
jinja2==3.1.6 --hash=sha256:85ece4451f492d0c13c5dd7c13a64681a86afae63a5f347908daf103ce6d2f67
markupsafe==3.0.3 --hash=sha256:d6dd0be5b5b189d31db7cda48b91d7e0a9795f31430b7f271219ab30f1d3ac9d
regex==2026.9.10 --hash=sha256:2e67f8843f0e4b931f1fa860bf3bbe4134b714c0155cc5c7c0d7ea450230aae0
pyyaml==6.0.3 --hash=sha256:ba1cc08a7ccde2d2ec775841541641e4548226580ab850948cbfda66a1befcdc
tqdm==4.70.1 --hash=sha256:c293e525e6fef9c20e8728fd4612df02a0aa31bb5fe91ecd93e123b1b7bffa73
pillow==13.0.0 --hash=sha256:42d63be3af4f9b951b199b0a9d23365d37ab14687e6d77b74940432c8515c4ca
pypdf==7.4.0 --hash=sha256:3a424a03c8eb7fee05a7224b74db97f117b2fadb1627bfdee0cf5b27561492e9
psutil==7.2.2 --hash=sha256:076a2d2f923fd4821644f5ba89f059523da90dc9014e85f8e45a5774ca5bc6f9
EOF
# uv checks the Python it downloads against the sha256 it carries for that version. `basalt serve` runs the Python in
# .venv at the top of the release's folder, and .venv links to the one in /opt/python.
# sed puts in newer versions than the release names, for security fixes: Basalt opens a request's images and PDFs with
# Pillow and pypdf. A line that no longer matches leaves the release's version, which isn't in hashes.txt, so the build
# stops: then take the line out, or correct it.
RUN mkdir /opt/basalt \
    && tar -xzf /tmp/basalt.tar.gz -C /opt/basalt --strip-components=1 --no-same-owner \
    && sed -i -e 's/^pillow==12\.3\.0$/pillow==13.0.0/' -e 's/^pypdf==7\.0\.1$/pypdf==7.4.0/' /opt/basalt/requirements.txt \
    && export UV_PYTHON_INSTALL_DIR=/opt/python UV_NO_CACHE=1 UV_LINK_MODE=copy \
    && uv venv --managed-python --python "${PYTHON_VERSION}" /opt/basalt/.venv \
    && uv pip install --python /opt/basalt/.venv --require-hashes --only-binary :all: --compile-bytecode \
        --requirements /opt/basalt/requirements.txt --constraints /tmp/hashes.txt

# The licences stay with what they cover: LICENSE and THIRD_PARTY_LICENSES in /opt/basalt, each package's in .venv and
# Python's in /opt/python.
FROM ${BASE_IMAGE}
COPY --from=build /opt/python /opt/python
COPY --from=build /opt/basalt /opt/basalt
# HOME is where the server keeps its logs and caches: mount a volume on /data
ENV HOME=/data PYTHONUNBUFFERED=1 PATH=/opt/basalt/bin:$PATH
WORKDIR /opt/basalt
ENTRYPOINT ["basalt"]
