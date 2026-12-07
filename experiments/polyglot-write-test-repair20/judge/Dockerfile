FROM public.ecr.aws/docker/library/buildpack-deps@sha256:c7f10439fef7b5ba609d8a86d90e18de9ea8ce517b2323b045222ff232631836

ARG PIP_INDEX_URL=https://pypi.org/simple
COPY miniconda.sh conda-linux-64.lock requirements.txt /tmp/rsi-judge/

RUN cd /tmp/rsi-judge \
    && echo 'c9ae82568e9665b1105117b4b1e499607d2a920f0aea6f94410e417a0eff1b9c  miniconda.sh' | sha256sum -c - \
    && bash miniconda.sh -b -p /opt/miniconda3 \
    && /opt/miniconda3/bin/conda create --yes --name testbed --file conda-linux-64.lock \
    && /opt/miniconda3/envs/testbed/bin/python -m pip install --no-cache-dir --no-deps -r requirements.txt \
    && /opt/miniconda3/envs/testbed/bin/python -m pip check \
    && /opt/miniconda3/bin/conda clean --all --yes \
    && rm -rf /tmp/rsi-judge
