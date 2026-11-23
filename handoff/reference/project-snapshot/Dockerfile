FROM ros:jazzy-ros-base-noble

# Exported from the NOS drdds-ros2-msgs package for exact DDS type compatibility.
ADD runtime/drdds-nos.tar.gz /
COPY runtime/wheels/ /tmp/wheels/
RUN python3 -c "import pathlib, zipfile; wheel, = pathlib.Path('/tmp/wheels').glob('av-*.whl'); zipfile.ZipFile(wheel).extractall('/opt/s10-python')" \
    && rm -rf /tmp/wheels
ENV PYTHONPATH=/opt/s10-python

WORKDIR /app
COPY probe.py /app/probe.py
CMD ["python3", "/app/probe.py"]
