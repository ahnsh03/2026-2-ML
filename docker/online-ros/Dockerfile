ARG ROS_BASE_IMAGE=ros:noetic
FROM ${ROS_BASE_IMAGE}
RUN apt-get update && apt-get install -y --no-install-recommends \
    ros-noetic-rosbridge-server python3-opencv \
    && rm -rf /var/lib/apt/lists/*
# Runtime for the optional Capture Mode collector using the mounted MORAI bindings.
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3-grpcio python3-protobuf python3-psutil \
    && rm -rf /var/lib/apt/lists/*
COPY docker/online-ros/environment.sh /etc/ml-quality-ros.sh
COPY docker/online-ros/entrypoint.sh /usr/local/bin/ml-quality-ros-entrypoint
RUN chmod +x /usr/local/bin/ml-quality-ros-entrypoint \
    && printf '\nsource /etc/ml-quality-ros.sh\n' >> /root/.bashrc
ENV PYTHONDONTWRITEBYTECODE=1
ENTRYPOINT ["/usr/local/bin/ml-quality-ros-entrypoint"]
CMD ["roslaunch", "rosbridge_server", "rosbridge_websocket.launch", "address:=0.0.0.0", "port:=9090"]
