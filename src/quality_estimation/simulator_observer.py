"""Read-only simulator context alongside RGB capture; never commands the car.

SDK observations have request/response timing envelopes. They are not claimed
to be synchronized camera exposure poses or sufficient ground truth by replay.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import hashlib
import json
import signal
import time


def main():
    import grpc
    from google.protobuf.json_format import MessageToDict
    from morai.actor.actor_pb2_grpc import ActorStub
    from morai.environment.environment_pb2_grpc import EnvironmentStub
    from morai.common.object_info_pb2 import ObjectInfo
    from morai.common.type_pb2 import Empty
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--session', type=Path, required=True)
    p.add_argument('--endpoint', default='host.docker.internal:7789')
    p.add_argument('--hz', type=float, default=2.)
    p.add_argument('--seconds', type=float, default=600.)
    a = p.parse_args()
    if not 0 < a.hz <= 5 or not 0 < a.seconds <= 14460: raise ValueError('invalid observation bounds')
    root = a.session/'simulator_context'
    root.mkdir(exist_ok=False)
    def save(name, value): (root/name).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    channel = grpc.insecure_channel(a.endpoint)
    actor, environment = ActorStub(channel), EnvironmentStub(channel)
    ego = ObjectInfo(object_type=1); ego.id.value = 'Ego'
    message = lambda value: MessageToDict(value, preserving_proto_field_name=True, including_default_value_fields=True)
    now = lambda: datetime.now(timezone.utc).isoformat()
    stop = [False]
    for sig in [signal.SIGINT, signal.SIGTERM]: signal.signal(sig, lambda *_: stop.__setitem__(0, True))
    started = time.monotonic(); rows = 0; failures = 0
    save('context.json', dict(version='read-only-simulator-context-1', simulator_release='26.R1',
        hz=a.hz, maximum_seconds=a.seconds, started_utc=now(), emits_vehicle_commands=False,
        exposure_synchronized=False, velocity_units='SDK native fields, no assumed conversion',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    try:
        with (root/'observations.jsonl').open('x', buffering=1) as stream:
            while time.monotonic()-started < a.seconds and not stop[0]:
                if (a.session/'archive/STOP').exists() or (a.session/'archive/receiver_done.json').exists(): break
                began = time.monotonic(); request_utc = now()
                try:
                    state = actor.GetActorState(ego, timeout=1)
                    mode = actor.GetVehicleControlMode(ego, timeout=1)
                    weather = environment.GetWeather(Empty(), timeout=1)
                    hour = environment.GetTime(Empty(), timeout=1)
                    row = dict(request_utc=request_utc, response_utc=now(), duration_seconds=time.monotonic()-began,
                               ego=message(state), control_mode=message(mode), weather=message(weather), time=message(hour))
                    rows += 1
                except grpc.RpcError as exc:
                    failures += 1
                    row = dict(request_utc=request_utc, response_utc=now(), error=str(exc.code()))
                stream.write(json.dumps(row, allow_nan=False)+'\n')
                time.sleep(max(0., 1/a.hz-(time.monotonic()-began)))
    finally:
        channel.close()
        save('completion.json', dict(observations=rows, rpc_failures=failures, finished_utc=now(),
            emits_vehicle_commands=False, exposure_synchronized=False))


if __name__ == '__main__': main()
