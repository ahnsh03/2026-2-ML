"""Optional weather/hour sweep alongside manual driving; no vehicle commands."""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import json
import signal
import time


def main():
    import grpc
    from morai.common.type_pb2 import Empty
    from morai.environment.environment_pb2_grpc import EnvironmentStub
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--endpoint', default='host.docker.internal:7789')
    parser.add_argument('--weather', type=int, nargs='+', default=list(range(6)))
    parser.add_argument('--hours', type=int, nargs='+', default=[5, 7, 13, 21])
    parser.add_argument('--dwell', type=float, default=30.)
    parser.add_argument('--maximum-seconds', type=float, default=3600.)
    args = parser.parse_args()
    if (not args.weather or not set(args.weather) <= set(range(6))
            or not args.hours or not set(args.hours) <= set(range(24))
            or not 5 <= args.dwell <= 600 or not 5 <= args.maximum_seconds <= 14400):
        raise ValueError('invalid bounded condition sweep')
    args.output.mkdir(parents=True, exist_ok=False)
    channel = grpc.insecure_channel(args.endpoint)
    grpc.channel_ready_future(channel).result(timeout=5)
    env = EnvironmentStub(channel)
    initial_weather = env.GetWeather(Empty(), timeout=5)
    initial_time = env.GetTime(Empty(), timeout=5)
    started = time.monotonic()
    stop = [False]
    for sig in [signal.SIGTERM, signal.SIGINT]: signal.signal(sig, lambda *_: stop.__setitem__(0, True))
    def save(name, value):
        (args.output/name).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    def set_field(setter, request, getter, field, expected):
        acknowledgment = 'acknowledged'
        try:
            response = setter(request, timeout=5)
            if response.status != 1: raise RuntimeError('simulator condition rejected')
        except grpc.RpcError as error:
            if error.code() != grpc.StatusCode.DEADLINE_EXCEEDED: raise
            acknowledgment = 'deadline_readback_required'
        deadline = time.monotonic()+5
        while True:
            value = getattr(getter(Empty(), timeout=5), field)
            if value == expected: return dict(rpc=acknowledgment, observed=int(value))
            if time.monotonic() >= deadline: raise RuntimeError('condition readback differs')
            time.sleep(.2)
    save('context.json', dict(version='simulator-condition-sweep-1',
        started_utc=datetime.now(timezone.utc).isoformat(), simulator_release='26.R1',
        weather=args.weather, hours=args.hours, dwell=args.dwell,
        maximum_seconds=args.maximum_seconds, initial_weather=int(initial_weather.type),
        initial_hour=int(initial_time.hour), emits_vehicle_commands=False,
        source_sha256=__import__('hashlib').sha256(Path(__file__).read_bytes()).hexdigest()))
    error = None
    try:
        with (args.output/'conditions.jsonl').open('x', buffering=1) as stream:
            for weather in args.weather:
                for hour in args.hours:
                    if stop[0] or (args.output.parent/'SWEEP_STOP').exists() or time.monotonic()-started >= args.maximum_seconds: return
                    began = datetime.now(timezone.utc).isoformat()
                    wr = set_field(env.SetWeather, type(initial_weather)(type=weather, instantly=True), env.GetWeather, 'type', weather)
                    hr = set_field(env.SetTime, type(initial_time)(hour=hour, instantly=True, data_only=False), env.GetTime, 'hour', hour)
                    time.sleep(4.)
                    stream.write(json.dumps(dict(started_utc=began, ready_utc=datetime.now(timezone.utc).isoformat(), weather=weather, hour=hour, weather_readback=wr, hour_readback=hr, photometric_settling_seconds=4))+'\n')
                    until = min(time.monotonic()+args.dwell, started+args.maximum_seconds)
                    while time.monotonic() < until:
                        if stop[0] or (args.output.parent/'SWEEP_STOP').exists(): return
                        time.sleep(.1)
    except BaseException as exc:
        error = dict(type=type(exc).__name__, message=str(exc))
        raise
    finally:
        restoration = {}
        for key, action in [('weather', lambda: set_field(env.SetWeather, type(initial_weather)(type=initial_weather.type, instantly=True), env.GetWeather, 'type', initial_weather.type)),
                            ('hour', lambda: set_field(env.SetTime, type(initial_time)(hour=initial_time.hour, instantly=True, data_only=False), env.GetTime, 'hour', initial_time.hour))]:
            try: restoration[key] = action()
            except Exception as exc: restoration[key] = dict(error=repr(exc))
        save('completion.json', dict(error=error, restoration=restoration,
            finished_utc=datetime.now(timezone.utc).isoformat(), emits_vehicle_commands=False))
        channel.close()
        if any('error' in value for value in restoration.values()): raise RuntimeError('condition restoration failed; inspect completion.json')


if __name__ == '__main__': main()
