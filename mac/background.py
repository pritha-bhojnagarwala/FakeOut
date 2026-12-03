"""Manage the per-user macOS service for the local FakeOut demo."""
import argparse
import os
from pathlib import Path
import plistlib
import subprocess


PROJECT = Path(__file__).resolve().parents[1]
LABEL = 'local.fakeout.demo'
DOMAIN = f'gui/{os.getuid()}'
PLIST = Path.home() / 'Library/LaunchAgents' / f'{LABEL}.plist'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['install', 'start', 'stop', 'status'])
    args = parser.parse_args()
    if args.action == 'install':
        if PLIST.exists() and plistlib.loads(PLIST.read_bytes()).get('Label') != LABEL:
            raise ValueError('An unrelated service already uses this file')
        logs = PROJECT / 'runs/demo_service'
        logs.mkdir(parents=True, exist_ok=True)
        cache = logs / 'matplotlib'
        cache.mkdir(exist_ok=True)
        config = {
            'Label': LABEL,
            'ProgramArguments': ['/bin/bash', str(PROJECT / 'mac/demo.sh')],
            'WorkingDirectory': str(PROJECT),
            'EnvironmentVariables': {
                'PATH': '/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin',
                'MPLCONFIGDIR': str(cache),
                'PYTHONUNBUFFERED': '1',
            },
            'RunAtLoad': True,
            'KeepAlive': True,
            'ThrottleInterval': 10,
            'StandardOutPath': str(logs / 'stdout.log'),
            'StandardErrorPath': str(logs / 'stderr.log'),
        }
        PLIST.parent.mkdir(parents=True, exist_ok=True)
        PLIST.write_bytes(plistlib.dumps(config))
        PLIST.chmod(0o644)
        subprocess.run(['launchctl', 'bootout', f'{DOMAIN}/{LABEL}'], capture_output=True)
        subprocess.run(['launchctl', 'bootstrap', DOMAIN, str(PLIST)], check=True)
        print('FakeOut installed and started at http://127.0.0.1:8765/')
    elif args.action == 'start':
        loaded = subprocess.run(['launchctl', 'print', f'{DOMAIN}/{LABEL}'], capture_output=True)
        command = (['launchctl', 'kickstart', f'{DOMAIN}/{LABEL}'] if loaded.returncode == 0
                   else ['launchctl', 'bootstrap', DOMAIN, str(PLIST)])
        subprocess.run(command, check=True)
    elif args.action == 'stop':
        subprocess.run(['launchctl', 'bootout', f'{DOMAIN}/{LABEL}'], check=True)
    else:
        subprocess.run(['launchctl', 'print', f'{DOMAIN}/{LABEL}'], check=True)


if __name__ == '__main__':
    main()
