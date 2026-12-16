from __future__ import annotations

import argparse

from ia.perception.sources.screen import ScreenSource
from ia.training.recorder import FlightRecorder
from ia.training.sticks import GamepadStickReader
from ia.training.storage import SessionWriter

_CONVENTION = {"roll": [-1, 1], "pitch": [-1, 1], "yaw": [-1, 1], "throttle": [0, 1]}


def _int_tuple(value: str) -> tuple[int, ...]:
    return tuple(int(part) for part in value.split(","))


def main() -> None:
    parser = argparse.ArgumentParser(description="Enregistre un dataset de vol depuis Uncrashed.")
    parser.add_argument("--out", default="datasets", help="dossier racine des sessions")
    parser.add_argument("--fps", type=int, default=30, help="fps nominal noté dans le manifeste")
    parser.add_argument("--frames", type=int, default=None, help="arrêt auto après N images")
    parser.add_argument("--region", type=_int_tuple, default=None,
                        help="gauche,haut,largeur,hauteur de la fenêtre Uncrashed (défaut: écran)")
    parser.add_argument("--joystick", type=int, default=0, help="index de la manette")
    parser.add_argument("--axis-map", type=_int_tuple, default=(0, 1, 3, 2),
                        help="index des axes roll,pitch,yaw,throttle")
    args = parser.parse_args()

    source = ScreenSource(region=args.region)
    sticks = GamepadStickReader(joystick_index=args.joystick, axis_map=args.axis_map)
    writer = SessionWriter(args.out, fps=args.fps, convention=_CONVENTION)

    print(f"Enregistrement dans {writer.session_dir} — Ctrl-C pour arrêter.")
    count = FlightRecorder(source, sticks, writer, max_frames=args.frames).run()
    print(f"{count} images enregistrées.")


if __name__ == "__main__":
    main()
