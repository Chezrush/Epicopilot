import numpy as np

from ia.perception.frame import ObstacleGrid


def build_obstacle_grid(
    proximity_map: np.ndarray,
    rows: int,
    cols: int,
    critical_threshold: float,
    timestamp: float,
) -> ObstacleGrid:
    if rows <= 0 or cols <= 0:
        raise ValueError("rows et cols doivent être strictement positifs.")
    if proximity_map.ndim != 2:
        raise ValueError("proximity_map doit être un tableau à deux dimensions.")
    height, width = proximity_map.shape
    if rows > height or cols > width:
        raise ValueError("Chaque case de la grille doit contenir au moins un pixel.")
    if not np.all(np.isfinite(proximity_map)) or np.any((proximity_map < 0) | (proximity_map > 1)):
        raise ValueError("proximity_map doit contenir des valeurs finies dans [0, 1].")
    if not 0 <= critical_threshold <= 1:
        raise ValueError("critical_threshold doit être dans [0, 1].")

    proximity = []
    critical = []

    for band in np.array_split(proximity_map, rows, axis=0):
        proximity_row = []
        critical_row = []

        for cell in np.array_split(band, cols, axis=1):
            value = float(np.percentile(cell, 90))
            proximity_row.append(value)
            critical_row.append(value >= critical_threshold)

        proximity.append(tuple(proximity_row))
        critical.append(tuple(critical_row))

    return ObstacleGrid(
        rows=rows,
        cols=cols,
        proximity=tuple(proximity),
        critical=tuple(critical),
        timestamp=timestamp,
    )
