"""Map helpers for Figure 1: GeoJSON lines and the EPSG:3035 projection (ETRS89 / LAEA Europe).

The projection uses the ellipsoidal formulas of Snyder (1987, pp. 187-188) on GRS80, so no GIS library is needed.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

A, E2 = 6378137.0, 0.0066943800229  # GRS80 semi-major axis (m) and squared eccentricity
E = np.sqrt(E2)
PHI0, LAM0, FALSE_E, FALSE_N = np.radians(52.0), np.radians(10.0), 4321000.0, 3210000.0


def _q(phi):
    s = np.sin(phi)
    return (1 - E2) * (s / (1 - E2 * s * s) - (1 / (2 * E)) * np.log((1 - E * s) / (1 + E * s)))


QP = _q(np.pi / 2)
B1 = np.arcsin(_q(PHI0) / QP)
RQ = A * np.sqrt(QP / 2)
D = A * (np.cos(PHI0) / np.sqrt(1 - E2 * np.sin(PHI0) ** 2)) / (RQ * np.cos(B1))


def laea(lon, lat):
    """Longitude, latitude (degrees, WGS84) -> x, y (m, EPSG:3035)."""
    lam, phi = np.radians(np.asarray(lon, float)), np.radians(np.asarray(lat, float))
    beta = np.arcsin(np.clip(_q(phi) / QP, -1, 1))
    b = RQ * np.sqrt(2 / (1 + np.sin(B1) * np.sin(beta) + np.cos(B1) * np.cos(beta) * np.cos(lam - LAM0)))
    x = b * D * np.cos(beta) * np.sin(lam - LAM0)
    y = (b / D) * (np.cos(B1) * np.sin(beta) - np.sin(B1) * np.cos(beta) * np.cos(lam - LAM0))
    return FALSE_E + x, FALSE_N + y


def read_lines(path: Path, keep=lambda properties: True) -> list[np.ndarray]:
    """All lines and polygon rings of a GeoJSON file as (n, 2) arrays of lon, lat."""
    out = []
    for f in json.loads(path.read_text())["features"]:
        if f["geometry"] is None or not keep(f["properties"]):
            continue
        kind, c = f["geometry"]["type"], f["geometry"]["coordinates"]
        parts = {"LineString": [c], "MultiLineString": c, "Polygon": c, "MultiPolygon": [r for p in c for r in p]}[kind]
        out += [np.asarray(p)[:, :2] for p in parts]
    return out


def project(parts: list[np.ndarray]) -> list[np.ndarray]:
    return [np.column_stack(laea(p[:, 0], p[:, 1])) for p in parts]


def clip(parts: list[np.ndarray], bbox) -> list[np.ndarray]:
    """Keep the parts that reach into bbox = (x0, x1, y0, y1)."""
    x0, x1, y0, y1 = bbox
    return [p for p in parts if p[:, 0].max() > x0 and p[:, 0].min() < x1 and p[:, 1].max() > y0 and p[:, 1].min() < y1]
