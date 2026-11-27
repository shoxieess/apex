"""Generate task-independent coverage regions from the known map extent."""
import numpy as np


def guided_step_distance(remaining, observation_distance):
    # AirSim can accept a short destination before meaningful motion occurs.
    # Keep commands long enough to leave that acceptance radius.
    return min(10., max(5., float(remaining)-float(observation_distance)+2.))


def coverage_goals(start, shape=(40,40,10), margin_cells=2, sectors=8, fractions=(.65,.32)):
    if sectors < 4 or any(not 0 < fraction < 1 for fraction in fractions):
        raise ValueError('Coverage needs at least four sectors and interior rings')
    available_radius = (min(shape[:2])/2-margin_cells)*5
    goals = []
    for ring, fraction in enumerate(fractions):
        radius = available_radius*fraction
        for sector in range(sectors):
            angle = 2*np.pi*sector/sectors
            point = np.asarray(start,dtype=float).copy()
            point[:2] += radius*np.array([np.cos(angle),np.sin(angle)])
            goals.append({'point':point.tolist(),'ring':ring,'sector':sector,'radius_m':radius})
    return goals
