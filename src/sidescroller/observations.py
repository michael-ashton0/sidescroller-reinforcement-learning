"""Versioned append-only observation representations; no physics or reward changes."""
import numpy as np
from sidescroller.settings import TILEMAP

MODES = ('baseline', 'motion', 'terrain', 'motion_terrain')
BASELINE_NAMES = ['exit_dx', 'exit_dy', 'start_dx', 'start_dy', 'alive',
                  'finished', 'front_right_water', 'front_bottom_water', 'moving']
PROBE_OFFSETS = (0, 1, 2, 4)
PROBE_DEPTH_TILES = 4
TERRAIN_FIELDS = ('in_bounds', 'obstacle', 'support', 'water', 'gap', 'depth')


def observation_metadata(mode='baseline'):
    if mode not in MODES:
        raise ValueError(f'Unknown observation mode: {mode}')
    names = list(BASELINE_NAMES)
    scaling = ['raw pixels'] * 4 + ['binary'] * 5
    if mode in ('motion', 'motion_terrain'):
        names += ['velocity_x', 'velocity_y', 'grounded']
        scaling += ['raw signed pixels/frame', 'raw signed pixels/frame', 'binary']
    if mode in ('terrain', 'motion_terrain'):
        for offset in PROBE_OFFSETS:
            names += [f'probe_{offset}_{field}' for field in TERRAIN_FIELDS]
            scaling += ['binary'] * 5 + [f'distance below feet / {PROBE_DEPTH_TILES * TILEMAP.TILE_SIZE} pixels; 1 if no hit']
    return dict(version=1, mode=mode, dimension=len(names), feature_names=names,
                scaling=scaling, normalization='baseline and motion raw; terrain depth bounded to [0,1]',
                terrain=(dict(offsets_tiles=list(PROBE_OFFSETS), depth_tiles=PROBE_DEPTH_TILES,
                              anchor='center for 0; right edge + (offset - 1) tiles otherwise',
                              direction='world right, independent of facing',
                              hit='first solid or water below feet; body obstacles separate')
                         if mode in ('terrain', 'motion_terrain') else None))


def observation_space(mode):
    from gymnasium import spaces
    metadata = observation_metadata(mode)
    # Preserve even the historical loose bounds exactly for baseline features.
    low = [-100000] * 4 + [0] * 5
    high = [100000] * 4 + [1, 1, 20, 20, 1]
    if mode in ('motion', 'motion_terrain'):
        low += [-np.inf, -np.inf, 0]
        high += [np.inf, np.inf, 1]
    extra = metadata['dimension'] - len(low)
    return spaces.Box(np.array(low + [0] * extra, dtype=np.float32),
                      np.array(high + [1] * extra, dtype=np.float32), dtype=np.float32)


def terrain_features(game):
    """Fixed-cost tile-column probes using rectangle extents and half-open bounds.

    Out-of-world is no support, not a clamped edge tile. A gap means no solid
    support within the horizon (water counts as a gap). Water behind the first
    solid surface is occluded. Airborne probes use the actual feet, never flags.
    """
    rect, data, size = game.player.rect, game.world_data, TILEMAP.TILE_SIZE
    horizon = PROBE_DEPTH_TILES * size
    values = []
    for offset in PROBE_OFFSETS:
        x = rect.centerx if offset == 0 else rect.right + (offset - 1) * size
        col = x // size
        def tile(row):
            if 0 <= row < len(data) and 0 <= col < len(data[row]):
                return data[row][col]
            return None
        valid = tile(rect.bottom // size) is not None
        obstacle = any(TILEMAP.DIRT_TILE_FIRST <= t <= TILEMAP.DIRT_TILE_LAST
                       for row in range(max(0, rect.top // size),
                                        min(len(data), (rect.bottom - 1) // size + 1))
                       if (t := tile(row)) is not None)
        support, water, depth = False, False, 1.0
        for row in range(max(0, rect.bottom // size),
                         min(len(data), (rect.bottom + horizon - 1) // size + 1)):
            t = tile(row)
            if t is None:
                continue
            support = TILEMAP.DIRT_TILE_FIRST <= t <= TILEMAP.DIRT_TILE_LAST
            water = TILEMAP.WATER_TILE_FIRST <= t <= TILEMAP.WATER_TILE_LAST
            if support or water:
                depth = max(0, row * size - rect.bottom) / horizon
                break
        values.extend((valid, obstacle, support, water, not support, depth))
    return values


def encode_observation(env, baseline):
    mode = env.observation_mode
    values = list(baseline)
    p = env.game.player
    if mode in ('motion', 'motion_terrain'):
        values.extend((p.vel_x * p.direction.value, p.vel_y, not p.in_air))
    if mode in ('terrain', 'motion_terrain'):
        values.extend(terrain_features(env.game))
    return np.array(values, dtype=np.float32)
