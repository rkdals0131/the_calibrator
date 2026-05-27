"""Build ROS 2 QoS profiles from YAML config."""

from __future__ import annotations

from typing import Any

from rclpy.qos import (
    DurabilityPolicy,
    HistoryPolicy,
    QoSProfile,
    ReliabilityPolicy,
)


def qos_profile(config: dict[str, Any]) -> QoSProfile:
    """Create a QoSProfile from a config mapping."""
    reliability = str(config.get('reliability', 'reliable')).lower()
    durability = str(config.get('durability', 'volatile')).lower()
    history = str(config.get('history', 'keep_last')).lower()
    return QoSProfile(
        reliability=ReliabilityPolicy.BEST_EFFORT
        if reliability == 'best_effort'
        else ReliabilityPolicy.RELIABLE,
        durability=DurabilityPolicy.TRANSIENT_LOCAL
        if durability == 'transient_local'
        else DurabilityPolicy.VOLATILE,
        history=HistoryPolicy.KEEP_ALL if history == 'keep_all'
        else HistoryPolicy.KEEP_LAST,
        depth=int(config.get('depth', 10)),
    )
