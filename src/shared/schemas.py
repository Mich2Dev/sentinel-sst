from enum import Enum


class RiskLevel(str, Enum):
    LOW = "low"
    MODERATE = "moderate"
    HIGH = "high"
    CRITICAL = "critical"


class EventType(str, Enum):
    ZONE_INTRUSION = "zone_intrusion"
    NO_PPE = "no_ppe"
    PROHIBITED_BEHAVIOR = "prohibited_behavior"
    NEAR_MISS = "near_miss"


class AlertType(str, Enum):
    PRIVATE_SIGNAL = "private_signal"
    ESCALATE_SST = "escalate_sst"
    ESCALATE_IMMEDIATE = "escalate_immediate"


class EventStatus(str, Enum):
    OPEN = "open"
    ACKNOWLEDGED = "acknowledged"
    RESOLVED = "resolved"
    ESCALATED = "escalated"


class ZoneType(str, Enum):
    EXCLUSION = "exclusion"
    RESTRICTED = "restricted"
    MONITORED = "monitored"
