"""Deterministic texts: the fallback when the LLM is unavailable, and the method note."""
import numpy as np

from src.agents.rules import TZ

ALERT_TEMPLATES = {
    "aqi": dict(
        general_public="{label}: AQI up to {peak:.0f} is forecast between {start} and {end}. Limit long outdoor exertion and keep windows closed in the worst hours.",
        sensitive_groups="People with asthma, heart or lung disease, children and older adults should stay indoors where possible between {start} and {end} and keep their medication at hand.",
        outdoor_workers="Outdoor workers should reduce strenuous work between {start} and {end}, take breaks indoors, and wear a fitted mask (N95/KN95) if work cannot be moved."),
    "heat": dict(
        general_public="{label}: temperatures up to {peak:.0f} C are forecast between {start} and {end}. Drink water regularly and avoid direct sun in the afternoon.",
        sensitive_groups="Older adults, young children and people with chronic illness should stay in cool places between {start} and {end} and watch for dizziness or exhaustion.",
        outdoor_workers="Outdoor workers should schedule heavy work for cooler hours, take frequent shaded breaks and drink water often between {start} and {end}."),
    "cold": dict(
        general_public="{label}: temperatures down to {peak:.0f} C are forecast between {start} and {end}. Dress warmly, especially in the early morning.",
        sensitive_groups="Older adults, infants and people with chronic illness should keep warm indoors between {start} and {end}.",
        outdoor_workers="Outdoor workers should wear layers and take warm-up breaks between {start} and {end}."),
    "uv": dict(
        general_public="{label}: UV index up to {peak:.0f} is forecast between {start} and {end}. Use sunscreen, a hat and sunglasses outdoors.",
        sensitive_groups="Children, people with fair skin and those on photosensitising medication should stay in the shade between {start} and {end}.",
        outdoor_workers="Outdoor workers should cover skin, use sunscreen and rest in the shade between {start} and {end}."),
    "wind": dict(
        general_public="{label}: wind up to {peak:.0f} m/s is forecast between {start} and {end}. Secure loose objects and take care when driving.",
        sensitive_groups="People with breathing problems should avoid dusty areas between {start} and {end}.",
        outdoor_workers="Outdoor workers should avoid work at height and secure materials between {start} and {end}."),
    "rain": dict(
        general_public="{label}: the chance of rain reaches {peak:.0%} between {start} and {end}. Carry an umbrella and allow extra travel time.",
        sensitive_groups="Older adults should take care on wet and slippery surfaces between {start} and {end}.",
        outdoor_workers="Outdoor workers should plan for wet conditions between {start} and {end} and protect equipment and electrics."),
    "dry": dict(
        general_public="{label}: humidity as low as {peak:.0f}% is forecast between {start} and {end}. Drink water and moisturise skin.",
        sensitive_groups="People with asthma or dry-eye problems may feel discomfort between {start} and {end}.",
        outdoor_workers="Outdoor workers should drink water regularly between {start} and {end}."),
}


def alert_text(alert):
    t = ALERT_TEMPLATES[alert["rule"].split("_")[0]]
    f = dict(label=alert["label"], peak=alert["peak"], start=alert["start_local"], end=alert["end_local"])
    return {k: v.format(**f) for k, v in t.items()}


def compass(deg):
    names = ["north", "north-east", "east", "south-east", "south", "south-west", "west", "north-west"]
    return names[int(((deg % 360) + 22.5) // 45) % 8]


def summarize(fc):
    """Compact facts about the forecast window (future hours only), in Karachi local time.
    Key names carry the unit, so a model cannot mistake a fraction for a percentage."""
    fc = fc.sort_values("ts_target").reset_index(drop=True)
    local = fc["ts_target"].dt.tz_convert(TZ)
    out = {"window": f"{local.iloc[0]:%a %H:%M} to {local.iloc[-1]:%a %H:%M} (Karachi time)",
           "hours": int(len(fc))}
    names = {"temp_c": ("temperature_c", 1), "humidity": ("humidity_percent", 1), "aqi": ("aqi", 1),
             "uv_index": ("uv_index", 1), "wind_speed_ms": ("wind_speed_ms", 1),
             "rain_prob": ("rain_chance_percent", 100)}
    for m, (key, k) in names.items():
        s = fc[m] * k
        out[key] = dict(min=round(float(s.min()), 2), max=round(float(s.max()), 2),
                        mean=round(float(s.mean()), 2), peak_time=f"{local[s.idxmax()]:%H:%M}")
    ang = np.radians(fc["wind_dir_deg"])
    out["wind_direction"] = compass(float(np.degrees(np.arctan2(np.sin(ang).mean(), np.cos(ang).mean()))))
    return out


def template_report(summary, alerts):
    s = summary
    parts = [f"Karachi weather outlook for {s['window']}.",
             f"Temperatures are expected between {s['temperature_c']['min']:.0f} and {s['temperature_c']['max']:.0f} C, "
             f"peaking around {s['temperature_c']['peak_time']}, with humidity between {s['humidity_percent']['min']:.0f}% and {s['humidity_percent']['max']:.0f}%.",
             f"Air quality is forecast at an AQI of {s['aqi']['min']:.0f} to {s['aqi']['max']:.0f}.",
             f"UV reaches {s['uv_index']['max']:.1f} around {s['uv_index']['peak_time']}.",
             f"Winds will be mostly from the {s['wind_direction']}, up to {s['wind_speed_ms']['max']:.1f} m/s.",
             f"The chance of rain peaks at {s['rain_chance_percent']['max']:.0f}%."]
    if alerts:
        parts.append("Active alerts: " + "; ".join(
            f"{a['label']} ({a['level']}, {a['start_local']} to {a['end_local']})" for a in alerts) + ".")
    else:
        parts.append("No weather or air-quality alerts are active.")
    return " ".join(parts)


def method_note(champions):
    def name(m):
        c = champions.get(m, "?")
        return "same hour 24 h earlier" if c == "naive" else c.split("|")[0]
    return ("Method: forecasts are made 24 hours ahead from the latest observations. "
            f"Temperature uses {name('temp_c')}, UV uses {name('uv_index')}, AQI uses {name('aqi')}. "
            "Rain amounts are indicative only, and wind direction is unreliable when the wind is below about 1 m/s.")
