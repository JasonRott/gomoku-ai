"""Budget labels use the configuration that owns the underlying values."""

from ...final_integration.registry import DEMO_PRESETS

FIXED_PRESETS = {"Quick": 1., "Standard": DEMO_PRESETS["Standard"], "Strong": DEMO_PRESETS["Strong"],
                 "Deep": 10., "Expert": DEMO_PRESETS["Expert"]}
CONTINUOUS_LIMITS = {"Short": 30., "Standard": 60., "Extended": 300., "Until Move / Stop": None}


def timed(name, seconds, *, unlimited="No Search"):
    return f"{name} ({seconds:g} s)" if seconds is not None else (
        name if name == unlimited else f"{name} ({unlimited})")


def limits(spec, *, empty="No Search Budget"):
    values = [(spec.get(key), unit) for key,unit in (
        ("seconds","s"),("simulations","simulations"),("nodes","nodes"),("depth","ply depth"))]
    return " / ".join(f"{value:g} {unit}" for value,unit in values if value is not None) or empty


def status(name, elapsed, seconds):
    return f"{name}: {elapsed:.1f} / {seconds:.1f} s" if seconds is not None else f"{name}: {elapsed:.1f} s elapsed"
