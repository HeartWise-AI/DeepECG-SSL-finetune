"""Turn a full 10 s 12-lead ECG into what a printed page shows, processed like digitizer output.

Leads: I, II, III, aVR, aVL, aVF, V1-V6. Arrays are (12, 2500) in mV at 250 Hz. Samples keep their page time;
time that is not printed is 0 after each lead's own visible median is subtracted (the rule validated on MHI, 2026-12-22).
"""

import numpy as np

N, PULSE = 2500, 57  # 57 samples = 0.23 s blanked under the printed calibration pulse
LAYOUTS = ("3x4", "3x4+1", "3x4+3", "6x2", "6x2+1", "12x1")
P_LAYOUT = (0.30, 0.40, 0.08, 0.10, 0.05, 0.07)


def visible(layout, pulse=True):
    """Boolean (12, 2500): samples of each lead that the page shows."""
    m = np.zeros((12, N), bool)
    if layout.startswith("3x4"):
        for lead in range(12):
            c = lead // 3
            m[lead, c * 625 : (c + 1) * 625] = True
        for lead in {"3x4": (), "3x4+1": (1,), "3x4+3": (1, 6, 10)}[layout]:
            m[lead] = True
    elif layout.startswith("6x2"):
        m[:6, :1250] = True
        m[6:, 1250:] = True
        if layout == "6x2+1":
            m[1] = True
    elif layout == "12x1":
        m[:] = True
    else:
        raise ValueError(layout)
    if pulse:
        m[:, :PULSE] = False
    return m


def finish(x, m):
    """Subtract each lead's visible median, set the rest to 0. Leads with < 50 visible samples stay 0."""
    out = np.zeros((12, N), np.float32)
    for i in range(12):
        if m[i].sum() >= 50:
            out[i, m[i]] = x[i, m[i]] - np.median(x[i, m[i]])
    return out


def augment(x, rng):
    """Random printed page: layout, small gain and noise errors, sometimes an unread lead."""
    layout = LAYOUTS[rng.choice(len(LAYOUTS), p=P_LAYOUT)]
    m = visible(layout, pulse=rng.random() < 0.8)
    x = x * rng.uniform(0.92, 1.08)
    x = x + rng.normal(0, rng.uniform(0, 0.01), x.shape)
    if rng.random() < 0.15:
        m[rng.choice(12, int(rng.integers(1, 4)), replace=False)] = False
    return finish(x, m)


def from_digitizer(s):
    """Digitizer output (12, 5000) at 500 Hz with NaN where nothing was read -> model input."""
    a = np.asarray(s, np.float32).reshape(12, N, 2)
    ok = np.isfinite(a)
    n = ok.sum(2)
    v = np.where(ok, a, 0).sum(2) / np.maximum(n, 1)
    return finish(v, n > 0)
