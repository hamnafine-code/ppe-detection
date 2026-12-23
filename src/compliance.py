def _center(b):
    return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)

def _area(b):
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])

def _inside(pt, b):
    return b[0] <= pt[0] <= b[2] and b[1] <= pt[1] <= b[3]

def _helmet_zone(p, cy):
    # helmet must sit in the top 40% of the person box
    return cy <= p[1] + 0.4 * (p[3] - p[1])

def _vest_zone(p, cy):
    # vest must sit in the middle band (20% to 80% of height)
    h = p[3] - p[1]
    return p[1] + 0.2 * h <= cy <= p[1] + 0.8 * h

def _assign(items, persons, zone_ok):
    """Map each item to one person index: the smallest person box that contains it."""
    owners = {}
    for item in items:
        c = _center(item)
        candidates = [
            i for i, p in enumerate(persons)
            if _inside(c, p) and zone_ok(p, c[1])
        ]
        if candidates:
            owner = min(candidates, key=lambda i: _area(persons[i]))
            owners.setdefault(owner, []).append(item)
    return owners

def check_compliance(persons, helmets, vests):
    """
    persons, helmets, vests: lists of (x1, y1, x2, y2, confidence)
    Returns one record per detected person.
    """
    helmet_owners = _assign(helmets, persons, _helmet_zone)
    vest_owners = _assign(vests, persons, _vest_zone)

    records = []
    for i, p in enumerate(persons):
        has_helmet = i in helmet_owners
        has_vest = i in vest_owners
        reasons = []
        if not has_helmet:
            reasons.append("no_helmet")
        if not has_vest:
            reasons.append("no_vest")
        records.append({
            "person_id": i,
            "bbox": [float(v) for v in p[:4]],
            "confidence": float(p[4]),
            "helmet": has_helmet,
            "vest": has_vest,
            "violation": bool(reasons),
            "reason": reasons,
        })
    return records