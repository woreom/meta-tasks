"""Read a dataset config and expand it into the arms of the interface experiment."""
import yaml


def load(path):
    with open(path) as f:
        return yaml.safe_load(f)


def _w(w):
    return ("%g" % w).replace(".", "p")


def arms(cfg):
    """All arms. An arm says only WHAT is attached and HOW, never a rate of its own."""
    t = cfg["interface_test"]
    out = [dict(name="pn_base", learner="pn", attach="none", objective="none", length="train"),
           dict(name="pn_base_equal_time", learner="pn", attach="none", objective="none", length="equal_time")]
    for obj in t["objectives"]:
        out.append(dict(name="pn_slot_%s" % obj, learner="pn", attach="slot", objective=obj, length="train"))
        for w in t["sum_weights"]:
            out.append(dict(name="pn_sum_w%s_%s" % (_w(w), obj), learner="pn", attach="sum", w=float(w),
                            objective=obj, length="train"))
    out.append(dict(name="ridge_base", learner="ridge", attach="none", objective="none", length="train"))
    for obj in t["ridge_objectives"]:
        out.append(dict(name="ridge_slot_%s" % obj, learner="ridge", attach="slot", objective=obj, length="train"))
    return out


def episodes_for(cfg, arm):
    t = cfg["interface_test"]
    if arm["length"] == "equal_time":
        if not t.get("equal_time_episodes"):
            raise ValueError("equal_time_episodes must be set from the cost measurement before running")
        return int(t["equal_time_episodes"])
    return int(t["train_episodes"])


def val_points(cfg, arm):
    """Validation episodes; a longer run keeps the same spacing to its end."""
    t = cfg["interface_test"]
    n = episodes_for(cfg, arm)
    pts = [p for p in t["val_at"] if p <= n]
    step = t["val_at"][-1] - t["val_at"][-2]
    while pts[-1] + step <= n:
        pts.append(pts[-1] + step)
    if pts[-1] != n:
        pts.append(n)
    return pts
