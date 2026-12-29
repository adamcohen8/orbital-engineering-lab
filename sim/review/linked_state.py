"""Bounded, replayable interactions over an authorized scientific projection."""

from __future__ import annotations

from copy import deepcopy

from sim.review.od import _label, _number
from sim.review.visual_transforms import shape

SELECTION = "oel.visualization.selection.v1"
MAX_ACTIONS = 256


def _text(text):
    _label(text)
    if len(text) > 120:
        raise ValueError("Use at most 120 printable characters")
    return text


def _range(pair):
    if not isinstance(pair, list) or len(pair) != 2:
        raise ValueError("Expected an inclusive coordinate pair")
    _number(*pair)
    if pair[0] >= pair[1]:
        raise ValueError("Use increasing bounds")


def initial(model):
    return dict(
        index=0,
        ids=[],
        where={},
        hidden=[],
        zoom={},
        camera={},
        mode="original",
        summary="original",
        note="",
        reason="Exploratory selection",
    )


def xy(point, state, panel):
    if "poses" in point:
        return point["poses"][state["camera"].get(panel, 0)]
    return point["xy"]


def matches(row, state):
    return all(row["attrs"].get(k) == v for k, v in state["where"].items())


def _ids(frame, state=None):
    return list(
        dict.fromkeys(
            tuple(row["id"]) for series in frame["series"] for row in series if state is None or matches(row, state)
        )
    )


def _plain_action(value, depth=3):
    # Valid actions nest no deeper than a list of ID arrays. Never inspect
    # a custom container while deciding whether replay can reuse IDs.
    if type(value) in (str, int, float, bool, type(None)):
        return True
    if depth and type(value) is list and len(value) <= 10000:
        return all(_plain_action(v, depth - 1) for v in value)
    if depth and type(value) is dict and len(value) <= 10000:
        return all(type(k) is str and _plain_action(v, depth - 1) for k, v in value.items())
    return False


def _plain_series(frame):
    if type(frame) is not dict or type(frame.get("series")) is not list:
        return False
    for rows in frame["series"]:
        if type(rows) is not list:
            return False
        for row in rows:
            if type(row) is not dict:
                return False
            key, attrs = row.get("id"), row.get("attrs")
            if type(key) is not list or type(attrs) is not dict:
                return False
            for value in key:
                if type(value) not in (str, int, float):
                    return False
            for field, value in attrs.items():
                if type(field) is not str or type(value) not in (str, int, float):
                    return False
    return True


def apply(model, state, action):
    """Apply one typed operation. Input IDs are tuples of scientific fields, never display indices."""
    return _apply(model, state, action, _ids)


def _apply(model, state, action, frame_ids):
    if not isinstance(action, dict):
        raise ValueError("Expected a linked view action")
    kind = action.get("op")
    if "reason" in action and kind not in ("select", "brush", "reset"):
        # A local justification travels with the trace without overwriting
        # the reason for choosing the population.
        _text(action["reason"])
        action = {k: v for k, v in action.items() if k != "reason"}
    frame = model["frames"][state["index"]]
    if kind == "reset":
        shape(action, "op")
        return initial(model)
    if kind in ("brush", "zoom", "camera"):
        panel = action.get("panel")
        if panel not in model["panels"]:
            raise ValueError("Choose a declared panel")
        if kind != "camera":
            _range(action.get("x"))
            _range(action.get("y"))
    if kind in ("select", "brush"):
        shape(action, "op " + ("ids" if kind == "select" else "panel x y"), "combine reason")
        prior = set(map(tuple, state["ids"]))
        available = frame_ids(frame, state)
        if kind == "select":
            ids = action["ids"]
            if (
                not isinstance(ids, list)
                or len(ids) > 10000
                or any(not isinstance(v, list) or any(type(k) not in (str, int, float) for k in v) for v in ids)
            ):
                raise ValueError("Supply a list of ID arrays")
            hit = set(map(tuple, ids))
            if len(hit) != len(ids) or not hit.issubset(available):
                raise ValueError(
                    f"Unknown, excluded or duplicate scientific ID. Supply only key values in {model['key']} order, e.g. {list(available[0]) if available else 'no eligible IDs'} in an outer list"
                )
        else:
            hit = set()
            for layer, rows in zip(model["layers"], frame["series"], strict=True):
                if layer["panel"] != panel or layer["id"] in state["hidden"]:
                    continue
                for row in rows:
                    coords = xy(row, state, panel)
                    if (
                        not coords
                        or not matches(row, state)
                        or state["mode"] == "selected"
                        and tuple(row["id"]) not in prior
                    ):
                        continue
                    if all(lo <= v <= hi for (lo, hi), v in zip((action["x"], action["y"]), coords, strict=True)):
                        hit.add(tuple(row["id"]))
        combine = action.get("combine", "replace")
        if combine not in ("replace", "union", "intersect"):
            raise ValueError("Choose replace, union or intersect")
        if combine == "union":
            hit |= prior
        elif combine == "intersect":
            hit &= prior
        order = dict.fromkeys([*frame_ids(frame), *map(tuple, state["ids"])])
        state["ids"] = [list(i) for i in order if i in hit]
        if "reason" in action:
            state["reason"] = _text(action["reason"])
    elif kind == "filter":
        shape(action, "op where")
        where = action["where"]
        if not isinstance(where, dict) or any(
            k not in model["filters"] or type(v) not in (str, int, float) for k, v in where.items()
        ):
            raise ValueError(
                f"Use exact matches on declared filters {model['filters']}. To select a range, use brush or explicit IDs"
            )
        state["where"] = dict(where)
    elif kind in ("mode", "summary"):
        shape(action, "op value")
        if action["value"] not in ("original", "selected"):
            raise ValueError("Choose original or selected")
        state[kind] = action["value"]
    elif kind in ("reason", "note"):
        shape(action, "op text")
        state[kind] = _text(action["text"])
    elif kind == "seek":
        shape(action, "op tick")
        ticks = [f["tick"] for f in model["frames"]]
        if isinstance(action["tick"], bool) or action["tick"] not in ticks:
            raise ValueError("Choose an exact included tick")
        state["index"] = ticks.index(action["tick"])
    elif kind == "legend":
        shape(action, "op layer visible")
        layer = action["layer"]
        if layer not in [v["id"] for v in model["layers"]] or type(action["visible"]) is not bool:
            raise ValueError("Choose a layer ID and boolean visibility")
        state["hidden"] = [v for v in state["hidden"] if v != layer]
        if not action["visible"]:
            state["hidden"].append(layer)
    elif kind == "zoom":
        shape(action, "op panel x y")
        state["zoom"][panel] = [action["x"], action["y"]]
    elif kind == "camera":
        shape(action, "op panel pose")
        pose = action["pose"]
        if type(pose) is not int or not 0 <= pose < model["panels"][panel]["poses"]:
            raise ValueError("Choose an available 3D pose")
        state["camera"][panel] = pose
    else:
        raise ValueError("Unsupported linked view action")
    return state


_DEFAULT_APPLY, _DEFAULT_IDS, _DEFAULT_MATCHES = apply, _ids, matches


def replay_actions(model, actions):
    if not isinstance(actions, list) or len(actions) > MAX_ACTIONS:
        raise ValueError("Use a trace of up to 256 actions")
    state = initial(model)
    populations = {}

    def frame_ids(frame, state=None):
        if not populations and not _plain_series(frame):
            return _ids(frame, state)
        # Select only changes chosen IDs and reason. Filtered and full
        # populations stay in their respective first-occurrence orders.
        filtered = state is not None and bool(state["where"])
        if filtered not in populations:
            populations[filtered] = _ids(frame, state)
        return populations[filtered]

    reusable = (
        type(actions) is list and len(actions) > 1
        and type(model) is dict and type(model.get("frames")) is list
    )
    for action in actions:
        # A custom container or hook may modify the model during replay.
        if reusable and (
            apply is not _DEFAULT_APPLY or _ids is not _DEFAULT_IDS or matches is not _DEFAULT_MATCHES
            or type(action) is not dict or not _plain_action(action)
        ):
            reusable = False
        if reusable and action.get("op") == "select":
            state = _apply(model, state, action, frame_ids)
        else:
            # No reuse across seeks, filter changes, brushes, resets or
            # other operations that may consult different model fields.
            populations.clear()
            state = apply(model, state, action)
    return state


def selection(model, actions):
    state = replay_actions(model, actions)
    frame = model["frames"][state["index"]]
    all_ids = _ids(frame)
    eligible = _ids(frame, state)
    chosen = set(map(tuple, state["ids"]))
    selected = [list(i) for i in eligible if i in chosen]
    weights = {tuple(p["id"]): p["weight"] for series in frame["series"] for p in series if "weight" in p}
    return dict(
        schema=SELECTION,
        disposition="exploratory",
        view_sha256=model["view_sha256"],
        sources=model["sources"],
        key=model["key"],
        tick=frame["tick"],
        revision=frame["revision"],
        actions=deepcopy(actions),
        state=state,
        selected=selected,
        weights=[weights[tuple(i)] for i in selected] if weights else [],
        denominator=len(all_ids),
        excluded=len(all_ids) - len(eligible),
        omitted=frame["omitted"],
    )


def freeze(model, state, index=None):
    """Resolve a particular frame. Statistics count plotted scalar rows, separately from identity counts."""
    index = state["index"] if index is None else index
    frame = model["frames"][index]
    chosen = set(map(tuple, state["ids"]))
    result = []
    for layer, points in zip(model["layers"], frame["series"], strict=True):
        panel = layer["panel"]
        rows = []
        values = []
        last = False
        for p in points:
            selected = tuple(p["id"]) in chosen
            point = xy(p, state, panel)
            allowed = matches(p, state)
            if (
                allowed
                and point
                and (state["summary"] == "original" or selected)
                and model["panels"][panel]["type"] == "cartesian"
            ):
                values.append(point[1])
            show = allowed and (state["mode"] == "original" or selected)
            if show:
                rows.append(dict(p, xy=point, selected=selected, join=p["join"] and last))
            last = bool(show and point)
        result.append(
            dict(
                layer=layer,
                rows=rows,
                visible=layer["id"] not in state["hidden"],
                n=len(values),
                mean=sum(values) / len(values) if values else None,
            )
        )
    ids = _ids(frame)
    eligible = _ids(frame, state)
    return dict(
        index=index,
        tick=frame["tick"],
        state_id=frame["state_id"],
        heading=frame["heading"],
        event=frame["event"],
        cameras={k: v[state["camera"].get(k, 0)] for k, v in frame["cameras"].items()},
        series=result,
        denominator=len(ids),
        excluded=len(ids) - len(eligible),
        omitted=frame["omitted"],
        selected=[list(i) for i in eligible if i in chosen],
        state=dict(state, index=index),
    )
