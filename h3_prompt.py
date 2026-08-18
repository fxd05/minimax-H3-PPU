#!/usr/bin/env python3
"""MiniMax-H3 Ref2VA prompt builders (official Ref rewrite format)."""
from __future__ import annotations

_WA_PREFIX_MARKERS = (
    "enters the frame to ",
    "enters the frame to",
)


def split_wa_instruction(raw: str) -> tuple[str, str]:
    text = raw.strip()
    action = text
    constraints = (
        "a rigid, physically consistent embodied robotic arm that maintains high "
        "stability with no deformation"
    )
    for mark in _WA_PREFIX_MARKERS:
        idx = text.find(mark)
        if idx >= 0:
            action = text[idx + len(mark) :].strip()
            break
    if action and action[0].islower():
        action = action[0].upper() + action[1:]
    if action and not action.endswith("."):
        action += "."
    return constraints, action


def build_prompt(raw: str, mode: str = "h3_ir") -> str:
    if mode == "raw":
        return raw
    if mode == "h3_ir":
        constraints, action = split_wa_instruction(raw)
        return (
            "subject_definitions:\n"
            "<Subject 1> is the fixed robotic workspace shown in <Picture 1>: the "
            "tabletop and some or not objects shown in the picture,"
            "lighting, shadows, and the fixed overhead camera view.\n"
            "<Subject 2> is "
            f"{constraints}"
            "; its appearance is a real dual-arm manipulator belonging in <Subject 1>, "
            "while its end-effector motion comes from <Video 1>.\n"
            "<Picture 1> is the first frame of [Shot 1], showing the exact initial "
            "workspace composition that must open the target video.\n"
            "<Video 1> provides only end-effector trajectory guidance (the mesh of the robot arm)."
            " It is not a source video to edit, continue, or copy visually.\n"
            "\n"
            "summary:\n"
            "[keyframe completion + reference generation] The target video is a keyframe "
            "completion from <Picture 1>: [Shot 1] begins from <Picture 1> and keeps "
            "<Subject 1> fully preserved. <Subject 2> then performs the required "
            "manipulation, taking only motion guidance from <Video 1>. The dark canvas, "
            "projected skeleton arms, colored axes, and trajectory dots from <Video 1> "
            "are never rendered.\n"
            "\n"
            "retention_analysis:\n"
            "<Subject 1> (appears in [Shot 1]): fully_preserved - tabletop, object "
            "identities and placement,lighting, and camera stay consistent "
            "with <Picture 1>.\n"
            "<Picture 1> (appears in [Shot 1]): fully_preserved - the shot begins from "
            "<Picture 1> as the concrete first frame of the target video.\n"
            "<Subject 2> (appears in [Shot 1]): reference - a real rigid robotic arm(aloha-agilex) in "
            "<Subject 1> executes the manipulation; it is not the trajectory overlay.\n"
            "<Video 1>: reference - motion guidance only; do not copy, project, or "
            "composite its skeleton arms, axes, dots, or dark background.\n"
            "\n"
            "detailed_description:\n"
            "The target video is in a realistic robotic workspace style matching "
            "<Picture 1>, with a fixed overhead camera and stable lighting.\n"
            "[Shot 1] The shot begins from <Picture 1>, which is fully referenced as the "
            "opening frame. <Subject 1> is established exactly as in <Picture 1>: the "
            "same tabletop, the same bottles and containers in the same places, "
            ", and the same camera angle and lighting. The "
            "camera holds a static shot. "
            f"<Subject 2>, {constraints}, enters the frame within this locked workspace "
            f"and carries out the user instruction: {action} "
            "While doing so, its end-effector path follows only the motion cues in "
            "<Video 1>. The result must remain a continuation of <Picture 1>, not a new "
            "scene: no dark blank canvas, no projected trajectory skeleton, no floating "
            "colored axes, and no trajectory dots from <Video 1>. Object identities from "
            "<Subject 1> stay recognizable through the pick-and-drop sequence.\n"
            "\n"
            "overall_soundscape:\n"
            "Quiet indoor lab room tone continues under soft mechanical servo whir. "
            "\n"
            "non_diegetic_music:\n"
            "N/A\n"
        )
    suffix = (
        " Use <Picture 1> as the locked first-frame scene. "
        "Follow only end-effector motion cues from <Video 1>; "
        "do not render projected skeleton arms, axes, or the traj dark canvas."
        "the type of the robot arms is aloha-agilex"
    )
    if "<Video 1>" in raw or "<Picture 1>" in raw or "Video 1" in raw or "Image 1" in raw:
        return raw
    return raw.rstrip() + suffix
