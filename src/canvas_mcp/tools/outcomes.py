"""Learning-outcome MCP tools for Canvas API.

Canvas keeps learning outcomes in a per-course tree of *outcome groups*; every
course has one root group, and an outcome becomes usable in the course by being
linked into a group (``POST .../outcome_groups/:id/outcomes`` both creates and
links when no ``outcome_id`` is given). These tools cover the educator side of
that: list what exists, read one outcome, create an outcome, and create a
subgroup to organise them. Aligning an outcome to a rubric criterion is done at
rubric-creation time via ``create_rubric`` (pass ``learning_outcome_id`` on the
criterion).
"""

import ast
import json
from typing import Any

from fastmcp import FastMCP
from mcp.types import ToolAnnotations

from ..core.cache import get_course_code, get_course_id
from ..core.client import fetch_all_paginated_results, make_canvas_request
from ..core.dates import truncate_text
from ..core.untrusted_content import (
    FENCE_LEAK_ERROR,
    contains_fence_markers,
    fence_untrusted,
)
from ..core.validation import validate_params
from ..core.write_confirmation import unconfirmed_write_warning

# Canvas's mastery-calculation methods. ``calculation_int`` only applies to the
# first two; Canvas ignores it for the others.
CALCULATION_METHODS = {
    "decaying_average",
    "weighted_average",
    "n_mastery",
    "latest",
    "highest",
    "average",
}


def validate_outcome_ratings(ratings_raw: str) -> list[dict[str, Any]]:
    """Parse and validate the ``ratings`` JSON for an outcome's mastery scale.

    Accepts a JSON (or Python-literal) array of objects, each with a
    ``description`` string and a non-negative ``points`` number. Returns the
    normalised list. Raises ``ValueError`` on any structural problem.
    """
    cleaned = ratings_raw.strip()
    try:
        ratings = json.loads(cleaned)
    except json.JSONDecodeError:
        try:
            ratings = ast.literal_eval(cleaned)
        except (ValueError, SyntaxError) as err:
            raise ValueError(
                "ratings must be a JSON array of {description, points} objects"
            ) from err

    if not isinstance(ratings, list) or not ratings:
        raise ValueError("ratings must be a non-empty JSON array")

    normalised: list[dict[str, Any]] = []
    for i, rating in enumerate(ratings):
        if not isinstance(rating, dict):
            raise ValueError(f"rating {i} must be an object")
        if "description" not in rating:
            raise ValueError(f"rating {i} must have a 'description'")
        if "points" not in rating:
            raise ValueError(f"rating {i} must have 'points'")
        try:
            points = float(rating["points"])
        except (TypeError, ValueError) as err:
            raise ValueError(f"rating {i} points must be a number") from err
        if points < 0:
            raise ValueError(f"rating {i} points must be non-negative")
        normalised.append({"description": str(rating["description"]), "points": points})

    return normalised


def build_outcome_create_form_data(
    title: str,
    description: str | None = None,
    display_name: str | None = None,
    mastery_points: float | None = None,
    ratings: list[dict[str, Any]] | None = None,
    calculation_method: str | None = None,
    calculation_int: int | None = None,
) -> dict[str, str]:
    """Build bracket-notation form data for creating an outcome in a group.

    ``POST /courses/:id/outcome_groups/:group_id/outcomes`` takes form-encoded
    fields; the ``ratings`` scale is sent as repeated ``ratings[][description]`` /
    ``ratings[][points]`` pairs.
    """
    form_data: dict[str, str] = {"title": title}

    if description:
        form_data["description"] = description
    if display_name:
        form_data["display_name"] = display_name
    if mastery_points is not None:
        form_data["mastery_points"] = str(mastery_points)
    if calculation_method:
        form_data["calculation_method"] = calculation_method
    if calculation_int is not None:
        form_data["calculation_int"] = str(calculation_int)

    for rating in ratings or []:
        # Canvas keys the repeated group by position; "ratings[N][field]" and
        # "ratings[][field]" both work, and the indexed form keeps the dict keys
        # unique so nothing is silently dropped.
        idx = len([k for k in form_data if k.startswith("ratings[") and k.endswith("][points]")])
        form_data[f"ratings[{idx}][description]"] = str(rating["description"])
        form_data[f"ratings[{idx}][points]"] = str(float(rating["points"]))

    return form_data


def _linked_outcome(response: Any) -> dict[str, Any] | None:
    """Return the embedded outcome dict from an OutcomeLink response, or None.

    ``POST .../outcome_groups/:id/outcomes`` answers with an OutcomeLink whose
    ``outcome`` key holds the outcome that was created or linked. A 200 with no
    such id means Canvas accepted the request but created nothing.
    """
    if not isinstance(response, dict):
        return None
    outcome = response.get("outcome")
    if isinstance(outcome, dict) and outcome.get("id"):
        return outcome
    return None


def format_outcome(outcome: dict[str, Any]) -> str:
    """Render one outcome as fenced, human-readable text."""
    lines = [
        f"  ID: {outcome.get('id', 'N/A')}",
        f"  Title: {outcome.get('title', 'Untitled')}",
    ]
    display_name = outcome.get("display_name")
    if display_name and display_name != outcome.get("title"):
        lines.append(f"  Display name: {display_name}")

    description = outcome.get("description")
    if description:
        lines.append(f"  Description: {truncate_text(description, 300)}")

    if outcome.get("points_possible") is not None:
        lines.append(f"  Points possible: {outcome.get('points_possible')}")
    if outcome.get("mastery_points") is not None:
        lines.append(f"  Mastery points: {outcome.get('mastery_points')}")
    if outcome.get("calculation_method"):
        calc = outcome["calculation_method"]
        if outcome.get("calculation_int") is not None and calc in (
            "decaying_average",
            "weighted_average",
            "n_mastery",
        ):
            calc += f" ({outcome['calculation_int']})"
        lines.append(f"  Calculation: {calc}")

    ratings = outcome.get("ratings")
    if isinstance(ratings, list) and ratings:
        lines.append("  Mastery scale:")
        for rating in sorted(ratings, key=lambda r: r.get("points", 0), reverse=True):
            lines.append(
                f"    - {rating.get('points', 0)} pts: {rating.get('description', 'No description')}"
            )

    lines.append(f"  Assessed: {'Yes' if outcome.get('assessed') else 'No'}")
    return fence_untrusted("\n".join(lines), "Canvas learning outcome")


async def _resolve_group_id(
    course_id: str | int, group_id: str | int | None
) -> tuple[str | None, str | None]:
    """Return ``(group_id, error)``. Falls back to the course's root group."""
    if group_id is not None:
        return str(group_id), None

    groups = await fetch_all_paginated_results(
        f"/courses/{course_id}/outcome_groups"
    )
    if isinstance(groups, dict) and "error" in groups:
        return None, f"Error listing outcome groups: {groups['error']}"
    if not isinstance(groups, list) or not groups:
        return None, "This course has no outcome groups."

    for group in groups:
        if isinstance(group, dict) and not group.get("parent_outcome_group"):
            return str(group.get("id")), None

    # No explicit root marker — the API lists the root first.
    return str(groups[0].get("id")), None


async def _groups_linking_outcome(
    course_id: str | int, outcome_id: str | int
) -> list[str]:
    """Return the IDs of every outcome group in the course that links this outcome."""
    groups = await fetch_all_paginated_results(
        f"/courses/{course_id}/outcome_groups"
    )
    if not isinstance(groups, list):
        return []

    linking: list[str] = []
    target = str(outcome_id)
    for group in groups:
        if not isinstance(group, dict):
            continue
        gid = group.get("id")
        links = await fetch_all_paginated_results(
            f"/courses/{course_id}/outcome_groups/{gid}/outcomes"
        )
        for link in links if isinstance(links, list) else []:
            outcome = link.get("outcome") if isinstance(link, dict) else None
            if isinstance(outcome, dict) and str(outcome.get("id")) == target:
                linking.append(str(gid))
                break
    return linking


def register_outcome_tools(mcp: FastMCP) -> None:
    """Register all learning-outcome MCP tools."""

    @mcp.tool(annotations=ToolAnnotations(read_only_hint=True))
    @validate_params
    async def list_outcomes(course_identifier: str | int) -> str:
        """List the learning outcomes defined in a course, grouped by outcome group.

        Args:
            course_identifier: Course code or Canvas ID
        """
        course_id = await get_course_id(course_identifier)
        course_display = await get_course_code(course_id) or course_identifier

        groups = await fetch_all_paginated_results(
            f"/courses/{course_id}/outcome_groups"
        )
        if isinstance(groups, dict) and "error" in groups:
            return f"Error listing outcome groups: {groups['error']}"
        if not isinstance(groups, list) or not groups:
            return f"No outcome groups found for course {course_display}."

        blocks: list[str] = []
        total_outcomes = 0
        for group in groups:
            if not isinstance(group, dict):
                continue
            group_id = group.get("id")
            links = await fetch_all_paginated_results(
                f"/courses/{course_id}/outcome_groups/{group_id}/outcomes",
                params={"outcome_style": "full"},
            )
            outcomes = [
                link["outcome"]
                for link in (links if isinstance(links, list) else [])
                if isinstance(link, dict) and isinstance(link.get("outcome"), dict)
            ]
            total_outcomes += len(outcomes)

            header = (
                f"Outcome group: {group.get('title', 'Untitled')} "
                f"(ID: {group_id}"
                + (", root" if not group.get("parent_outcome_group") else "")
                + ")"
            )
            body = "\n\n".join(format_outcome(o) for o in outcomes) if outcomes else "  (no outcomes)"
            blocks.append(f"{header}\n{body}")

        result = f"Learning outcomes for course {course_display}:\n\n"
        result += "\n\n".join(blocks)
        result += f"\n\n{len(groups)} group(s), {total_outcomes} outcome(s) total."
        return result

    @mcp.tool(annotations=ToolAnnotations(read_only_hint=True))
    @validate_params
    async def get_outcome(outcome_id: str | int) -> str:
        """Get the full detail of a single learning outcome by its ID.

        Args:
            outcome_id: Canvas outcome ID (from list_outcomes)
        """
        response = await make_canvas_request("get", f"/outcomes/{outcome_id}")
        if isinstance(response, dict) and "error" in response:
            return f"Error fetching outcome: {response['error']}"

        result = f"Outcome {outcome_id}:\n\n"
        result += format_outcome(response)
        if response.get("has_updateable_rubrics"):
            result += "\n\nNote: this outcome is aligned to one or more rubrics."
        return result

    @mcp.tool(
        annotations=ToolAnnotations(destructive_hint=False, idempotent_hint=False)
    )
    @validate_params
    async def create_outcome(
        course_identifier: str | int,
        title: str,
        description: str | None = None,
        display_name: str | None = None,
        group_id: str | int | None = None,
        mastery_points: float | None = None,
        ratings: str | None = None,
        calculation_method: str | None = None,
        calculation_int: int | None = None,
    ) -> str:
        """Create a new learning outcome in a course.

        The outcome is created and linked into an outcome group in one call. With
        no ``group_id`` it lands in the course's root outcome group.

        ``ratings`` is an optional JSON array defining the mastery scale, e.g.::

            [{"description": "Exceeds", "points": 4},
             {"description": "Meets", "points": 3},
             {"description": "Approaching", "points": 2},
             {"description": "Below", "points": 1}]

        Args:
            course_identifier: Course code or Canvas ID
            title: Outcome title
            description: Longer description of what the outcome measures
            display_name: Friendly name used in reports (defaults to title)
            group_id: Outcome group to create it in (default: the course root group)
            mastery_points: Points at or above which the outcome counts as mastered
            ratings: JSON array of {description, points} mastery-scale levels
            calculation_method: One of decaying_average, weighted_average, n_mastery,
                latest, highest, average
            calculation_int: Parameter for decaying_average / weighted_average /
                n_mastery (Canvas default: 65)
        """
        if contains_fence_markers(title) or (
            description and contains_fence_markers(description)
        ):
            return FENCE_LEAK_ERROR

        if calculation_method and calculation_method not in CALCULATION_METHODS:
            return (
                f"Error: calculation_method must be one of "
                f"{', '.join(sorted(CALCULATION_METHODS))}"
            )

        parsed_ratings: list[dict[str, Any]] | None = None
        if ratings:
            try:
                parsed_ratings = validate_outcome_ratings(ratings)
            except ValueError as exc:
                return f"Error: Invalid ratings — {exc}"

        course_id = await get_course_id(course_identifier)
        group_id_str, group_err = await _resolve_group_id(course_id, group_id)
        if group_err:
            return group_err

        form_data = build_outcome_create_form_data(
            title=title,
            description=description,
            display_name=display_name,
            mastery_points=mastery_points,
            ratings=parsed_ratings,
            calculation_method=calculation_method,
            calculation_int=calculation_int,
        )

        response = await make_canvas_request(
            "post",
            f"/courses/{course_id}/outcome_groups/{group_id_str}/outcomes",
            data=form_data,
            use_form_data=True,
        )
        if isinstance(response, dict) and "error" in response:
            return f"Error creating outcome: {response['error']}"

        course_display = await get_course_code(course_id) or course_identifier
        outcome = _linked_outcome(response)
        if not outcome:
            return unconfirmed_write_warning(
                "the outcome was created and linked into the course",
                {
                    "Course": course_display,
                    "Outcome group ID": group_id_str,
                    "Title": title,
                },
                "Canvas accepted the request but returned no outcome ID. Check "
                "the course Outcomes page before relying on it.",
            )

        result = "Outcome created successfully!\n\n"
        result += f"Course: {course_display}\n"
        result += f"Outcome group ID: {group_id_str}\n\n"
        result += format_outcome(outcome)
        return result

    @mcp.tool(
        annotations=ToolAnnotations(destructive_hint=False, idempotent_hint=False)
    )
    @validate_params
    async def create_outcome_group(
        course_identifier: str | int,
        title: str,
        description: str | None = None,
        parent_group_id: str | int | None = None,
    ) -> str:
        """Create a new outcome group (folder) in a course.

        With no ``parent_group_id`` the group is created directly under the
        course's root outcome group.

        Args:
            course_identifier: Course code or Canvas ID
            title: Title of the new outcome group
            description: Optional description of the group
            parent_group_id: Group to nest this under (default: the course root group)
        """
        if contains_fence_markers(title) or (
            description and contains_fence_markers(description)
        ):
            return FENCE_LEAK_ERROR

        course_id = await get_course_id(course_identifier)
        parent_id_str, parent_err = await _resolve_group_id(course_id, parent_group_id)
        if parent_err:
            return parent_err

        form_data: dict[str, str] = {"title": title}
        if description:
            form_data["description"] = description

        response = await make_canvas_request(
            "post",
            f"/courses/{course_id}/outcome_groups/{parent_id_str}/subgroups",
            data=form_data,
            use_form_data=True,
        )
        if isinstance(response, dict) and "error" in response:
            return f"Error creating outcome group: {response['error']}"

        course_display = await get_course_code(course_id) or course_identifier
        new_id = response.get("id") if isinstance(response, dict) else None
        if not new_id:
            return unconfirmed_write_warning(
                "the outcome group was created",
                {
                    "Course": course_display,
                    "Parent group ID": parent_id_str,
                    "Title": title,
                },
                "Canvas accepted the request but returned no group ID. Check the "
                "course Outcomes page before relying on it.",
            )

        result = "Outcome group created successfully!\n\n"
        result += f"Course: {course_display}\n"
        result += f"Group ID: {new_id}\n"
        result += f"Parent group ID: {parent_id_str}\n"
        result += fence_untrusted(
            f"  Title: {response.get('title', title)}", "Canvas outcome group"
        )
        return result

    @mcp.tool(
        annotations=ToolAnnotations(destructive_hint=True, idempotent_hint=True)
    )
    @validate_params
    async def move_outcome(
        course_identifier: str | int,
        outcome_id: str | int,
        to_group_id: str | int,
        from_group_id: str | int | None = None,
    ) -> str:
        """Move a learning outcome from one outcome group to another.

        Links the outcome into ``to_group_id`` and unlinks it from its current
        group. With no ``from_group_id`` the current group is looked up; if the
        outcome is linked in more than one group you must name which one to move
        it out of.

        Args:
            course_identifier: Course code or Canvas ID
            outcome_id: Canvas outcome ID (from list_outcomes)
            to_group_id: Outcome group to move the outcome into
            from_group_id: Group to move it out of (default: auto-detected)
        """
        course_id = await get_course_id(course_identifier)

        if from_group_id is None:
            current = await _groups_linking_outcome(course_id, outcome_id)
            if not current:
                return (
                    f"Error: outcome {outcome_id} is not linked into any outcome "
                    f"group in this course — nothing to move."
                )
            if len(current) > 1:
                return (
                    f"Error: outcome {outcome_id} is linked in multiple groups "
                    f"({', '.join(current)}). Pass from_group_id to say which one "
                    f"to move it out of."
                )
            from_group_id = current[0]

        if str(from_group_id) == str(to_group_id):
            return f"Outcome {outcome_id} is already in group {to_group_id}; nothing to do."

        response = await make_canvas_request(
            "post",
            f"/courses/{course_id}/outcome_groups/{to_group_id}/outcomes",
            data={
                "outcome_id": str(outcome_id),
                "move_from": str(from_group_id),
            },
            use_form_data=True,
        )
        if isinstance(response, dict) and "error" in response:
            return f"Error moving outcome: {response['error']}"

        course_display = await get_course_code(course_id) or course_identifier
        landed_group = response.get("outcome_group") if isinstance(response, dict) else None
        landed_id = landed_group.get("id") if isinstance(landed_group, dict) else None
        if str(landed_id) != str(to_group_id):
            return unconfirmed_write_warning(
                f"outcome {outcome_id} was moved into group {to_group_id}",
                {
                    "Course": course_display,
                    "From group": from_group_id,
                    "To group": to_group_id,
                    "Group Canvas reported": landed_id,
                },
                "Canvas accepted the request but did not confirm the new link. "
                "Check the course Outcomes page.",
            )

        outcome = _linked_outcome(response)
        result = "Outcome moved successfully!\n\n"
        result += f"Course: {course_display}\n"
        result += f"Outcome ID: {outcome_id}\n"
        result += f"From group: {from_group_id}\n"
        result += f"To group: {to_group_id}\n"
        if outcome:
            result += "\n" + format_outcome(outcome)
        return result
