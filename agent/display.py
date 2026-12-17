"""Human-readable summaries of the same results written by the evaluator CLI."""


def format_result(result: dict, *, all_paths: bool = False) -> str:
    """Display the answer before the detailed waypoint lists."""
    status = result["status"].upper().replace("_", " ")
    header = [status]
    if result["preference"]:
        header.append("Shortest" if result["preference"] == "shortest" else "Greatest clearance")
    header.append(f"Attempts {result['attempts']}/{result['max_attempts']}")
    lines = ["  |  ".join(header)]
    if result.get("constraints_applied") and not result.get("error"):
        ids = result["constraints_applied"]["obstacle_ids"]
        lines.append("Active obstacles  " + (", ".join(ids) or "none"))
    if result.get("error"):
        error = result["error"]
        lines.append(f"{error['code']}  {error['message']}")
    if result.get("shortfall"):
        lines.append(result["shortfall"]["reason"])

    winner = result["recommended_route_id"]
    if winner:
        lines.extend(["", "Rank  Route     Length    Min clearance   Waypoints"])
        for route in result["routes"]:
            gap = "No obstacles" if route.get("clearance_unbounded") else f"{route['min_clearance_m']:.3f} m"
            label = "   <-- Recommended" if route["id"] == winner else ""
            lines.append(
                f"{route['rank']:>4}  {route['id']:<5} {route['length_m']:>7.3f} m"
                f"  {gap:>15}   {len(route['waypoints']):>9}{label}"
            )
        lines.append("")
        for route in result["routes"]:
            if all_paths or route["id"] == winner:
                points = " -> ".join(str(tuple(p)) for p in route["waypoints"])
                lines.append(f"{route['id']}  {points}")
    return "\n".join(lines)
