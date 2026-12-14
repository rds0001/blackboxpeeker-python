"""Optional explicit graphics."""

from ._result import as_table


def plot(result, table, target):
    try:
        import matplotlib.pyplot as plt
    except ImportError as e:
        raise ImportError("Install matplotlib or blackboxpeeker[plot] for plotting.") from e
    if table not in ("attributions", "profiles", "importance"):
        raise ValueError("Choose attributions, importance or profiles.")
    if target is None:
        if len(result.targets) != 1:
            raise ValueError("Choose a single target by name.")
        target = result.targets[0]
    rows = [row for row in as_table(result, table) if row["target_id"] == target]
    if not rows or not any(row["value"] is not None for row in rows):
        raise ValueError("No usable values. Inspect diagnostics and target.")
    _, ax = plt.subplots()
    if table == "profiles":
        if result.methods["profile"]["quantitative"]:
            ax.plot([row["candidate"] for row in rows], [row["value"] for row in rows], marker="o")
        else:
            valid = [row for row in rows if row["value"] is not None]
            ax.bar(
                range(len(valid)),
                [row["value"] for row in valid],
                tick_label=[str(row["candidate"]) for row in valid],
            )
        ax.set_xlabel(rows[0]["feature_id"])
        ax.set_ylabel(target)
    else:
        ax.barh([row["feature_id"] for row in rows], [row["value"] for row in rows])
        ax.set_xlabel(f"{table} ({target})")
    return ax
