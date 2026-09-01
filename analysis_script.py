#!/usr/bin/env python3
"""Compare four Qwen-27B benchmark result files."""

import json
import sys
from collections import defaultdict

FILES = {
    "baseline": "visualizer/runs/local/qwen-27b-api-baseline.json",
    "recipe_guided": "visualizer/runs/local/qwen-27b-recipe-guided-v2.json",
    "orchestrated": "visualizer/runs/local/qwen-27b-graph-orchestrated-full.json",
    "constrained": "visualizer/runs/local/qwen-27b-graph-constrained.json",
}

VARIANT_ORDER = ["baseline", "recipe_guided", "orchestrated", "constrained"]

def load_all():
    data = {}
    for key, path in FILES.items():
        with open(path) as f:
            data[key] = json.load(f)
    return data

def get_domain(task_name):
    return task_name.split(".")[0]

def count_tool_calls(messages):
    """Count assistant messages that have tool_calls."""
    count = 0
    for msg in messages:
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            tc = msg["tool_calls"]
            if isinstance(tc, list):
                count += len(tc)
            else:
                count += 1
    return count

def count_assistant_tool_steps(messages):
    """Count assistant turns that have at least one tool_call."""
    count = 0
    for msg in messages:
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            count += 1
    return count

# ─────────────────────────────────────────────
# Analysis 1: Per-domain pass rates
# ─────────────────────────────────────────────
def analysis1(data):
    print("=" * 120)
    print("ANALYSIS 1: PER-DOMAIN PASS RATES")
    print("=" * 120)

    # Collect per-domain stats
    domain_stats = {}  # domain -> variant -> {pass, total, score_sum}
    all_domains = set()

    for variant in VARIANT_ORDER:
        tasks = data[variant]["tasks"]
        for t in tasks:
            domain = get_domain(t["name"])
            all_domains.add(domain)
            key = (domain, variant)
            if key not in domain_stats:
                domain_stats[key] = {"passed": 0, "total": 0, "score_sum": 0.0}
            domain_stats[key]["total"] += 1
            domain_stats[key]["score_sum"] += t["score"]
            if t["score"] >= 1.0:
                domain_stats[key]["passed"] += 1

    domains_sorted = sorted(all_domains)

    # Print table
    header = f"{'Domain':<14}"
    for v in VARIANT_ORDER:
        header += f" | {'Pass Rate':>10} {'Avg Score':>10} {'Count':>6}"
    print(header)
    sub = f"{'':14}"
    for v in VARIANT_ORDER:
        label = v[:14]
        sub += f" | {label:>28}"
    print(sub)
    print("-" * 120)

    # Overall row
    for domain in domains_sorted + ["OVERALL"]:
        row = f"{domain:<14}"
        for v in VARIANT_ORDER:
            if domain == "OVERALL":
                s = {"passed": 0, "total": 0, "score_sum": 0.0}
                for d in domains_sorted:
                    k = (d, v)
                    if k in domain_stats:
                        s["passed"] += domain_stats[k]["passed"]
                        s["total"] += domain_stats[k]["total"]
                        s["score_sum"] += domain_stats[k]["score_sum"]
            else:
                s = domain_stats.get((domain, v), {"passed": 0, "total": 0, "score_sum": 0.0})
            if s["total"] > 0:
                pr = s["passed"] / s["total"]
                avg = s["score_sum"] / s["total"]
                row += f" | {pr:>9.1%} {avg:>10.3f} {s['total']:>6}"
            else:
                row += f" | {'N/A':>10} {'N/A':>10} {0:>6}"
        print(row)
        if domain == domains_sorted[-1]:
            print("-" * 120)

    print()

# ─────────────────────────────────────────────
# Analysis 2: Task complexity breakdown
# ─────────────────────────────────────────────
def analysis2(data):
    print("=" * 120)
    print("ANALYSIS 2: TASK COMPLEXITY BREAKDOWN (by number of tool calls made by the model)")
    print("=" * 120)

    buckets = [(1, 3, "1-3"), (4, 6, "4-6"), (7, 10, "7-10"), (11, 15, "11-15"), (16, 25, "16-25"), (26, 9999, "26+")]

    # Build task-level tool call counts for each variant
    for variant in VARIANT_ORDER:
        tasks = data[variant]["tasks"]
        bucket_stats = {label: {"passed": 0, "total": 0, "score_sum": 0.0} for _, _, label in buckets}
        for t in tasks:
            tc = count_tool_calls(t.get("messages", []))
            # Also use num_tool_calls field if messages are not available
            if tc == 0 and "num_tool_calls" in t:
                tc = t["num_tool_calls"]
            for lo, hi, label in buckets:
                if lo <= tc <= hi:
                    bucket_stats[label]["total"] += 1
                    bucket_stats[label]["score_sum"] += t["score"]
                    if t["score"] >= 1.0:
                        bucket_stats[label]["passed"] += 1
                    break

    # Print cross-variant table
    print(f"\n{'Tool Calls':<12}", end="")
    for v in VARIANT_ORDER:
        print(f" | {v:>14} Pass%  {' Count':>6}", end="")
    print()
    print("-" * 120)

    for lo, hi, label in buckets:
        row = f"{label:<12}"
        for variant in VARIANT_ORDER:
            tasks = data[variant]["tasks"]
            passed = 0
            total = 0
            for t in tasks:
                tc = count_tool_calls(t.get("messages", []))
                if tc == 0 and "num_tool_calls" in t:
                    tc = t["num_tool_calls"]
                if lo <= tc <= hi:
                    total += 1
                    if t["score"] >= 1.0:
                        passed += 1
            if total > 0:
                row += f" | {passed/total:>14.1%}  {total:>6}"
            else:
                row += f" | {'N/A':>14}  {0:>6}"
        print(row)

    # Also break by num_tool_calls field
    print(f"\n\nUsing 'num_tool_calls' field from task metadata:")
    print(f"{'Tool Calls':<12}", end="")
    for v in VARIANT_ORDER:
        print(f" | {v:>14} Pass%  {' Count':>6}", end="")
    print()
    print("-" * 120)

    for lo, hi, label in buckets:
        row = f"{label:<12}"
        for variant in VARIANT_ORDER:
            tasks = data[variant]["tasks"]
            passed = 0
            total = 0
            for t in tasks:
                tc = t.get("num_tool_calls", 0)
                if lo <= tc <= hi:
                    total += 1
                    if t["score"] >= 1.0:
                        passed += 1
            if total > 0:
                row += f" | {passed/total:>14.1%}  {total:>6}"
            else:
                row += f" | {'N/A':>14}  {0:>6}"
        print(row)

    # Also break by steps field
    print(f"\n\nUsing 'steps' field (model call count):")
    step_buckets = [(1, 3, "1-3"), (4, 6, "4-6"), (7, 10, "7-10"), (11, 15, "11-15"), (16, 25, "16-25"), (26, 9999, "26+")]
    print(f"{'Steps':<12}", end="")
    for v in VARIANT_ORDER:
        print(f" | {v:>14} Pass%  {' Count':>6}", end="")
    print()
    print("-" * 120)

    for lo, hi, label in step_buckets:
        row = f"{label:<12}"
        for variant in VARIANT_ORDER:
            tasks = data[variant]["tasks"]
            passed = 0
            total = 0
            for t in tasks:
                tc = t.get("steps", t.get("num_model_calls", 0))
                if lo <= tc <= hi:
                    total += 1
                    if t["score"] >= 1.0:
                        passed += 1
            if total > 0:
                row += f" | {passed/total:>14.1%}  {total:>6}"
            else:
                row += f" | {'N/A':>14}  {0:>6}"
        print(row)

    print()

# ─────────────────────────────────────────────
# Analysis 3: Head-to-head comparison
# ─────────────────────────────────────────────
def analysis3(data):
    print("=" * 120)
    print("ANALYSIS 3: HEAD-TO-HEAD COMPARISON")
    print("=" * 120)

    # Build task lookup by name for each variant
    task_by_name = {}
    for variant in VARIANT_ORDER:
        task_by_name[variant] = {}
        for t in data[variant]["tasks"]:
            task_by_name[variant][t["name"]] = t

    all_task_names = sorted(set(
        t["name"] for v in VARIANT_ORDER for t in data[v]["tasks"]
    ))

    # Pairwise comparison
    pairs = [
        ("constrained", "orchestrated"),
        ("constrained", "recipe_guided"),
        ("constrained", "baseline"),
        ("orchestrated", "recipe_guided"),
        ("orchestrated", "baseline"),
        ("recipe_guided", "baseline"),
    ]

    print(f"\n{'Comparison':<35} | {'A wins, B loses':>16} | {'B wins, A loses':>16} | {'Both pass':>10} | {'Both fail':>10} | {'Total':>6}")
    print("-" * 120)

    for a, b in pairs:
        a_win_b_lose = 0
        b_win_a_lose = 0
        both_pass = 0
        both_fail = 0
        total = 0
        for name in all_task_names:
            ta = task_by_name[a].get(name)
            tb = task_by_name[b].get(name)
            if ta is None or tb is None:
                continue
            total += 1
            a_pass = ta["score"] >= 1.0
            b_pass = tb["score"] >= 1.0
            if a_pass and not b_pass:
                a_win_b_lose += 1
            elif b_pass and not a_pass:
                b_win_a_lose += 1
            elif a_pass and b_pass:
                both_pass += 1
            else:
                both_fail += 1
        label = f"{a} vs {b}"
        print(f"{label:<35} | {a_win_b_lose:>16} | {b_win_a_lose:>16} | {both_pass:>10} | {both_fail:>10} | {total:>6}")

    # Detailed: tasks where constrained passes but others don't
    print("\n\nTasks where CONSTRAINED passes but ALL three others fail:")
    print(f"  {'Task Name':<55} {'C Score':>8} {'O Score':>8} {'R Score':>8} {'B Score':>8}")
    print("  " + "-" * 95)
    constrained_unique = []
    for name in all_task_names:
        tc = task_by_name["constrained"].get(name)
        to = task_by_name["orchestrated"].get(name)
        tr = task_by_name["recipe_guided"].get(name)
        tb = task_by_name["baseline"].get(name)
        if tc and to and tr and tb:
            if tc["score"] >= 1.0 and to["score"] < 1.0 and tr["score"] < 1.0 and tb["score"] < 1.0:
                constrained_unique.append(name)
                print(f"  {name:<55} {tc['score']:>8.2f} {to['score']:>8.2f} {tr['score']:>8.2f} {tb['score']:>8.2f}")
    print(f"  Total: {len(constrained_unique)}")

    # Tasks where orchestrated passes but constrained fails
    print("\n\nTasks where ORCHESTRATED passes but CONSTRAINED fails:")
    count = 0
    for name in all_task_names:
        tc = task_by_name["constrained"].get(name)
        to = task_by_name["orchestrated"].get(name)
        if tc and to:
            if to["score"] >= 1.0 and tc["score"] < 1.0:
                count += 1
                if count <= 20:
                    print(f"  {name:<55} C={tc['score']:.2f}  O={to['score']:.2f}")
    if count > 20:
        print(f"  ... and {count - 20} more")
    print(f"  Total: {count}")

    # Domain breakdown of constrained-unique wins
    if constrained_unique:
        print("\n\nDomain breakdown of constrained-unique wins (constrained passes, all others fail):")
        domain_counts = defaultdict(int)
        for name in constrained_unique:
            domain_counts[get_domain(name)] += 1
        for d in sorted(domain_counts.keys()):
            print(f"  {d:<20}: {domain_counts[d]}")

    # Average score comparison
    print("\n\nAverage score by variant (from summary):")
    for v in VARIANT_ORDER:
        s = data[v]["summary"]
        print(f"  {v:<20}: avg_score={s['avg_score']:.4f}  pass_rate={s['pass_rate']:.4f}  passed={s['passed_count']}/{s['passed_count']+s['failed_count']}")

    # Net gain over baseline
    print("\n\nNet gain analysis (vs baseline):")
    for v in ["recipe_guided", "orchestrated", "constrained"]:
        wins_over_baseline = 0
        losses_to_baseline = 0
        for name in all_task_names:
            tv = task_by_name[v].get(name)
            tb = task_by_name["baseline"].get(name)
            if tv and tb:
                if tv["score"] >= 1.0 and tb["score"] < 1.0:
                    wins_over_baseline += 1
                elif tb["score"] >= 1.0 and tv["score"] < 1.0:
                    losses_to_baseline += 1
        net = wins_over_baseline - losses_to_baseline
        print(f"  {v:<20}: +{wins_over_baseline} wins, -{losses_to_baseline} regressions, net={net:+d}")

    print()

# ─────────────────────────────────────────────
# Analysis 4: Constraint violation analysis
# ─────────────────────────────────────────────
def analysis4(data):
    print("=" * 120)
    print("ANALYSIS 4: CONSTRAINT VIOLATION ANALYSIS (constrained run only)")
    print("=" * 120)

    tasks = data["constrained"]["tasks"]
    total_tasks = len(tasks)
    tasks_with_violations = 0
    tasks_without_violations = 0
    tasks_with_violations_passed = 0
    tasks_without_violations_passed = 0
    total_violations = 0
    violations_per_task = []

    # Also track violation types
    violation_messages = []

    for t in tasks:
        violation_count = 0
        for msg in t.get("messages", []):
            content = msg.get("content", "") or ""
            if "STEP_ORDER_VIOLATION" in content:
                # Count occurrences in this message
                vc = content.count("STEP_ORDER_VIOLATION")
                violation_count += vc
        
        violations_per_task.append(violation_count)
        total_violations += violation_count
        passed = t["score"] >= 1.0

        if violation_count > 0:
            tasks_with_violations += 1
            if passed:
                tasks_with_violations_passed += 1
        else:
            tasks_without_violations += 1
            if passed:
                tasks_without_violations_passed += 1

    print(f"\nTotal tasks:                          {total_tasks}")
    print(f"Tasks with >= 1 violation:            {tasks_with_violations} ({tasks_with_violations/total_tasks:.1%})")
    print(f"Tasks with NO violations:             {tasks_without_violations} ({tasks_without_violations/total_tasks:.1%})")
    print(f"Total violations across all tasks:    {total_violations}")
    print(f"Average violations per task:          {total_violations/total_tasks:.2f}")
    if tasks_with_violations > 0:
        print(f"Avg violations (among those with):   {total_violations/tasks_with_violations:.2f}")
    print()

    if tasks_with_violations > 0:
        viol_pass_rate = tasks_with_violations_passed / tasks_with_violations
    else:
        viol_pass_rate = 0
    if tasks_without_violations > 0:
        no_viol_pass_rate = tasks_without_violations_passed / tasks_without_violations
    else:
        no_viol_pass_rate = 0

    print(f"Pass rate WITH violations:            {tasks_with_violations_passed}/{tasks_with_violations} = {viol_pass_rate:.1%}")
    print(f"Pass rate WITHOUT violations:         {tasks_without_violations_passed}/{tasks_without_violations} = {no_viol_pass_rate:.1%}")
    print(f"Delta (no-viol - viol):               {no_viol_pass_rate - viol_pass_rate:+.1%}")
    print()

    # Distribution of violation counts
    print("Distribution of violation counts:")
    from collections import Counter
    vc_dist = Counter(violations_per_task)
    for k in sorted(vc_dist.keys()):
        print(f"  {k} violations: {vc_dist[k]} tasks")
    print()

    # Domain breakdown of violations
    print("Domain breakdown of tasks with violations:")
    domain_viol = defaultdict(lambda: {"with": 0, "without": 0, "with_pass": 0, "without_pass": 0})
    for t in tasks:
        domain = get_domain(t["name"])
        violation_count = 0
        for msg in t.get("messages", []):
            content = msg.get("content", "") or ""
            violation_count += content.count("STEP_ORDER_VIOLATION")
        passed = t["score"] >= 1.0
        if violation_count > 0:
            domain_viol[domain]["with"] += 1
            if passed:
                domain_viol[domain]["with_pass"] += 1
        else:
            domain_viol[domain]["without"] += 1
            if passed:
                domain_viol[domain]["without_pass"] += 1

    print(f"  {'Domain':<14} | {'With Viol':>10} {'Pass%':>8} | {'No Viol':>10} {'Pass%':>8}")
    print("  " + "-" * 60)
    for d in sorted(domain_viol.keys()):
        dv = domain_viol[d]
        wp = dv["with_pass"] / dv["with"] if dv["with"] > 0 else 0
        np_ = dv["without_pass"] / dv["without"] if dv["without"] > 0 else 0
        print(f"  {d:<14} | {dv['with']:>10} {wp:>7.1%} | {dv['without']:>10} {np_:>7.1%}")

    # Also look for other constraint-related messages
    print("\n\nSearching for other constraint-related patterns in tool responses...")
    patterns = ["STEP_ORDER_VIOLATION", "CONSTRAINT_VIOLATION", "NOT_ALLOWED", "BLOCKED", "SKIPPED_STEP"]
    for pattern in patterns:
        count = 0
        task_count = 0
        for t in tasks:
            found = False
            for msg in t.get("messages", []):
                content = msg.get("content", "") or ""
                c = content.count(pattern)
                if c > 0:
                    count += c
                    found = True
            if found:
                task_count += 1
        if count > 0:
            print(f"  '{pattern}': {count} occurrences in {task_count} tasks")

    print()


def main():
    data = load_all()
    analysis1(data)
    analysis2(data)
    analysis3(data)
    analysis4(data)

if __name__ == "__main__":
    main()
