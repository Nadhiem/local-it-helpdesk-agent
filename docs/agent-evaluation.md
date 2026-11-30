# Agent evaluation

Run the local benchmark with:

```bash
python evaluate_agent.py
python evaluate_agent.py --output results/agent-report.json
```

The report measures exact status and escalation agreement with the hand-written cases, whether expected follow-up questions were asked, whether the agent used a required tool, and the average number of calls. It includes every response and tool trace for manual review.

This is a small regression set, not proof that the agent is safe or reliable. Local model versions can return different results. Review failed cases, add examples from approved workflows, and keep the benchmark fixed when comparing prompts or models. The evaluator does not simulate ticket submission or device changes because those tools are intentionally absent.
