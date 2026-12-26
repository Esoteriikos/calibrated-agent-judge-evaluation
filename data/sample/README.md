# Sample runs

35 agent runs: 3 agents on 12 SWE-bench Verified issues, drawn with seed 0.

```
uv run judge-eval fetch --instances 12 --trim --out data/sample/runs.jsonl
```

- `runs.jsonl`: from [tarsur385/swebench-verified-trajectories](https://huggingface.co/datasets/tarsur385/swebench-verified-trajectories)
  (MIT licence) at revision `773748a7c122`. Long runs keep their first and last 12 steps, and
  long outputs are cut.
- `instances.jsonl`: issue text, reference patch and test names from
  [princeton-nlp/SWE-bench_Verified](https://huggingface.co/datasets/princeton-nlp/SWE-bench_Verified).
  The patches belong to the open-source projects named in each `repo` field.
