# Autoresearch workbench

TOML files in this directory are LLM-generated mutable search inputs and are
ignored by Git. Reuse one workbench manifest across block rotations; completed
`run.json` files retain the resolved axes, robustness radii, execution inputs,
and local replay inputs.

Start with a copy of a tracked grid from `../finalists/`. These two
directories share the same relative paths to the templates and evaluator.
