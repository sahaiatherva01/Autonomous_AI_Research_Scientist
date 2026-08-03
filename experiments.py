"""
The whole experiment loop: plan -> generate code -> run it -> evaluate ->
reflect -> maybe retry with revisions. All in one file since these steps are
tightly coupled (each one's output feeds the next) and splitting them into
separate files just meant a lot of imports for not much clarity gain.
"""
import asyncio
import json
import uuid
from pathlib import Path

from langgraph.graph import END, StateGraph
from pydantic import BaseModel

from config import get_logger
from llm import ask_llm, parse_json
from models import DatasetCandidate, EvaluationResult, ExperimentProtocol, ExperimentRunResult, Hypothesis, Reflection

logger = get_logger(__name__)

MAX_ITERATIONS = 3  # keep autonomous plan/code/run loops bounded - this burns LLM + compute fast otherwise


# --- 1. plan the experiment ---

PLANNER_PROMPT = """Given a hypothesis and a chosen dataset, produce a runnable experiment \
protocol. Respond with JSON: setup_steps (list), metrics (list), baseline_description (string), \
success_criteria (string), estimated_runtime_minutes (int)."""


async def plan_experiment(hypothesis: Hypothesis, dataset: DatasetCandidate) -> ExperimentProtocol:
    prompt = (f"Hypothesis: {hypothesis.statement}\nVariables: {hypothesis.independent_variables} -> "
              f"{hypothesis.dependent_variables}\nExpected: {hypothesis.expected_outcome}\n"
              f"Dataset: {dataset.name} ({dataset.source})")
    raw = await ask_llm(PLANNER_PROMPT, prompt, json_mode=True)
    data = parse_json(raw)
    return ExperimentProtocol(hypothesis_statement=hypothesis.statement, dataset_name=dataset.name, **data)


# --- 2. generate code for it ---

CODEGEN_PROMPT = """Write a single self-contained Python script implementing this experiment \
protocol. Use only well-known libraries (numpy, pandas, scikit-learn, torch, datasets, \
matplotlib), run standalone with no interactive input, and at the end write the metrics to a \
file named exactly "results.json" (e.g. json.dump({"accuracy": 0.87}, open("results.json", "w"))). \
No markdown fences - raw Python source only."""


async def generate_experiment_code(protocol: ExperimentProtocol) -> str:
    prompt = (f"Setup: {protocol.setup_steps}\nMetrics: {protocol.metrics}\n"
              f"Baseline: {protocol.baseline_description}\nDataset: {protocol.dataset_name}")
    raw = await ask_llm(CODEGEN_PROMPT, prompt)
    code = raw.strip()
    if code.startswith("```"):
        code = code.strip("`")
        if code.startswith("python"):
            code = code[len("python"):]
    return code.strip()


# --- 3. run it ---
# NOTE: plain subprocess + timeout, not a locked-down container. Fine for code
# you generated and can review; not safe for fully unreviewed autonomous execution.

RUNS_DIR = Path("experiments_runs")
DEFAULT_TIMEOUT = 600


async def execute_experiment(source_code: str, timeout_seconds: int = DEFAULT_TIMEOUT) -> ExperimentRunResult:
    run_id = str(uuid.uuid4())
    run_dir = RUNS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "script.py").write_text(source_code)

    proc = await asyncio.create_subprocess_exec(
        "python3", "script.py", cwd=str(run_dir),
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
    )

    timed_out = False
    try:
        out, err = await asyncio.wait_for(proc.communicate(), timeout=timeout_seconds)
    except asyncio.TimeoutError:
        proc.kill()
        await proc.communicate()
        out, err, timed_out = b"", b"execution timed out", True

    results_path = run_dir / "results.json"
    metrics = None
    if results_path.exists():
        try:
            metrics = json.loads(results_path.read_text())
        except json.JSONDecodeError:
            logger.warning("run %s: results.json wasn't valid json", run_id)

    return ExperimentRunResult(
        run_id=run_id, exit_code=proc.returncode if proc.returncode is not None else -1,
        stdout=out.decode(errors="replace")[-10000:], stderr=err.decode(errors="replace")[-10000:],
        metrics=metrics, timed_out=timed_out,
    )


# --- 4. evaluate the results ---

EVAL_PROMPT = """Judge whether this experiment's results support its hypothesis. Respond with \
JSON: supported (bool), summary (1-3 sentences), confidence (0.0-1.0)."""


async def evaluate_experiment(protocol: ExperimentProtocol, run: ExperimentRunResult) -> EvaluationResult:
    if run.timed_out or run.exit_code != 0 or run.metrics is None:
        return EvaluationResult(run_id=run.run_id, supported=False,
                                 summary=f"execution failed (exit_code={run.exit_code}, timed_out={run.timed_out})",
                                 confidence=1.0)

    prompt = f"Success criteria: {protocol.success_criteria}\nBaseline: {protocol.baseline_description}\nMetrics: {run.metrics}"
    raw = await ask_llm(EVAL_PROMPT, prompt, json_mode=True)
    return EvaluationResult(run_id=run.run_id, **parse_json(raw))


# --- 5. reflect on it ---

REFLECT_PROMPT = """Reflect on this experiment's outcome. Respond with JSON: diagnosis (why this \
outcome likely happened), revisions (1-3 short concrete changes to try next), should_retry (bool)."""


async def reflect(hypothesis: Hypothesis, protocol: ExperimentProtocol,
                   run: ExperimentRunResult, evaluation: EvaluationResult) -> Reflection:
    prompt = (f"Hypothesis: {hypothesis.statement}\nSuccess criteria: {protocol.success_criteria}\n"
              f"Metrics: {run.metrics}\nEvaluation: supported={evaluation.supported}, {evaluation.summary!r}\n"
              f"Stderr: {run.stderr[-1000:]}")
    raw = await ask_llm(REFLECT_PROMPT, prompt, json_mode=True)
    data = parse_json(raw)
    return Reflection(hypothesis_statement=hypothesis.statement, **data)


# --- 6. tie it all together in a bounded retry loop ---

class IterationRecord(BaseModel):
    iteration: int
    protocol: ExperimentProtocol
    run_result: ExperimentRunResult
    evaluation: EvaluationResult
    reflection: Reflection


async def _revise_protocol(hypothesis: Hypothesis, dataset: DatasetCandidate, revisions: list[str]) -> ExperimentProtocol:
    revised = hypothesis.model_copy(update={"rationale": hypothesis.rationale + "\nRevisions: " + "; ".join(revisions)})
    return await plan_experiment(revised, dataset)


async def _run_iteration(state: dict) -> dict:
    hypothesis, dataset = state["hypothesis"], state["dataset"]
    protocol = state.get("protocol") or await plan_experiment(hypothesis, dataset)

    code = await generate_experiment_code(protocol)
    run_result = await execute_experiment(code)
    evaluation = await evaluate_experiment(protocol, run_result)
    reflection = await reflect(hypothesis, protocol, run_result, evaluation)

    history = state.get("history", []) + [IterationRecord(
        iteration=state.get("iteration", 0) + 1, protocol=protocol,
        run_result=run_result, evaluation=evaluation, reflection=reflection,
    )]

    next_protocol = protocol
    if reflection.should_retry and len(history) < MAX_ITERATIONS:
        next_protocol = await _revise_protocol(hypothesis, dataset, reflection.revisions)

    return {**state, "iteration": state.get("iteration", 0) + 1, "history": history, "protocol": next_protocol}


def _should_continue(state: dict) -> str:
    last = state["history"][-1]
    if last.evaluation.supported or state["iteration"] >= MAX_ITERATIONS or not last.reflection.should_retry:
        return "stop"
    return "continue"


def _build_loop_graph():
    g = StateGraph(dict)
    g.add_node("run_iteration", _run_iteration)
    g.set_entry_point("run_iteration")
    g.add_conditional_edges("run_iteration", _should_continue, {"continue": "run_iteration", "stop": END})
    return g.compile()


async def run_self_improvement_loop(hypothesis: Hypothesis, dataset: DatasetCandidate) -> list[IterationRecord]:
    graph = _build_loop_graph()
    result = await graph.ainvoke({"hypothesis": hypothesis, "dataset": dataset})
    logger.info("self-improvement loop finished after %d iteration(s)", len(result["history"]))
    return result["history"]
