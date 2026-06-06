# Multi-Agent Search vs Machine Learning

A Python project that compares classic search algorithms with supervised Machine Learning agents inside a hostile multi-agent grid simulation.

The project answers a practical question:

> In the same dangerous environment, how do deterministic search agents compare against ML agents trained from previous simulation decisions?

This is not a standalone classifier demo. The models are used inside an interactive simulation where agents make step-by-step navigation decisions, share knowledge with teammates, collect treasures, avoid bombs and compete against another strategy family.

## Table Of Contents

- [Preview](#preview)
- [Project Purpose](#project-purpose)
- [Simulation Scenario](#simulation-scenario)
- [What Was Built](#what-was-built)
- [Architecture](#architecture)
- [Technologies And Libraries](#technologies-and-libraries)
- [Project Structure](#project-structure)
- [How The Simulation Works](#how-the-simulation-works)
- [Search Algorithms](#search-algorithms)
- [Machine Learning Approach](#machine-learning-approach)
- [ML Algorithms](#ml-algorithms)
- [Trained vs Untrained ML Agents](#trained-vs-untrained-ml-agents)
- [Dataset Strategy](#dataset-strategy)
- [How To Run](#how-to-run)
- [How To Test](#how-to-test)
- [Suggested Demo Parameters](#suggested-demo-parameters)
- [Portfolio Screenshots](#portfolio-screenshots)
- [Portfolio Pitch](#portfolio-pitch)
- [Known Limitations](#known-limitations)
- [Future Improvements](#future-improvements)

## Preview

### Simulation Dashboard

![Simulation dashboard](docs/images/01-simulation-dashboard.png)

### Benchmark Results

![Benchmark results](docs/images/03-benchmark-results.png)

## Project Purpose

The project was redesigned as a portfolio project to show more than a basic desktop simulation. It demonstrates:

- multi-agent simulation design;
- independent group knowledge;
- classic search baselines;
- supervised ML action prediction;
- scikit-learn training inside an applied workflow;
- benchmark reporting;
- a GUI suitable for demos and screenshots;
- a clean Python module structure;
- automated tests for core behavior.

The technical scope is intentionally honest: this version does **not** use Reinforcement Learning, Q-Learning, DQN or reward optimization. The ML agents learn through supervised learning from generated state/action examples.

## Simulation Scenario

The simulation uses a 10x10 grid with hidden cells. Two independent groups start from the same origin `(0, 0)` and explore the same generated map:

- **SEARCH group**: agents controlled by BFS, DFS and A*.
- **ML group**: agents controlled by KNN, Gaussian Naive Bayes and Decision Tree models.

Both groups receive the same environment seed, bomb density and treasure count. However, each group has its own shared knowledge map. SEARCH agents share discoveries only with SEARCH agents, and ML agents share discoveries only with ML agents.

The grid contains:

```text
? = unknown cell
L = free cell
B = bomb
T = treasure
D = disabled bomb
F = flag
```

There are two objective modes:

- **Mode A**: win by collecting more than half of the treasures.
- **Mode C**: win by finding the hidden flag.

When an agent finds a treasure, it gains one shield. If it later steps on a bomb with a shield, it survives and consumes the shield. Without a shield, it dies.

## What Was Built

- A PySide6 desktop interface for configuring and running simulations.
- A simulation engine with independent SEARCH and ML groups.
- BFS, DFS and A* search agents.
- KNN, Naive Bayes and Decision Tree ML agents.
- A scikit-learn training pipeline.
- A dataset generator that collects state/action examples from simulation episodes.
- A model manager that trains and stores one model per ML agent.
- A benchmark runner with group and algorithm summaries.
- Unit tests for environment rules, controller behavior, policies, ML features and model training.
- English code and English documentation.

## Architecture

```mermaid
flowchart LR
    UI["PySide6 GUI"] --> Controller["SimulationController"]
    CLI["Experiment Runner"] --> Controller

    Controller --> SearchGroup["SEARCH Group Knowledge"]
    Controller --> MLGroup["ML Group Knowledge"]

    SearchGroup --> BFS["BFS Agent"]
    SearchGroup --> DFS["DFS Agent"]
    SearchGroup --> ASTAR["A* Agent"]

    MLGroup --> KNNAgent["KNN Agent"]
    MLGroup --> NBAgent["Naive Bayes Agent"]
    MLGroup --> TreeAgent["Decision Tree Agent"]

    Pipeline["Training Pipeline"] --> DatasetGenerator["Dataset Generator"]
    DatasetGenerator --> TrainingData["State/Action Samples"]
    TrainingData --> Training["scikit-learn Training"]
    Training --> ModelManager["ModelManager"]
    ModelManager --> KNNAgent
    ModelManager --> NBAgent
    ModelManager --> TreeAgent
```

The application has two connected workflows:

- **Simulation workflow**: agents interact with the grid and update group knowledge.
- **Training workflow**: the pipeline generates examples, trains models and attaches them to ML agents.

```mermaid
sequenceDiagram
    participant User
    participant GUI as PySide6 GUI
    participant Pipeline
    participant Dataset as DatasetGenerator
    participant Trainer as scikit-learn
    participant Manager as ModelManager
    participant Sim as SimulationController

    User->>GUI: Enable Train ML and start Mode A
    GUI->>Pipeline: Run training pipeline
    Pipeline->>Dataset: Generate simulation samples
    Dataset-->>Pipeline: X feature matrix and y action labels
    Pipeline->>Trainer: Train KNN, NB and Tree models
    Trainer-->>Pipeline: Trained estimators and accuracy scores
    Pipeline->>Manager: Store one model per ML agent
    GUI->>Sim: Start simulation with ModelManager
    Sim->>Manager: Request action prediction
    Manager-->>Sim: Predicted action or fallback
```

## Technologies And Libraries

### Python

Used for the full application: simulation logic, agents, ML pipeline, tests and GUI integration.

### PySide6

Used for the desktop GUI. The interface makes the project easy to present because it shows both group maps, controls, live logs and benchmark results.

### NumPy

Used for grid representation and numeric feature vectors.

### pandas

Used to aggregate benchmark results into tabular summaries.

### scikit-learn

Used for supervised ML:

- `KNeighborsClassifier`
- `GaussianNB`
- `DecisionTreeClassifier`
- `StandardScaler`
- `train_test_split`
- `accuracy_score`

### SciPy

Used by the statistical comparison module for paired t-tests.

### Matplotlib

Used by the GUI to render benchmark charts.

## Project Structure

```text
.
|-- assets/
|   `-- tema.qss
|-- docs/
|   `-- images/
|       |-- 01-simulation-dashboard.png
|       `-- 03-benchmark-results.png
|-- src/
|   |-- algorithms/
|   |   |-- ml/
|   |   `-- search/
|   |-- app/
|   |   |-- widgets/
|   |   `-- workers/
|   |-- experiments/
|   |-- groups/
|   |-- ml/
|   |-- simulation/
|   `-- utils/
|-- tests/
|-- requirements.txt
`-- README.md
```

Important modules:

- `src/simulation/`: environment, agent state, controller, actions and shared knowledge.
- `src/algorithms/search/`: BFS, DFS and A* agents.
- `src/algorithms/ml/`: ML agent wrappers that use trained models when available.
- `src/ml/`: feature encoding, dataset generation, preprocessing, model creation and training.
- `src/experiments/`: benchmark execution, metrics and report generation.
- `src/app/`: PySide6 GUI, widgets and worker threads.
- `tests/`: automated tests for core behavior.

Generated benchmark reports are written to `results/`, which is ignored by `.gitignore`.

## How The Simulation Works

At every step, the simulation controller:

1. Selects living agents from each group.
2. Builds an `AgentState` with local neighbors, shield state, bomb ratio, explored ratio, position and mode.
3. Requests an action from the agent.
4. Applies the movement.
5. Reveals the real environment cell.
6. Updates the group knowledge map.
7. Updates treasures, shields, deaths, revisits and completion state.

The two groups are processed independently. This makes the comparison fair because they face the same generated map but do not leak discoveries to each other.

## Search Algorithms

### BFS Agent

BFS uses a queue to prioritize positions in breadth-first order. It tends to explore the map in expanding layers, which makes it stable and systematic.

In this project, BFS:

- tracks local candidate cells;
- prefers unvisited cells;
- moves toward queued targets;
- falls back to the baseline policy if no queued target is useful.

### DFS Agent

DFS uses a stack to prioritize deeper exploration paths. It can move aggressively into one region before backtracking.

In this project, DFS:

- tracks local candidate cells;
- uses last-in-first-out exploration;
- moves toward stack targets;
- falls back to the baseline policy when needed.

### A* Agent

A* uses a priority queue with Manhattan distance. It chooses targets based on known treasures, possible flag locations or unexplored cells.

In this project, A*:

- scores candidate moves with distance to target;
- penalizes known bombs;
- prefers unknown areas when no better objective is visible;
- falls back to the baseline policy when the frontier is exhausted.

## Machine Learning Approach

The ML part is supervised learning. It does not learn through rewards over time.

The training data has this format:

```text
state features -> action label
```

The dataset generator runs training simulations and records one sample every time an ML agent makes a decision.

Each feature vector has 9 values:

1. Cell above the agent.
2. Cell below the agent.
3. Cell to the left.
4. Cell to the right.
5. Whether the agent has a shield.
6. Bomb ratio.
7. Explored map ratio.
8. Normalized X position.
9. Normalized Y position.

Actions are encoded as:

```text
UP    -> 0
DOWN  -> 1
LEFT  -> 2
RIGHT -> 3
```

The ML workflow is:

```mermaid
flowchart TD
    A["Training simulations"] --> B["Collect AgentState + action"]
    B --> C["Build feature matrix X"]
    B --> D["Build label vector y"]
    C --> E["Train/test split"]
    D --> E
    E --> F["Train scikit-learn models"]
    F --> G["Measure test accuracy"]
    G --> H["Store models in ModelManager"]
    H --> I["ML agents predict actions during simulation"]
```

## ML Algorithms

### KNN

KNN stores the training examples during `fit`. During prediction, it compares the current state with stored examples and selects the action suggested by the nearest neighbors.

The project uses:

```python
KNeighborsClassifier(n_neighbors=5, weights="distance")
```

KNN also uses `StandardScaler`, because distance-based models are sensitive to feature scale.

### Gaussian Naive Bayes

Gaussian Naive Bayes estimates the probability of each action class based on the feature values. It is fast and simple, but assumes feature independence and Gaussian numeric distributions.

The project uses:

```python
GaussianNB()
```

This model is useful as a lightweight probabilistic baseline.

### Decision Tree

The Decision Tree learns rule-like splits from the training data. It can represent decisions such as:

```text
if right cell is safe and up cell is dangerous -> choose RIGHT
```

The project uses:

```python
DecisionTreeClassifier(
    max_depth=10,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
)
```

This model is easy to explain in a portfolio because it naturally maps to decision rules.

## Trained vs Untrained ML Agents

When **Train ML** is disabled, the ML agents still exist but no scikit-learn model is attached to them. They use the baseline fallback policy:

1. Prefer visible treasure.
2. Prefer visible flag.
3. Prefer known safe cells.
4. Avoid bombs when possible.
5. Explore unknown cells.

When **Train ML** is enabled:

1. The dataset generator collects examples from training simulations.
2. `ModelManager` trains KNN, NB and TREE models.
3. Each ML agent receives a model id.
4. The agent builds the same 9-feature vector during the live simulation.
5. The model predicts the next action.
6. If the predicted action is invalid, the agent falls back to the baseline policy.

The ML agents also use frontier assignment to reduce duplicated exploration. This makes the final behavior practical: model prediction is combined with exploration coordination.

## Dataset Strategy

No static dataset is committed to the repository.

The application generates training data in memory when **Train ML** is enabled. This keeps the repository small and avoids committing generated artifacts before the training setup is finalized.

A static dataset would be useful if the project needed:

- reproducible offline experiments;
- saved model training evidence;
- model comparison reports;
- a fixed benchmark dataset for future improvements.

If a static dataset is added later, it should be generated intentionally, documented and stored in a clear folder such as `data/processed/` or published separately as a release artifact.

## How To Run

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Activate it on WSL/Linux:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Run the GUI:

```bash
python -m src.app.main
```

Run the benchmark from the command line:

```bash
python -m src.experiments.runner --mode A --repetitions 30 --save
```

## How To Test

Run all tests:

```bash
python -B -m unittest discover -s tests
```

Expected result:

```text
Ran 18 tests
OK
```

Recommended checks before publishing:

```bash
python -B -m unittest discover -s tests
python -B -c "import src.pipeline; import src.simulation.simulation_controller; import src.experiments.runner"
```

The tests cover:

- environment generation and copy behavior;
- treasure, bomb and flag rules;
- shared group knowledge;
- baseline policy priorities;
- simulation controller snapshots and step progression;
- ML feature encoding;
- scikit-learn model creation and training;
- model manager prediction flow.

## Suggested Demo Parameters

Use the same seed when comparing untrained and trained ML:

```text
Mode: A
BFS: 1
DFS: 1
A*: 1
KNN: 1
NB: 1
Tree: 1
Bomb ratio: 0.60
Treasures: 10
Max steps: 400
Seed: 42
Random seed: off
```

Run once with **Train ML** disabled, then run again with **Train ML** enabled. Compare:

- winner;
- steps;
- treasures collected;
- alive agents;
- revisited cells;
- benchmark success rate.

## Portfolio Screenshots

Only two screenshots are needed for the portfolio version.

### 1. `01-simulation-dashboard.png`

Show the application during a simulation.

This screenshot should communicate that the project is an interactive multi-agent system:

- both SEARCH and ML grids;
- algorithm controls;
- seed and environment parameters;
- live group status;
- logs.

### 2. `03-benchmark-results.png`

Show the **Results** tab after running a benchmark.

This screenshot should communicate that the project has measurable evaluation:

- success rate chart;
- benchmark report;
- SEARCH vs ML comparison.

## Portfolio Pitch

This project demonstrates a complete applied AI workflow:

- design a simulation scenario;
- implement classic search baselines;
- generate supervised learning data;
- train ML models;
- use predictions inside agent behavior;
- benchmark the results;
- present everything through a GUI.

The value is not that ML always wins. The value is that the project makes the tradeoff visible: classic search is interpretable and reliable, while supervised ML can imitate useful behavior but may struggle with long-term sequential consequences because it is not reward-optimized.

## Known Limitations

- The ML models imitate generated examples instead of optimizing future reward.
- Model accuracy does not guarantee better simulation performance.
- Frontier assignment and fallback rules influence ML behavior.
- Results depend on seed, bomb density and treasure placement.
- The training data can reinforce the fallback policy that generated it.

## Future Improvements

- Add richer features, such as frontier distance and local risk score.
- Export benchmark charts automatically.
- Add optional static datasets for reproducible experiments.
- Add confusion matrices and model reports.
- Add a short demo video for the portfolio.
- Add a deeper experiment comparing pure ML prediction against ML plus frontier assignment.

## Status

- Code and documentation are in English.
- Q-Learning and DQN are intentionally out of scope.
- Generated academic folders were removed.
- The project is ready for GitHub publication and portfolio presentation.
