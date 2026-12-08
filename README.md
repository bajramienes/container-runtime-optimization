# Container Runtime Optimization


> **A framework for comparative evaluation of deep reinforcement learning-based runtime optimization in containerized systems**


## Experimental framework

Four prestarted Docker workers on one physical host, each limited to 0.5 CPU and 256 MiB. Allocation selects active routing destinations, not container creation or termination. Synthetic CPU-intensive, I/O-intensive and mixed jobs execute real HTTP payloads (1, 3 and 5 decimal MB), hashing, compression and buffered file operations. One job can be in flight per worker. The queue drains before the next batch.

Four adapted learning controllers (Hydra-inspired, TD-MPC2-inspired, CoSTAR and DreamerV3-inspired) are compared with eight non-learning baselines (HPA-inspired, predictive, threshold, random and Fixed-1 through Fixed-4). These are lightweight adaptations, not canonical algorithm implementations. CoSTAR is a study-specific actor-critic with a training-only allocation-change penalty. TD-MPC2 uses one-step reward/Q scoring; DreamerV3 uses recurrent actor-critic learning. The predictive baseline uses EWMA demand, calibrated capacity and a one-second target duration. HPA is not native Kubernetes HPA.

Four separate scheduling configurations combine FIFO or estimated SJF with Round Robin or cumulative-payload-based Least-Loaded selection. SJF uses a size/type proxy, not actual future service times.

| Experiment | Decisions |
|---|---:|
| Training | 48,000 |
| Orchestration testing | 192,000 |
| Scheduling testing | 24,000 |
| Total | 264,000 |

Three workload phases, five seeds (5, 25, 55, 125, 250), 240 completed controller/phase/seed blocks. Scaling calibration uses 60 additional trials.

