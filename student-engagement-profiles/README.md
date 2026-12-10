# Participation Signals

> **Machine learning mini case · Unsupervised learning · Synthetic demonstration**

This project explores whether attendance, assignment submission, and learning-platform activity form useful participation patterns. It is a small analysis built around the lecture assignment. The generated records are fictional; no conclusion here describes an actual student or class.

## Finding at a glance

| | Result |
|---|---|
| Sample | 120 generated student records |
| Measures | Attendance, submitted assignments, platform sessions/week |
| Candidate methods | K-means and Ward hierarchical clustering |
| Selected grouping | K=3, based on the highest K-means silhouette score tested (0.640) |
| Hierarchical comparison | Also reaches 0.640 at K=3 |

### The three patterns in this example

| Profile, named after reviewing the averages | Records | Attendance | Submissions | Sessions/week |
|---|---:|---:|---:|---:|
| Consistently engaged | 42 | 92.0% | 88.8% | 9.8 |
| Irregular participation | 40 | 54.1% | 55.1% | 2.5 |
| Steady attendance, lower platform activity | 38 | 91.8% | 54.0% | 1.7 |

The numeric labels produced by the algorithm are arbitrary. These descriptions were added afterward from the averages; they are not K-means outputs.

## Analysis choices

The identifier is not used as a feature. Assessment average is also left out: the lecture lists it as optional, and this example focuses on participation rather than academic performance. Before clustering, the three selected measures are standardized so percentage values and session counts can contribute on comparable scales.

K-means is evaluated for K=2–6 using silhouette scores and inertia. Ward hierarchical clustering is compared over the same K values. The final profile summaries use K-means assignments. Five random seeds are compared with Adjusted Rand Index; identical partitions across those runs are a check on this generated example, not proof of general reliability.

## K-means procedure from the lecture

The lecture presents K-means as six steps. Here is how this project applies each one:

1. **Choose K.** Compare K=2–6 with silhouette scores and inspect the inertia curve; K=3 is selected for this generated dataset.
2. **Initialize.** Start K centroids. The implementation uses `random_state=42` and `n_init=20` to try multiple initializations reproducibly.
3. **Assign.** Assign each student record to its nearest centroid in standardized feature space.
4. **Update.** Recalculate each centroid as the mean of the records currently assigned to it.
5. **Repeat.** Continue assignment and centroid updates until the K-means stopping condition is reached. Scikit-learn performs these iterative operations.
6. **Inspect.** Review group sizes, original-unit averages, silhouette scores, and stability before giving profiles descriptive names.

The algorithm does not create the names “Consistently engaged” or “Irregular participation”; those names come from human inspection of the resulting summaries, as the assignment slide specifies.

| K | K-means silhouette | Hierarchical silhouette |
|---:|---:|---:|
| 2 | 0.595 | 0.600 |
| 3 | **0.640** | **0.640** |
| 4 | 0.568 | 0.568 |
| 5 | 0.488 | 0.488 |
| 6 | 0.484 | 0.493 |

## How this could inform support

With real, appropriately protected data, a pattern could prompt an instructor to offer a private check-in and ask what support would be useful. A cluster cannot reveal why a student participates as they do. Treat profiles as temporary summaries for exploration: do not label students permanently, judge ability, or make high-stakes decisions from cluster membership.

## Recreate the example

```text
student-engagement-profiles/
├── main.py                 analysis and chart generation
├── requirements.txt        Python packages
├── data/
│   ├── students.csv        generated input
│   └── clustered_students.csv
└── outputs/
    ├── method_comparison.csv
    ├── cluster_profiles.csv
    ├── stability_results.csv
    ├── elbow_method.png
    └── silhouette_scores.png
```

From this directory, run:

```bash
python -m pip install -r requirements.txt
python main.py
```

The first run creates `data/students.csv`; the analysis writes the remaining result files. To use a real class dataset, replace the generated input with an authorized CSV containing `student_id`, `attendance_rate`, `assignment_submission_rate`, and `platform_sessions_per_week`. Rates should be percentages from 0 to 100. Keep identifying information confidential.
