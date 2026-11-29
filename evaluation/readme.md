### Bonus A – LLM Evaluation

The LLM predictions were compared with 20 manually labelled comments provided by WEFRA LIFE.

The final evaluation achieved **100% topic accuracy, 100% sentiment accuracy, and 100% precision and recall for side-effect detection**. All three human-labelled potential side effects were correctly identified, with no false negatives.

#### Comment text mismatch

`CM001235` was the only comment whose text differed between the two sources.

| Source | Comment text |
| --- | --- |
| [`labelled_sample.csv`](labelled_sample.csv) | `Zu fettig und hilft kaum #empfehlung` |
| SQLite `comments` table | `Zu fettig &amp; hilft kaum #empfehlung &lt;3` |

The evaluation matched comments by `comment_id`. For `CM001235`, the prediction agreed with the human labels for topic (`effect`), sentiment (`negative`), and side-effect flag (`false`). The reported metrics were also 100% across the 19 comments with identical text. See the [row-by-row comparison](results/comparison.csv) and [evaluation metrics](results/evaluation_metrics.json).
