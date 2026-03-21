# Parameter-Efficient Finetuning for Pretrained Foundation Models

## Orthogonal Finetuning of a Small Qwen Model for SST-2 Sentiment Classification

### Abstract
This project studies parameter-efficient finetuning with Orthogonal Finetuning (OFT) on a low-resource downstream task. Due to limited hardware resources, I selected a small pretrained language model, `Qwen/Qwen2.5-0.5B-Instruct`, and adapted it to SST-2 sentiment classification using prompt-based generation. Instead of full finetuning, OFT was applied only to the `q_proj` and `v_proj` linear modules. A report-oriented experiment was conducted with 600 training samples, 120 evaluation samples, and 120 test samples over 3 epochs. The OFT-adapted model improved the test accuracy from 87.5% to 94.17% and improved macro-F1 from 0.8746 to 0.9412 while training only 322,560 parameters out of 494,355,328 total parameters, which is 0.0653% of the full model. These results show that OFT can provide meaningful downstream improvements under strict compute constraints.

## 1. Introduction
Parameter-efficient finetuning (PEFT) aims to adapt large pretrained models to downstream tasks without updating all model parameters. This is especially important when GPU memory and training time are limited. Among PEFT methods, Orthogonal Finetuning (OFT) modifies pretrained weights through orthogonal transformations, preserving the general structure of the original model while introducing task-specific adaptation.

The assignment asks for OFT-based finetuning of a pretrained foundation model and a summary of experimental findings. Since I did not have access to large-scale GPU resources, I selected a small Qwen-family causal language model and a simple but informative downstream task: SST-2 sentiment classification. Although SST-2 is traditionally a classification task, I formulated it as prompt-based generation so that the causal language model only needed to generate one of two words: `positive` or `negative`.

This setup is attractive for a low-resource mini project for three reasons. First, the implementation is simple and stable. Second, the evaluation before and after finetuning is easy to compare quantitatively. Third, the resulting experiment naturally illustrates the tradeoff between parameter efficiency and task performance.

## 2. Method
### 2.1 Base model and downstream task
The base model used in this project is `Qwen/Qwen2.5-0.5B-Instruct`, a small instruction-tuned causal language model. The downstream task is SST-2 sentiment classification from the GLUE benchmark. Each input sentence was converted into a prompt asking the model to classify the sentiment and return exactly one word: `positive` or `negative`.

A typical prompt had the following format:

```text
Classify the sentiment of the following movie review.
Return exactly one word: positive or negative.

Review: <sentence>

Sentiment:
```

The model prediction was taken from the generated continuation, and the output was mapped back to one of the two labels.

### 2.2 OFT configuration
I used Hugging Face PEFT to apply OFT to the model. To keep the adaptation lightweight, I only targeted the `q_proj` and `v_proj` modules in the transformer blocks. The most important OFT hyperparameters were:

- `oft_block_size = 16`
- `r = 0` with block-size-based parameterization
- `module_dropout = 0.0`
- `bias = none`
- `coft = false`

This design keeps the trainable parameter count very small while still allowing the attention mechanism to be adapted to the classification task.

### 2.3 Training setup
To obtain a more stable training curve for the final report, I used a larger run than the earlier tiny smoke test. The exact setup was:

- Training samples: 600
- Evaluation samples: 120
- Test samples: 120
- Epochs: 3
- Per-device train batch size: 1
- Gradient accumulation steps: 8
- Learning rate: 8e-5
- Weight decay: 0.01
- Warmup ratio: 0.05
- Max sequence length: 256
- Max generation length: 3 tokens

The model was evaluated both before and after OFT finetuning on the same held-out test subset.

## 3. Parameter Efficiency
One of the main goals of PEFT is to reduce the number of trainable parameters. In this experiment, the parameter statistics were:

| Quantity | Value |
|---|---:|
| Total parameters | 494,355,328 |
| Trainable parameters | 322,560 |
| Trainable percentage | 0.0653% |
| Adapted modules | `q_proj`, `v_proj` |

These numbers show that only a tiny fraction of the original model parameters were updated. This is the main advantage of OFT in low-resource settings: the model can be adapted without the cost of full finetuning.

## 4. Experimental Results
### 4.1 Quantitative results
The final quantitative results are shown below.

| Metric | Base model | OFT finetuned | Improvement |
|---|---:|---:|---:|
| Test Accuracy | 0.8750 | 0.9417 | +0.0667 |
| Test Macro-F1 | 0.8746 | 0.9412 | +0.0666 |
| Unknown predictions | 0 | 0 | 0 |

In addition, the best evaluation performance during training reached:

- Eval Accuracy: 0.9333
- Eval Macro-F1: 0.9321

The result indicates that OFT provided a clear improvement over the base model, even though only a tiny fraction of the model parameters was updated.

### 4.2 Training dynamics
The longer report-oriented run produced a more stable curve than the earlier tiny experiment. The training history now contains 225 optimizer steps rather than only 50, and the loss steadily decreased toward the end of training. The last few recorded loss values remained very low, ending at 0.0024 in the final optimization step instead of showing the large final spike observed in the tiny run.

The average training loss at the end of epoch 3 was 0.1062. For visualization, I plotted both the raw step loss and a smoothed moving-average trend so that the report figure is easier to read without hiding the underlying optimization noise.

The full training curve is saved in:

- `outputs/qwen2_0_5b_oft_sst2_report/training_curve.png`

The before/after performance comparison figure is saved in:

- `outputs/qwen2_0_5b_oft_sst2_report/before_after_metrics.png`

If this report is exported from Markdown, the following figures can be inserted directly:

![Training Curve](../outputs/qwen2_0_5b_oft_sst2_report/training_curve.png)

![Before vs After Metrics](../outputs/qwen2_0_5b_oft_sst2_report/before_after_metrics.png)

## 5. Qualitative Analysis
Besides the quantitative gains, the saved prediction samples show that OFT improved label calibration on more subtle sentences. In the earlier smaller run, the base model sometimes misclassified positive reviews that contained dark or emotionally heavy wording. After OFT finetuning, several such cases were corrected.

Representative examples include:

1. “the film tunes into a grief that could lead a man across centuries .”
   Base model: `negative`
   OFT finetuned: `positive`
   Gold label: `positive`

2. “you 'll gasp appalled and laugh outraged and possibly , watching the spectacle of a promising young lad treading desperately in a nasty sea , shed an errant tear .”
   Base model: `negative`
   OFT finetuned: `positive`
   Gold label: `positive`

3. “fresnadillo 's dark and jolting images have a way of plying into your subconscious like the nightmare you had a week ago that wo n't go away .”
   Base model: `negative`
   OFT finetuned: `positive`
   Gold label: `positive`

These examples are interesting because they contain surface-level negative words, yet in the SST-2 annotation scheme they are positive movie reviews. OFT helped the model become better calibrated to the task-specific labeling convention.

## 6. Discussion
This project demonstrates that OFT is a practical PEFT method for low-resource adaptation of a small pretrained language model. Even with only 600 training samples, the method improved the test accuracy from 87.5% to 94.17% and improved macro-F1 from 0.8746 to 0.9412.

The result is meaningful for two reasons. First, the baseline model was already reasonably strong without task-specific training. Second, the improvement was achieved while updating only 0.0653% of the model parameters. This is exactly the setting in which PEFT methods are most useful.

Another useful finding is that the model always generated a valid label in the evaluation and test sets. The number of unknown predictions was zero before and after finetuning. This means the prompt design was effective and the generation-based evaluation protocol was reliable.

However, the experiment still has some limitations:

- The training set is still much smaller than the full SST-2 training split.
- The project compares OFT only with the base model, not with other PEFT methods such as LoRA.
- The downstream task is a simple classification benchmark rather than a more complex generation task.

With more resources, the next steps would be to train on a larger subset, compare OFT with LoRA, and test a slightly larger Qwen model.

## 7. Conclusion
In this mini project, I applied Orthogonal Finetuning to `Qwen/Qwen2.5-0.5B-Instruct` for SST-2 sentiment classification under a low-resource setting. The OFT-adapted model improved the test accuracy from 87.5% to 94.17% and improved macro-F1 from 0.8746 to 0.9412 while training only 322,560 parameters, or 0.0653% of the full model. The longer report-oriented run also produced a cleaner and more stable training curve, making the optimization trend easier to interpret. Overall, the experiment suggests that OFT is an effective and practical parameter-efficient finetuning method when full-model finetuning is too expensive.

## References
1. Hugging Face PEFT documentation, OFT conceptual guide: https://huggingface.co/docs/peft/main/en/conceptual_guides/oft
2. Hugging Face PEFT examples: https://github.com/huggingface/peft/tree/main/examples
3. GLUE benchmark, SST-2 task.
