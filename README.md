# Daytime and Nighttime Pedestrian Detection

Can lighting augmentation help YOLOv8n detect more pedestrians at night while preserving daytime performance? This project compares standard fine-tuning with brightness, contrast, and gamma augmentation on BDD100K driving images.

Lighting augmentation raised **nighttime recall from 38.20% to 40.77%**. The gain was **2.57 percentage points** (95% paired bootstrap CI +0.83 to +4.22). The model missed 26 fewer nighttime pedestrians and produced 34 more false detections at the development-selected confidence thresholds. Daytime average precision changed little, while daytime precision fell by 3.21 points.

[View the notebook on GitHub](BDD100K_Pedestrian_Detection.ipynb) · [Run it in Google Colab](https://colab.research.google.com/github/mercedesrend/Computer-Vision-Evaluating-and-Improving-Pedestrian-Detection-Night-Day/blob/main/BDD100K_Pedestrian_Detection.ipynb)

## Held-out results

![Held-out day and night AP50 for pretrained, standard fine-tuned, and lighting-augmented YOLOv8n](results/figure_1_ap50.png)

*Each panel shows AP50 on 1,500 held-out images. Error bars show 95% image-bootstrap confidence intervals.*

| Condition | YOLOv8n setting | AP50 | AP50–95 | Precision | Recall |
| --- | --- | ---: | ---: | ---: | ---: |
| Day | COCO pretrained | 40.40% | 19.62% | 60.50% | 37.35% |
| Day | Standard fine-tuning | 49.27% | 22.84% | 65.95% | 44.73% |
| Day | Lighting augmentation | 49.55% | 22.81% | 62.74% | 46.39% |
| Night | COCO pretrained | 29.46% | 13.47% | 50.09% | 28.73% |
| Night | Standard fine-tuning | 45.19% | 20.13% | 66.38% | 38.20% |
| Night | Lighting augmentation | 45.63% | 20.66% | 64.23% | 40.77% |

Nighttime AP50 increased by 0.44 percentage points (95% CI −1.12 to +1.96). The confidence intervals reflect variation across held-out images for a single training seed. The study used no prespecified margin for declaring daytime performance preserved.

### Detection examples

![Daytime and nighttime frames with ground-truth pedestrians, missed pedestrians, and false detections](results/figure_2_error_examples.png)

*Green marks ground truth, red marks missed pedestrians, and purple marks false detections. In the daytime example, lighting augmentation resolved the standard model’s miss. Both models still missed the pedestrian in the nighttime example.*

| Condition | Missed pedestrians, standard → lighting | False detections, standard → lighting |
| --- | ---: | ---: |
| Day | 1,326 → 1,286 | 554 → 661 |
| Night | 626 → 600 | 196 → 230 |

[Held-out metrics and confidence intervals](results/heldout_metrics.csv) · [Paired augmentation differences](results/paired_augmentation_deltas.csv) · [Error counts](results/heldout_error_counts.csv)

### Development benchmark

On the separate development benchmark, pretrained YOLOv8n and Faster R-CNN achieved 30.91% and 30.94% nighttime AP50, respectively. On a Tesla T4 with 640 × 640 inputs and a batch size of eight, they averaged 8.65 and 62.54 ms per image.

## Experimental design

- **Data.** 10,000 training, 2,000 development, and 3,000 held-out images. Each split has equal numbers of day and night frames. Source video IDs are disjoint across splits. [BDD100K data mirror](https://huggingface.co/datasets/lance-format/BDD100K-enriched)
- **Training.** Both YOLOv8n runs use the same COCO starting weights, training images, 640-pixel resolution, and five-epoch budget. The lighting arm adds HSV value jitter (0.40), contrast jitter (±20%), and gamma jitter (0.80–1.20).
- **Evaluation.** AP50 measures average precision at an IoU threshold of 0.50. AP50–95 averages AP across ten IoU thresholds from 0.50 to 0.95. Precision and recall use one confidence threshold per model, selected on the development set and frozen for the held-out evaluation. The notebook computes paired 95% intervals from 1,000 image bootstrap resamples per condition.

## Reproduce the experiment

1. Open the notebook in Colab and select a GPU runtime.
2. Run the cells in order. The notebook installs the Python dependencies and downloads the images and annotations. The data download and both training runs can take a while.
3. Run the final export cell to download the metrics, figures, summary, and detection records. The recorded results are also visible in the notebook without rerunning training.
