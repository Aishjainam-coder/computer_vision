# Part 2: Computer Vision - Reasoning-Based Questions

## Q1: Choosing the Right Approach
**Question:** You are tasked with identifying whether a product is missing its label on an assembly line. The products are visually similar except for the label.

**Answer:**

I would use **object detection** (with classification as a secondary approach) as the primary method. Detection allows me to precisely locate the label region on each product and determine if it's present or absent, which is essential for quality control. The detection model would learn to identify label boundaries (bounding boxes) rather than just whether a label exists, providing more actionable information for the assembly line. Since the products are visually similar and only differ in label presence, a lightweight detector like YOLOv8 or EfficientDet would be efficient for real-time deployment.

If detection performs poorly, my fallback strategy would be to use **image segmentation** to identify the exact label regions pixel-by-pixel, which could handle occlusions or unusual label placements better. If segmentation also underperforms, I'd fall back to a simpler **classification approach** (with or without label) as a last resort, though this loses spatial information about where the label should be. These cascading fallbacks ensure we can always flag questionable products for human inspection, which is critical for safety-critical quality control systems.

---

## Q2: Debugging a Poorly Performing Model
**Question:** You trained a model on 1000 images, but it performs poorly on new images from the factory.

**Answer:**

I would conduct three levels of systematic debugging:

First, **domain shift analysis**: Visually compare the training data against factory images for differences in lighting, camera angle, product orientation, background clutter, or image quality. Many real-world failures occur because training and deployment environments differ significantly. I'd also check if the model is overfitting by comparing training accuracy (likely high) versus validation accuracy (likely lower).

Second, **error categorization**: Generate predictions on both the test set and new factory images, then categorize failures into false positives, false negatives, and borderline cases. For example, if the model misses labels in certain lighting conditions, that suggests a lighting variation problem. I'd visualize these failure cases using Grad-CAM or attention maps to see what features the model focuses on.

Third, **data quality checks**: Verify that the 1000 training images are representative, well-balanced between classes, and correctly annotated. I'd also check the new factory images for format issues (image resolution, color space, compression artifacts) that might differ from training data. Once root causes are identified, the solution typically involves retraining with augmented data (simulating factory conditions), fine-tuning on a small labeled subset of factory images, or adjusting the model architecture to handle larger input variations.

---

## Q3: Accuracy vs Real Risk
**Question:** Your model has 98% accuracy but still misses 1 out of 10 defective products.

**Answer:**

No, **accuracy is not the appropriate metric here**—we need **recall** (sensitivity) instead. In safety-critical applications like defect detection, missing even one defective product can lead to serious consequences (worker injury, product liability, recalls). Accuracy alone is misleading because if only 1% of products are actually defective, a naive model that classifies everything as "non-defective" would achieve 99% accuracy while catching zero real defects.

The real issue is that our recall is only 90% (detecting 9 out of 10 defects). I would prioritize **recall over precision** in this case—it's better to flag more products for manual inspection (false positives) than to miss defects (false negatives). Specifically, I'd look at the **confusion matrix** to understand the distribution of false positives and false negatives, then adjust the decision threshold to increase recall (accept more false positives if needed). Additionally, I'd calculate **F1-score** or use a **precision-recall curve** to find the optimal threshold, and may report metrics specific to defective products: "catches 95% of all defects" rather than overall accuracy.

For deployment, I'd also implement a **human-in-the-loop system** where borderline cases are flagged for human review, accepting the operational cost of manual inspection to ensure safety.

---

## Q4: Annotation Edge Cases
**Question:** You're labeling data, but many images contain blurry or partially visible objects.

**Answer:**

**These should generally be kept in the dataset**, with important caveats. Real-world deployment will inevitably encounter blurry images (motion blur, focus issues) and partial occlusions (hands at frame edges, overlapped objects), so training on these edge cases makes the model more robust to production conditions. Removing them creates a "clean data bias" where the model over-fits to ideal conditions and fails when deployed. Including them teaches the model to either detect objects even when partially visible or to confidently reject low-quality detections.

However, I'd make three key trade-offs: First, **carefully label edge cases**—clearly mark them as "low confidence" or "partial" so the model learns uncertainty around them. Second, **use weighted loss functions** during training to down-weight difficult examples slightly so they don't dominate learning but still contribute experience. Third, **set confidence thresholds appropriately**: if the model trained on blurry data, I'd lower the confidence threshold during inference to catch more potential detections, accepting more false positives that get filtered by downstream validation. 

Lastly, I'd segregate extreme cases: if an object is completely unrecognizable or only 10% visible, it might be filtered out, but 50%+ visible objects should definitely be included. The key principle is **matching train-test distribution**—if the deployment environment will have blurry images, the training set must reflect that reality.

---

## Summary of Key Insights

| Question | Key Takeaway |
|----------|--------------|
| **Q1** | Choose detection for localization; fall back to segmentation or classification |
| **Q2** | Debug systematically: domain shift → error patterns → data quality |
| **Q3** | Use recall and confusion matrix; prioritize catching defects over accuracy |
| **Q4** | Keep edge cases with proper labeling and threshold tuning |

All four scenarios highlight the fundamental principle: **practical ML requires understanding the cost of different failure modes and optimizing for real-world deployment**, not just validation metrics.

---

**Last Updated:** February 15, 2026
**Format:** Markdown (Part 2 of 2)
