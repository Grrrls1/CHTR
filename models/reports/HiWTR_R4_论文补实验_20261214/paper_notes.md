# 可用于论文的补充材料说明

The following wording separates exploratory results on previously evaluated images from validation-only studies. None of these analyses substitutes for a new independent confirmation set.

### V0 · Caption for a manually selected replacement

Qualitative comparison of initial and refined trajectories under three training conditions. C, B, and T denote CASIA-only training, BOOK-only training, and transfer from CASIA to BOOK. A denotes the initial cascade output. R4 jointly refines normal offsets and local stroke diameters at inference. Numbers indicate per-image ImageCharIoU. The CASIA example follows the median-gain rule. The BOOK example was selected from the original evaluation lists for visual inspection of stroke boundaries.

### P2 · Controlled refinement variables

On the 483 unique BOOK images in the original evaluation lists, R4 improved mean ImageCharIoU by 0.01737 over normal-only refinement with the same mask loss (95% paired bootstrap interval [0.01686, 0.01794]) and by 0.03203 over width-only refinement [0.03124, 0.03286]. Both comparisons favored joint refinement on all 483 images. With width fixed, including the predicted mask loss reduced mean ImageCharIoU by 0.00077 while improving ordered overlap. These are conditional effects on an exploratory subset. The comparison between R4 and R2 changes both the optimization variables and the mask term.

### P3 · Fixed centerline controls

With predicted coordinates, stroke boundaries, and point counts held fixed, retaining pointwise diameters yielded a mean ImageCharIoU of 0.8202. Using the validation-selected global diameter of 17 pixels yielded 0.6576. Assigning each stroke its predicted initial diameter yielded 0.5867. AIoU and LDTW were identical across these conditions. All results are image-weighted means on the original 483 unique BOOK images.

### P6 · Latency on BOOK validation images

We timed each budget independently in three runs on 100 validation images after 10 disjoint warm-up images. The mean end-to-end latency was 0.879 s for the unrefined transfer model and 1.607 s for 20 refinement steps. The frozen 20-step setting yielded the highest mean ImageCharIoU among the seven measured budgets (0.8699). Increasing the budget to 40 steps increased latency to 2.267 s and reduced mean ImageCharIoU to 0.8687. The official pretrained CalliRewrite coarse sequence module, without SAC or BOOK fine-tuning, took 1.488 s through native replay and trajectory conversion. Its mean ImageCharIoU was 0.8334 under the shared XYW renderer and 0.8370 under the native renderer. Reference scoring and file export were excluded from timing.

### Claims that remain open

P1 has no verified independent images. P5 has no completed human annotations. The sample inventory and annotation allocation figures are process documentation only. Do not replace pending confirmation or human agreement scores with these counts. The short-budget transfer comparison does not measure converged performance or real brush motion.

### P4 · Matched short-budget transfer comparison

Both stages were trained for 256 BOOK updates under matched initialization-independent schedules at each of six available training fractions and three seeds. Final-step validation ImageCharIoU favored transfer in all 18 paired comparisons on the same 32 validation images. At the 100% pool setting, the mean scores were 0.3141 from scratch and 0.6757 with transfer. Only 2,048 character instances and 8,192 single-stroke instances were consumed per run. Point generation reached the cap for 5,141 of 5,377 predicted strokes from scratch and 1,752 of 4,951 with transfer across the final-step evaluations. The evidence supports an early optimization advantage under limited updates. It does not establish a monotone sample-efficiency curve or a difference at convergence.
