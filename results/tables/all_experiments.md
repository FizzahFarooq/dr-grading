# All experiments (validation)

Validation set (n = 548). val_qwk: default cuts (regression) or argmax (classification), recomputed from preds_val.csv. val_qwk_tuned_cuts_crossfit: thresholds tuned on one half of val, scored on the other half.

| run | experiment | baseline_run | model | task | strategy | lr_schedule | dropout | val_qwk | val_qwk_tuned_cuts_crossfit | val_accuracy | val_macro_f1 | referable_auc | referable_sens | referable_spec | params_M | train_min | epochs_run | best_epoch |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| e1_scratch_cnn | E1 | None | scratch_cnn | regression | full | cosine | 0.3 | 0.8626 | 0.8584 | 0.7007 | 0.5225 | 0.9739 | 0.8987 | 0.919 | 1.17 | 6.6 | 10 | 10 |
| e2_densenet121 | E2 | None | densenet121 | regression | full | cosine | 0.3 | 0.9047 | 0.9015 | 0.7737 | 0.6028 | 0.9798 | 0.9295 | 0.9315 | 6.95 | 6.3 | 10 | 10 |
| e2_efficientnet_b3 | E2 | None | efficientnet_b3 | regression | full | cosine | 0.3 | 0.917 | 0.9142 | 0.8358 | 0.6913 | 0.9802 | 0.9207 | 0.9595 | 10.7 | 6.9 | 10 | 8 |
| e2_resnet50 | E2 | None | resnet50 | regression | full | cosine | 0.3 | 0.8773 | 0.8741 | 0.7226 | 0.5407 | 0.9764 | 0.9075 | 0.9439 | 23.51 | 3.9 | 7 | 4 |
| e3_frozen | E3 | e2_efficientnet_b3 | efficientnet_b3 | regression | frozen | cosine | 0.3 | 0.8313 | 0.8273 | 0.6898 | 0.4799 | 0.9669 | 0.8326 | 0.9408 | 10.7 | 3.6 | 9 | 6 |
| e3_gradual | E3 | e2_efficientnet_b3 | efficientnet_b3 | regression | gradual | cosine | 0.3 | 0.9043 | 0.9043 | 0.7682 | 0.6213 | 0.9796 | 0.9515 | 0.9346 | 10.7 | 5.5 | 10 | 7 |
| e4_classification | E4 | e2_efficientnet_b3 | efficientnet_b3 | classification | full | cosine | 0.3 | 0.9081 | nan | 0.8431 | 0.7014 | 0.9828 | 0.9604 | 0.9377 | 10.7 | 7.7 | 8 | 5 |
| e5_constant_lr | E5 | e2_efficientnet_b3 | efficientnet_b3 | regression | full | constant | 0.3 | 0.9064 | 0.9059 | 0.8047 | 0.6082 | 0.9783 | 0.9383 | 0.9408 | 10.7 | 6.4 | 9 | 6 |
| e5_dropout0 | E5 | e2_efficientnet_b3 | efficientnet_b3 | regression | full | cosine | 0.0 | 0.9062 | 0.9067 | 0.7646 | 0.6154 | 0.9796 | 0.9559 | 0.9283 | 10.7 | 6.4 | 9 | 6 |
