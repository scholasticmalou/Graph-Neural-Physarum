# Neural Physarum bounded observations

Paired graph-relative objective change. Lower is better. The two splits are development evidence.

| Split | Density | Step | Comparison | Relative change | Paired CI95 | Graph wins |
|---|---|---:|---|---:|---:|---:|
| regression_48 | dense | 5 | Bounded R2 vs Legacy R2 | -0.092% | [-1.592%, +1.281%] | 16/24 |
| regression_48 | dense | 5 | Bounded R3 vs Legacy R3 | +0.395% | [-0.823%, +1.592%] | 9/24 |
| regression_48 | dense | 5 | Bounded R3 vs GenFP Fixed 1.5 | -25.885% | [-26.854%, -24.918%] | 24/24 |
| regression_48 | dense | 5 | Bounded R3 vs Dyn7 | -27.776% | [-29.873%, -25.624%] | 24/24 |
| regression_48 | dense | 5 | Bounded R3 vs Exchange V2.1 | -21.170% | [-24.868%, -17.464%] | 24/24 |
| regression_48 | dense | 5 | Pointwise GRU vs Bounded R3 | +1.025% | [-0.949%, +3.853%] | 2/24 |
| regression_48 | dense | 5 | Detached vs Bounded R3 | +1.847% | [+0.143%, +3.735%] | 3/24 |
| regression_48 | sparse | 5 | Bounded R2 vs Legacy R2 | -20.935% | [-42.321%, +0.773%] | 23/24 |
| regression_48 | sparse | 5 | Bounded R3 vs Legacy R3 | -0.443% | [-1.113%, +0.181%] | 22/24 |
| regression_48 | sparse | 5 | Bounded R3 vs GenFP Fixed 1.5 | -2.037% | [-2.692%, -1.481%] | 24/24 |
| regression_48 | sparse | 5 | Bounded R3 vs Dyn7 | -2.572% | [-3.379%, -1.885%] | 24/24 |
| regression_48 | sparse | 5 | Bounded R3 vs Exchange V2.1 | -2.394% | [-3.205%, -1.695%] | 24/24 |
| regression_48 | sparse | 5 | Pointwise GRU vs Bounded R3 | +1.214% | [+0.284%, +2.233%] | 0/24 |
| regression_48 | sparse | 5 | Detached vs Bounded R3 | +2.551% | [+0.518%, +5.453%] | 0/24 |
| regression_48 | dense | 10 | Bounded R2 vs Legacy R2 | +0.012% | [-0.501%, +0.507%] | 11/24 |
| regression_48 | dense | 10 | Bounded R3 vs Legacy R3 | -0.076% | [-0.488%, +0.335%] | 13/24 |
| regression_48 | dense | 10 | Pointwise GRU vs Bounded R3 | +0.320% | [-0.520%, +1.397%] | 6/24 |
| regression_48 | dense | 10 | Detached vs Bounded R3 | +1.072% | [+0.459%, +1.769%] | 5/24 |
| regression_48 | sparse | 10 | Bounded R2 vs Legacy R2 | -89.776% | [-97.471%, +1.456%] | 23/24 |
| regression_48 | sparse | 10 | Bounded R3 vs Legacy R3 | -0.152% | [-0.646%, +0.413%] | 17/24 |
| regression_48 | sparse | 10 | Pointwise GRU vs Bounded R3 | +0.041% | [-0.485%, +0.599%] | 11/24 |
| regression_48 | sparse | 10 | Detached vs Bounded R3 | +2.314% | [-0.602%, +5.819%] | 1/24 |
| regression_48 | dense | 15 | Bounded R2 vs Legacy R2 | -0.093% | [-0.566%, +0.328%] | 12/24 |
| regression_48 | dense | 15 | Bounded R3 vs Legacy R3 | -0.252% | [-0.578%, +0.087%] | 14/24 |
| regression_48 | dense | 15 | Bounded R3 vs GenFP Fixed 1.5 | -2.325% | [-3.000%, -1.707%] | 23/24 |
| regression_48 | dense | 15 | Bounded R3 vs Dyn7 | -1.371% | [-1.901%, -0.844%] | 20/24 |
| regression_48 | dense | 15 | Bounded R3 vs Exchange V2.1 | -1.341% | [-1.947%, -0.744%] | 20/24 |
| regression_48 | dense | 15 | Pointwise GRU vs Bounded R3 | +0.279% | [-0.355%, +0.990%] | 7/24 |
| regression_48 | dense | 15 | Detached vs Bounded R3 | +1.012% | [+0.477%, +1.659%] | 4/24 |
| regression_48 | sparse | 15 | Bounded R2 vs Legacy R2 | -95.199% | [-99.785%, +1.034%] | 23/24 |
| regression_48 | sparse | 15 | Bounded R3 vs Legacy R3 | +0.277% | [-0.462%, +1.170%] | 4/24 |
| regression_48 | sparse | 15 | Bounded R3 vs GenFP Fixed 1.5 | +0.906% | [-0.139%, +2.327%] | 0/24 |
| regression_48 | sparse | 15 | Bounded R3 vs Dyn7 | +1.011% | [-0.041%, +2.444%] | 0/24 |
| regression_48 | sparse | 15 | Bounded R3 vs Exchange V2.1 | +1.017% | [-0.006%, +2.418%] | 0/24 |
| regression_48 | sparse | 15 | Pointwise GRU vs Bounded R3 | -0.293% | [-1.339%, +0.674%] | 19/24 |
| regression_48 | sparse | 15 | Detached vs Bounded R3 | +2.163% | [-1.425%, +7.011%] | 0/24 |
| fresh_iid_48 | dense | 5 | Bounded R2 vs Legacy R2 | -0.339% | [-1.605%, +0.891%] | 17/24 |
| fresh_iid_48 | dense | 5 | Bounded R3 vs Legacy R3 | +0.494% | [-0.686%, +1.571%] | 8/24 |
| fresh_iid_48 | dense | 5 | Bounded R3 vs GenFP Fixed 1.5 | -26.722% | [-28.126%, -25.418%] | 24/24 |
| fresh_iid_48 | dense | 5 | Bounded R3 vs Dyn7 | -28.690% | [-30.589%, -26.687%] | 24/24 |
| fresh_iid_48 | dense | 5 | Bounded R3 vs Exchange V2.1 | -21.746% | [-25.361%, -17.965%] | 24/24 |
| fresh_iid_48 | dense | 5 | Pointwise GRU vs Bounded R3 | +0.908% | [-1.049%, +3.859%] | 3/24 |
| fresh_iid_48 | dense | 5 | Detached vs Bounded R3 | +2.606% | [+0.584%, +4.816%] | 3/24 |
| fresh_iid_48 | sparse | 5 | Bounded R2 vs Legacy R2 | -22.836% | [-46.208%, +1.638%] | 24/24 |
| fresh_iid_48 | sparse | 5 | Bounded R3 vs Legacy R3 | -0.605% | [-1.236%, +0.014%] | 24/24 |
| fresh_iid_48 | sparse | 5 | Bounded R3 vs GenFP Fixed 1.5 | -2.579% | [-3.295%, -1.951%] | 24/24 |
| fresh_iid_48 | sparse | 5 | Bounded R3 vs Dyn7 | -2.741% | [-3.490%, -2.095%] | 24/24 |
| fresh_iid_48 | sparse | 5 | Bounded R3 vs Exchange V2.1 | -2.429% | [-3.089%, -1.855%] | 24/24 |
| fresh_iid_48 | sparse | 5 | Pointwise GRU vs Bounded R3 | +1.499% | [+0.428%, +2.689%] | 0/24 |
| fresh_iid_48 | sparse | 5 | Detached vs Bounded R3 | +4.049% | [+0.733%, +8.768%] | 0/24 |
| fresh_iid_48 | dense | 10 | Bounded R2 vs Legacy R2 | -1.234% | [-4.661%, +0.353%] | 13/24 |
| fresh_iid_48 | dense | 10 | Bounded R3 vs Legacy R3 | +0.036% | [-0.326%, +0.362%] | 12/24 |
| fresh_iid_48 | dense | 10 | Pointwise GRU vs Bounded R3 | +0.298% | [-0.317%, +1.185%] | 7/24 |
| fresh_iid_48 | dense | 10 | Detached vs Bounded R3 | +1.351% | [+0.733%, +2.132%] | 4/24 |
| fresh_iid_48 | sparse | 10 | Bounded R2 vs Legacy R2 | -95.102% | [-98.417%, +3.456%] | 24/24 |
| fresh_iid_48 | sparse | 10 | Bounded R3 vs Legacy R3 | -0.446% | [-1.055%, +0.111%] | 21/24 |
| fresh_iid_48 | sparse | 10 | Pointwise GRU vs Bounded R3 | +0.257% | [-0.227%, +0.728%] | 5/24 |
| fresh_iid_48 | sparse | 10 | Detached vs Bounded R3 | +2.452% | [-0.780%, +6.682%] | 0/24 |
| fresh_iid_48 | dense | 15 | Bounded R2 vs Legacy R2 | -3.857% | [-11.771%, +0.306%] | 14/24 |
| fresh_iid_48 | dense | 15 | Bounded R3 vs Legacy R3 | +0.017% | [-0.263%, +0.306%] | 12/24 |
| fresh_iid_48 | dense | 15 | Bounded R3 vs GenFP Fixed 1.5 | -3.154% | [-4.372%, -2.112%] | 22/24 |
| fresh_iid_48 | dense | 15 | Bounded R3 vs Dyn7 | -1.619% | [-2.447%, -0.870%] | 19/24 |
| fresh_iid_48 | dense | 15 | Bounded R3 vs Exchange V2.1 | -1.780% | [-2.646%, -0.990%] | 20/24 |
| fresh_iid_48 | dense | 15 | Pointwise GRU vs Bounded R3 | +0.092% | [-0.279%, +0.530%] | 7/24 |
| fresh_iid_48 | dense | 15 | Detached vs Bounded R3 | +1.063% | [+0.538%, +1.724%] | 2/24 |
| fresh_iid_48 | sparse | 15 | Bounded R2 vs Legacy R2 | -99.592% | [-99.874%, +3.091%] | 24/24 |
| fresh_iid_48 | sparse | 15 | Bounded R3 vs Legacy R3 | +0.086% | [-0.778%, +0.904%] | 10/24 |
| fresh_iid_48 | sparse | 15 | Bounded R3 vs GenFP Fixed 1.5 | +1.262% | [+0.095%, +2.797%] | 1/24 |
| fresh_iid_48 | sparse | 15 | Bounded R3 vs Dyn7 | +1.320% | [+0.162%, +2.849%] | 1/24 |
| fresh_iid_48 | sparse | 15 | Bounded R3 vs Exchange V2.1 | +1.372% | [+0.214%, +2.912%] | 1/24 |
| fresh_iid_48 | sparse | 15 | Pointwise GRU vs Bounded R3 | -0.153% | [-0.851%, +0.472%] | 18/24 |
| fresh_iid_48 | sparse | 15 | Detached vs Bounded R3 | +2.226% | [-1.636%, +7.312%] | 1/24 |
