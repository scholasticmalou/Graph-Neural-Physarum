# Neural Physarum v2 linear MVP

Lower objective is better. Latency includes terminal task scoring and reflects GPU sharing.
Historical T10 cells are omitted because the frozen archive has no T10 evaluations.

| Split | Method | T5 | T10 | T15 | T15 primary solves | T15 matrix RHS / graph | T15 median ms |
|---|---|---:|---:|---:|---:|---:|---:|
| regression_48 | NP-State | 0.53337938 | 0.36676741 | 0.34893411 | 16.0 | 499.5 | 131.78 |
| regression_48 | NP-Perturb | 0.36253336 | 4.9102735 | 53.150226 | 16.0 | 1031.3 | 325.46 |
| regression_48 | NP-GNN-GRU | 0.30269533 | 0.30087377 | 0.30071944 | 16.0 | 1031.3 | 387.27 |
| regression_48 | Physarum-MN | 0.32905 | 0.32128599 | 0.37099094 | 16.0 | 499.5 | 149.03 |
| regression_48 | Physarum-Perturb-MN | 0.3207797 | 0.30575829 | 0.30194554 | 16.0 | 1031.3 | 252.85 |
| regression_48 | GenFP Unit | 0.31426342 |  | 0.30048974 | archived | archived | archived |
| regression_48 | GenFP Fixed 1.5 | 0.31242379 |  | 0.29991467 | archived | archived | archived |
| regression_48 | Dyn7 | 0.31396029 |  | 0.29955043 | archived | archived | archived |
| regression_48 | Exchange V2.1 | 0.31129783 |  | 0.29954005 | archived | archived | archived |
| fresh_iid_48 | NP-State | 0.28290646 | 0.31393412 | 0.28648533 | 16.0 | 500.0 | 131.61 |
| fresh_iid_48 | NP-Perturb | 0.29685347 | 5.4898568 | 58.766278 | 16.0 | 1039.3 | 322.34 |
| fresh_iid_48 | NP-GNN-GRU | 0.23496213 | 0.23340671 | 0.2333644 | 16.0 | 1039.3 | 383.42 |
| fresh_iid_48 | Physarum-MN | 0.26139549 | 0.2564637 | 0.32776517 | 16.0 | 500.0 | 148.61 |
| fresh_iid_48 | Physarum-Perturb-MN | 0.25328932 | 0.23821461 | 0.23412531 | 16.0 | 1039.3 | 257.71 |
| fresh_iid_48 | GenFP Unit | 0.24651975 |  | 0.23274082 | archived | archived | archived |
| fresh_iid_48 | GenFP Fixed 1.5 | 0.24539948 |  | 0.2321824 | archived | archived | archived |
| fresh_iid_48 | Dyn7 | 0.24629024 |  | 0.23177974 | archived | archived | archived |
| fresh_iid_48 | Exchange V2.1 | 0.2432632 |  | 0.23172504 | archived | archived | archived |

NP-Perturb T15 tail: regression mean/median/p90/max = 53.15/0.07318/3.231/1158; fresh_iid mean/median/p90/max = 58.77/0.1164/24.38/1518.

| Split | Method | T15 median | T15 p90 | T15 max |
|---|---|---:|---:|---:|
| regression_48 | NP-State | 0.097917012 | 0.86652255 | 4.020876 |
| regression_48 | NP-Perturb | 0.073183424 | 3.2314766 | 1158.345 |
| regression_48 | NP-GNN-GRU | 0.073354272 | 0.85723914 | 3.246548 |
| regression_48 | Physarum-MN | 0.14376351 | 0.95147792 | 3.7099594 |
| regression_48 | Physarum-Perturb-MN | 0.079063231 | 0.73029926 | 3.2089958 |
| regression_48 | GenFP Unit | 0.076734953 | 0.73027172 | 3.2082821 |
| regression_48 | GenFP Fixed 1.5 | 0.074768088 | 0.72946372 | 3.2085087 |
| regression_48 | Dyn7 | 0.074853311 | 0.85993831 | 3.2087051 |
| regression_48 | Exchange V2.1 | 0.074262568 | 0.8592194 | 3.2085237 |
| fresh_iid_48 | NP-State | 0.10441425 | 0.72569714 | 1.7403253 |
| fresh_iid_48 | NP-Perturb | 0.1163916 | 24.383275 | 1517.6396 |
| fresh_iid_48 | NP-GNN-GRU | 0.089525654 | 0.5679455 | 1.3197342 |
| fresh_iid_48 | Physarum-MN | 0.10908229 | 0.81070904 | 1.6864091 |
| fresh_iid_48 | Physarum-Perturb-MN | 0.092215092 | 0.5323114 | 1.3142892 |
| fresh_iid_48 | GenFP Unit | 0.08964206 | 0.53144049 | 1.3128341 |
| fresh_iid_48 | GenFP Fixed 1.5 | 0.088822845 | 0.531513 | 1.3131046 |
| fresh_iid_48 | Dyn7 | 0.08940018 | 0.56811494 | 1.3129098 |
| fresh_iid_48 | Exchange V2.1 | 0.089481666 | 0.56805604 | 1.312844 |

| Split | T15 comparison | Mean graph change | Paired CI95 | Graph wins |
|---|---|---:|---:|---:|
| regression_48 | Physarum-Perturb-MN vs Physarum-MN | -18.230% | [-20.837%, -15.453%] | 48/48 |
| regression_48 | NP-State vs Physarum-MN | -4.201% | [-8.631%, +1.727%] | 32/48 |
| regression_48 | NP-Perturb vs NP-State | +11951.238% | [-16.071%, +37251.342%] | 25/48 |
| regression_48 | NP-GNN-GRU vs NP-Perturb | -47.791% | [-50.074%, -0.475%] | 41/48 |
| regression_48 | NP-State vs Physarum-Perturb-MN | +18.041% | [+13.229%, +24.509%] | 0/48 |
| regression_48 | NP-State vs GenFP Unit | +21.020% | [+16.233%, +27.568%] | 0/48 |
| regression_48 | NP-State vs GenFP Fixed 1.5 | +22.130% | [+17.319%, +28.662%] | 0/48 |
| regression_48 | NP-State vs Dyn7 | +22.807% | [+18.034%, +29.298%] | 0/48 |
| regression_48 | NP-State vs Exchange V2.1 | +22.824% | [+18.024%, +29.412%] | 0/48 |
| regression_48 | NP-Perturb vs Physarum-Perturb-MN | +14199.844% | [-3.588%, +44374.994%] | 25/48 |
| regression_48 | NP-Perturb vs GenFP Unit | +14243.075% | [-1.207%, +44461.729%] | 23/48 |
| regression_48 | NP-Perturb vs GenFP Fixed 1.5 | +14269.875% | [-0.343%, +44517.278%] | 20/48 |
| regression_48 | NP-Perturb vs Dyn7 | +14285.806% | [+0.224%, +44598.819%] | 16/48 |
| regression_48 | NP-Perturb vs Exchange V2.1 | +14287.298% | [+0.245%, +44590.359%] | 16/48 |
| regression_48 | NP-GNN-GRU vs Physarum-Perturb-MN | -3.909% | [-4.612%, -3.225%] | 29/48 |
| regression_48 | NP-GNN-GRU vs GenFP Unit | -1.583% | [-2.125%, -1.027%] | 26/48 |
| regression_48 | NP-GNN-GRU vs GenFP Fixed 1.5 | -0.724% | [-1.221%, -0.216%] | 23/48 |
| regression_48 | NP-GNN-GRU vs Dyn7 | -0.193% | [-0.664%, +0.280%] | 19/48 |
| regression_48 | NP-GNN-GRU vs Exchange V2.1 | -0.175% | [-0.641%, +0.279%] | 18/48 |
| fresh_iid_48 | Physarum-Perturb-MN vs Physarum-MN | -22.058% | [-26.700%, -17.790%] | 48/48 |
| fresh_iid_48 | NP-State vs Physarum-MN | -6.439% | [-11.091%, -0.030%] | 36/48 |
| fresh_iid_48 | NP-Perturb vs NP-State | +14490.018% | [-19.851%, +44445.649%] | 23/48 |
| fresh_iid_48 | NP-GNN-GRU vs NP-Perturb | -51.943% | [-55.906%, -0.402%] | 41/48 |
| fresh_iid_48 | NP-State vs Physarum-Perturb-MN | +25.631% | [+16.473%, +37.334%] | 0/48 |
| fresh_iid_48 | NP-State vs GenFP Unit | +28.854% | [+19.640%, +40.637%] | 0/48 |
| fresh_iid_48 | NP-State vs GenFP Fixed 1.5 | +29.733% | [+20.448%, +41.621%] | 0/48 |
| fresh_iid_48 | NP-State vs Dyn7 | +30.765% | [+21.523%, +42.599%] | 0/48 |
| fresh_iid_48 | NP-State vs Exchange V2.1 | +30.684% | [+21.485%, +42.480%] | 0/48 |
| fresh_iid_48 | NP-Perturb vs Physarum-Perturb-MN | +20254.956% | [-3.883%, +63046.920%] | 23/48 |
| fresh_iid_48 | NP-Perturb vs GenFP Unit | +20344.228% | [-1.423%, +63362.118%] | 22/48 |
| fresh_iid_48 | NP-Perturb vs GenFP Fixed 1.5 | +20390.100% | [-0.769%, +63488.308%] | 19/48 |
| fresh_iid_48 | NP-Perturb vs Dyn7 | +20405.675% | [+0.099%, +63517.601%] | 15/48 |
| fresh_iid_48 | NP-Perturb vs Exchange V2.1 | +20416.226% | [+0.057%, +63596.198%] | 17/48 |
| fresh_iid_48 | NP-GNN-GRU vs Physarum-Perturb-MN | -4.079% | [-4.951%, -3.230%] | 30/48 |
| fresh_iid_48 | NP-GNN-GRU vs GenFP Unit | -1.655% | [-2.400%, -0.931%] | 27/48 |
| fresh_iid_48 | NP-GNN-GRU vs GenFP Fixed 1.5 | -0.996% | [-1.786%, -0.231%] | 24/48 |
| fresh_iid_48 | NP-GNN-GRU vs Dyn7 | -0.200% | [-0.800%, +0.433%] | 20/48 |
| fresh_iid_48 | NP-GNN-GRU vs Exchange V2.1 | -0.256% | [-0.810%, +0.328%] | 21/48 |

Confidence intervals resample base graphs within size strata and seeds, preserving paired dense/sparse graph views.
Per-seed checkpoint epochs and solve accounting are in the companion JSON.
