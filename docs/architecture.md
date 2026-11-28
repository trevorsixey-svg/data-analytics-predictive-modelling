# Architecture

```text
Synthetic data generator / CSV loader
                |
                v
        src/data.py
   schema and range validation
                |
       +--------+---------+
       |                  |
       v                  v
    src/eda.py        src/splitting.py
 EDA tables/plots     chronological partitions
                          |
               +----------+-----------+
               |                      |
               v                      v
        src/inference.py        src/modeling.py
    adjusted binomial GLM    ML pipelines + validation
               |                      |
               +----------+-----------+
                          |
                          v
                    src/visuals.py
             diagnostics and performance plots
                          |
                          v
                  outputs/ artefacts
                          |
                          v
                       app.py
                Streamlit dashboard
```

The statistical inference and predictive modelling workflows are intentionally separate. The inference model estimates adjusted associations with controls; the ML pipeline optimises predictive ranking and classification. Both use the same synthetic source dataset but have different objectives and interpretation rules.
