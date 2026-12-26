# Change log

## 0.1.0, unreleased

First version. Research software, not validated against a measured core temperature.

- `rivaltwin.estimate`: a Bayesian interval for a hidden peak, always shown with the result of five checks.
- `rivaltwin.gate`: the checks alone, for a twin of any kind.
- `rivaltwin.bench`: blind benchmark on 108 simulated cells. The Bayesian interval did better than the range of rival models.
- `rivaltwin.blind`: rehearsal of a real blind test. It exposed overconfident intervals, led to a correction that is now the default, and showed that the real test could not give a useful answer.
- `rivaltwin.twocool`: study of two different coolings.
- Animated figures drawn from program output by `tools.draw_figures`.
- Research screens for the public Warwick battery dataset, which never decode the measured core.
