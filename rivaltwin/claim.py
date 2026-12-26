"""Marker carried by every predicted hidden-state range until the claim gate has passed."""

CHECKS = ("rival_models", "surface_limit", "new_programme", "beats_copy", "cooling_may_change")
UNCHECKED = {"status": "WITHHELD", "reason": "The claim gate has not been run", "needs": list(CHECKS)}

# Seen in the invented-data study: these passed the surface fit and the gate's surface checks.
CANNOT_DETECT = (
    "More internal structure than the models have, for example a core with several layers",
    "A surface sensor that reads low in proportion to the temperature rise",
    "Rivals that were left out, or supplied without being refitted to the earlier records",
)
