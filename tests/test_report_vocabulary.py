"""The agent's report speaks the fault catalog's vocabulary, so the scorer can match them.

rca_agent must not import rca_faults (the agent never sees ground truth), so the two
define their categories and culprit fields separately; this test keeps them in step.
It checks names only - how values are compared is the scorer's job (step 5.2).
"""

from rca_agent.report import Category as ReportCategory
from rca_agent.report import Culprit as ReportCulprit
from rca_faults.catalog import Category as FaultCategory
from rca_faults.catalog import Culprit as FaultCulprit

# catalog culprit field -> report culprit field
CULPRIT_FIELDS = {
    "span": "span_name",
    "file": "file",
    "symbol": "symbol",
    "config_key": "config_key",
    "commit": "commit",
}


def test_every_fault_category_can_be_reported() -> None:
    assert {c.value for c in FaultCategory} <= {c.value for c in ReportCategory}
    assert {c.value for c in ReportCategory} - {c.value for c in FaultCategory} == {"other"}


def test_every_ground_truth_culprit_field_has_a_report_field() -> None:
    assert set(FaultCulprit.model_fields) == set(CULPRIT_FIELDS)
    assert set(CULPRIT_FIELDS.values()) <= set(ReportCulprit.model_fields)
