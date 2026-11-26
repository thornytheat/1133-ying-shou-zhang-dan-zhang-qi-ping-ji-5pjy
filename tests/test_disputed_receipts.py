from datetime import date
from pathlib import Path
import pytest
from invoicecover.aging_features import service as aging
from invoicecover.aging_features.contracts import Vintage
from invoicecover.credit_terms.contracts import (
    Decision,
    ReviewPolicy,
    Scenario,
    Term,
)
from invoicecover.credit_terms.disputes import adjudicate, combinations, evaluate
from invoicecover.credit_terms.engine import dispatch
from invoicecover.invoice_cutoff import service as invoice
from invoicecover.invoice_cutoff.contracts import Bill
from invoicecover.pipeline import AS_OF, SPLIT
from invoicecover.repayment_clock import service as payments
from invoicecover.repayment_clock.contracts import (
    CashDisposition,
    CashTransfer,
    Dispute,
)
from invoicecover.repayment_clock.engine import classify_transfers, project, reconcile
from invoicecover.term_scorecard import service as model
from invoicecover.term_scorecard.contracts import DebtorScore

DATA = Path(__file__).resolve().parents[1] / "sample_data"
CUTOFF = date(2026, 9, 1)


def bill(number="INV-1", debtor="甲", cents=4000):
    return Bill(
        number,
        debtor,
        "园区",
        date(2026, 8, 1),
        date(2026, 8, 22),
        date(2026, 8, 2),
        1,
        cents,
    )


def cash_row(receipt, invoice, amount="10.00", happened="2026-08-20", recorded="2026-08-20"):
    return {
        "receipt": receipt,
        "invoice": invoice,
        "happened": happened,
        "recorded": recorded,
        "amount_cny": amount,
    }


def sample_verdicts(limit=64):
    invoices = invoice.from_csv(DATA / "september_open_invoices.csv", cutoff=AS_OF)
    ledger = payments.from_csv(DATA / "clearing_house_receipts.csv", invoices)
    accounts = aging.aggregate(invoices.bills, ledger.statements, AS_OF)
    history = aging.training_periods(DATA / "matured_month_end_snapshots.csv", AS_OF)
    risk_model = model.fit(history, SPLIT)
    scores = model.evaluate_book(risk_model, accounts)
    verdicts = evaluate(
        invoices.bills,
        ledger,
        accounts,
        scores,
        risk_model.card,
        ReviewPolicy(6),
        AS_OF,
        limit=limit,
    )
    return ledger, verdicts


def test_classify_keeps_late_rows_out_of_disputes():
    rows = [
        cash_row("RC-9", "INV-1"),
        cash_row("RC-9", "INV-2", recorded="2026-09-05"),
    ]
    usable, withheld, found = classify_transfers(rows, CUTOFF)
    assert [row.invoice for row in usable] == ["INV-1"]
    assert found == ()
    assert [row.flag for row in withheld] == [CashDisposition.LATE_POST]


def test_classify_collects_each_candidate_destination():
    rows = [
        cash_row("RC-9", "INV-1"),
        cash_row("RC-9", "INV-2", amount="12.00"),
        cash_row("RC-9", "INV-2", amount="12.00"),
    ]
    usable, withheld, found = classify_transfers(rows, CUTOFF)
    assert usable == []
    assert len(found) == 1
    assert [transfer.invoice for transfer in found[0].transfers] == ["INV-1", "INV-2"]
    assert withheld[0].flag == CashDisposition.AMBIGUOUS


def test_project_simulates_without_touching_actual_book():
    rows = [cash_row("RC-9", "INV-1", "40.00"), cash_row("RC-9", "INV-2", "40.00")]
    ledger = reconcile([bill("INV-1", "甲"), bill("INV-2", "乙")], rows, CUTOFF)
    assert ledger.received == 0
    chosen = ledger.disputes[0].transfers[0]
    projection = project([bill("INV-1", "甲"), bill("INV-2", "乙")], ledger, (chosen,))
    assert projection.statements[0].outstanding == 0
    assert ledger.received == 0
    assert ledger.statements[0].outstanding == 4000


def test_combinations_pick_one_destination_per_dispute():
    first = Dispute(
        "RC-1",
        (
            CashTransfer("RC-1", "A", date(2026, 8, 1), date(2026, 8, 1), 100),
            CashTransfer("RC-1", "B", date(2026, 8, 1), date(2026, 8, 1), 100),
        ),
    )
    second = Dispute(
        "RC-2",
        (
            CashTransfer("RC-2", "C", date(2026, 8, 1), date(2026, 8, 1), 100),
            CashTransfer("RC-2", "D", date(2026, 8, 1), date(2026, 8, 1), 100),
        ),
    )
    combos = combinations((first, second))
    assert len(combos) == 4
    assert {tuple(transfer.invoice for transfer in combo) for combo in combos} == {
        ("A", "C"),
        ("A", "D"),
        ("B", "C"),
        ("B", "D"),
    }


def base_decision():
    return Decision("甲", Term.WAIT, "高逾期概率", 0.9, 100, 200, 0.9, None)


def scenario(term, reason, probability, invoice="INV-1"):
    return Scenario((("RC-9", invoice),), term, reason, probability)


def test_consensus_scenarios_adopt_common_disposition():
    verdict = adjudicate(
        "甲",
        (
            scenario(Term.STANDARD, "暂不变更", 0.1),
            scenario(Term.STANDARD, "余额已结清", 0.2, "INV-2"),
        ),
        base_decision(),
    )
    assert verdict.automatic
    assert verdict.decision.term == Term.STANDARD
    assert verdict.decision.reason == "争议回单各去向处置一致"
    assert verdict.decision.risk == 0.2


def test_out_of_range_scenario_forces_review_even_when_others_agree():
    verdict = adjudicate(
        "甲",
        (
            scenario(Term.STANDARD, "暂不变更", 0.1),
            scenario(Term.WAIT, "超出历史观察范围", None, "INV-2"),
        ),
        base_decision(),
    )
    assert not verdict.automatic
    assert verdict.decision.term == Term.WAIT
    assert verdict.decision.reason == "争议回单去向超出评分范围"
    assert verdict.decision.risk is None


def test_diverging_scenarios_force_review():
    verdict = adjudicate(
        "甲",
        (
            scenario(Term.STANDARD, "余额已结清", 0.0),
            scenario(Term.WAIT, "高逾期概率", 1.0, "INV-2"),
        ),
        base_decision(),
    )
    assert not verdict.automatic
    assert verdict.decision.term == Term.WAIT
    assert verdict.decision.reason == "争议回单去向处置分歧"


def test_dispatch_keeps_forced_review_waiting_when_seats_run_out():
    vintages = [
        Vintage("甲", "商贸", date(2026, 8, 1), (100, 0, 0, 200), (0,) * 6, 0),
        Vintage("乙", "商贸", date(2026, 8, 1), (100, 0, 0, 150), (0,) * 6, 0),
    ]
    scores = [
        DebtorScore("甲", 0.55, 0.9, 0, "可评分", ()),
        DebtorScore("乙", 0.55, 0.3, 0, "可评分", ()),
    ]
    ruling = Decision("乙", Term.WAIT, "争议回单去向处置分歧", None, 150, 250, 0.55, None)
    sheet = dispatch(vintages, scores, ReviewPolicy(0), {"乙": ruling})
    waiting = {row.debtor: row for row in sheet.decisions}
    assert waiting["乙"].term == Term.WAIT
    assert waiting["乙"].seat is None
    assert sheet.open_seats == 0


def test_dispatch_rejects_rulings_outside_the_book():
    vintages = [Vintage("甲", "商贸", date(2026, 8, 1), (100, 0, 0, 0), (0,) * 6, 0)]
    scores = [DebtorScore("甲", 0.5, 0.4, 0, "可评分", ())]
    with pytest.raises(ValueError, match="评分册外"):
        dispatch(vintages, scores, ReviewPolicy(1), {"丙": base_decision()})


def test_sample_consensus_auto_decides_and_divergence_waits():
    ledger, verdicts = sample_verdicts()
    assert verdicts["开发区建材"].automatic
    assert verdicts["开发区建材"].decision.term == Term.STANDARD
    assert not verdicts["临港包装"].automatic
    assert verdicts["临港包装"].decision.term == Term.WAIT
    assert verdicts["临港包装"].decision.risk is None
    assert verdicts["宝泉设备"].decision.term == Term.WAIT
    assert ledger.received == sum(
        entry.applied
        for state in ledger.statements
        for entry in state.entries
    )


def test_sample_projection_never_changes_actual_statements():
    ledger, verdicts = sample_verdicts()
    disputed = {"RC-DSP-1", "RC-DSP-2"}
    assert disputed <= {row.receipt for row in ledger.disputes}
    flagged = {row.receipt: row.flag for row in ledger.custody}
    assert all(flagged[receipt] == CashDisposition.AMBIGUOUS for receipt in disputed)
    posted = {
        entry.receipt
        for state in ledger.statements
        for entry in state.entries
    }
    assert not disputed & posted


def test_scenario_limit_beyond_combinations_forces_review():
    _, verdicts = sample_verdicts(limit=1)
    assert not verdicts["临港包装"].automatic
    assert verdicts["临港包装"].decision.reason == "争议回单去向组合超出推演上限"
    assert verdicts["临港包装"].decision.term == Term.WAIT
