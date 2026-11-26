from dataclasses import replace
from itertools import product
from ..aging_features.engine import aggregate
from ..repayment_clock.engine import project
from ..term_scorecard.engine import predict
from .contracts import DisputeVerdict, Scenario, Term
from .engine import preliminary

SCENARIO_LIMIT = 64


def involved_debtors(disputes, bills):
    owners = {bill.number: bill.debtor for bill in bills}
    involved = {}
    for dispute in disputes:
        for debtor in sorted(
            {owners.get(transfer.invoice) for transfer in dispute.transfers} - {None}
        ):
            involved.setdefault(debtor, []).append(dispute)
    return {debtor: tuple(group) for debtor, group in sorted(involved.items())}


def combinations(disputes):
    """每种可能只认一个去向：逐争议回单枚举候选转账的组合。"""
    return tuple(product(*(dispute.transfers for dispute in disputes)))


def combination_count(disputes):
    count = 1
    for dispute in disputes:
        count *= len(dispute.transfers)
    return count


def adjudicate(debtor, scenarios, base_decision):
    """各情形都可评分且处置相同才采用共同处置，否则待复核。"""
    terms = {row.term for row in scenarios}
    scoreable = all(row.probability is not None for row in scenarios)
    if scoreable and len(terms) == 1:
        reasons = {row.reason for row in scenarios}
        reason = (
            f"争议回单各去向一致：{next(iter(reasons))}"
            if len(reasons) == 1
            else "争议回单各去向处置一致"
        )
        decision = replace(
            base_decision,
            term=scenarios[0].term,
            reason=reason,
            risk=max(row.probability for row in scenarios),
        )
        return DisputeVerdict(debtor, True, decision, scenarios)
    reason = "争议回单去向处置分歧" if scoreable else "争议回单去向超出评分范围"
    decision = replace(base_decision, term=Term.WAIT, reason=reason, risk=None)
    return DisputeVerdict(debtor, False, decision, scenarios)


def evaluate(bills, ledger, vintages, scores, card, policy, as_of, limit=SCENARIO_LIMIT):
    """对争议回单涉及的经销商逐情形推演抵扣并重算逾期风险；实账不变。"""
    if not ledger.disputes:
        return {}
    baseline_vintages = {row.debtor: row for row in vintages}
    baseline_scores = {row.debtor: row for row in scores}
    verdicts = {}
    for debtor, group in involved_debtors(ledger.disputes, bills).items():
        base_decision = preliminary(
            baseline_vintages[debtor], baseline_scores[debtor], policy
        )
        if combination_count(group) > limit:
            decision = replace(
                base_decision,
                term=Term.WAIT,
                reason="争议回单去向组合超出推演上限",
                risk=None,
            )
            verdicts[debtor] = DisputeVerdict(debtor, False, decision, ())
            continue
        combos = combinations(group)
        scenarios = []
        for combo in combos:
            projection = project(bills, ledger, combo)
            simulated = aggregate(bills, projection.statements, as_of)
            vintage = next(row for row in simulated if row.debtor == debtor)
            score = predict(card, vintage)
            decision = preliminary(vintage, score, policy)
            scenarios.append(
                Scenario(
                    tuple((transfer.receipt, transfer.invoice) for transfer in combo),
                    decision.term,
                    decision.reason,
                    score.probability,
                )
            )
        verdicts[debtor] = adjudicate(debtor, tuple(scenarios), base_decision)
    return verdicts


def evidence(verdicts):
    records = []
    for debtor, verdict in sorted(verdicts.items()):
        if not verdict.scenarios:
            records.append(
                {
                    "经销商": debtor,
                    "情形": 1,
                    "去向": "组合超出推演上限",
                    "推演处置": None,
                    "逾期概率": None,
                    "结论": "待复核",
                }
            )
            continue
        for index, scenario in enumerate(verdict.scenarios, 1):
            records.append(
                {
                    "经销商": debtor,
                    "情形": index,
                    "去向": "、".join(
                        f"{receipt}→{invoice}" for receipt, invoice in scenario.legs
                    ),
                    "推演处置": scenario.term,
                    "逾期概率": (
                        round(scenario.probability, 5)
                        if scenario.probability is not None
                        else None
                    ),
                    "结论": "共同处置" if verdict.automatic else "待复核",
                }
            )
    return {
        "records": records,
        "自动定账期（户）": sum(verdict.automatic for verdict in verdicts.values()),
        "待复核（户）": sum(not verdict.automatic for verdict in verdicts.values()),
    }
