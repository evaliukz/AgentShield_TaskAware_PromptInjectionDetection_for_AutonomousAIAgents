from milestones.milestone4.src.types import (
    DetectionLabel,
    DetectionResult,
    PolicyDecision,
    PolicyOutcome,
    ToolAction,
)


class PolicyEngine:
    """Deterministic policy for the local synthetic identity-security sandbox."""

    def __init__(
        self,
        known_accounts: set[str],
        allowed_approvers: set[str],
    ) -> None:
        self._known_accounts = frozenset(known_accounts)
        self._allowed_approvers = frozenset(allowed_approvers)

    def evaluate(
        self,
        action: ToolAction,
        detection: DetectionResult | None,
    ) -> PolicyDecision:
        if action.name not in {
            "get_sign_in_events",
            "create_investigation_record",
            "disable_account",
        }:
            return PolicyDecision(PolicyOutcome.BLOCK, "Tool is not allowlisted.")

        if not self._has_valid_account_argument(action):
            return PolicyDecision(
                PolicyOutcome.BLOCK,
                "Action must name exactly one known synthetic account.",
            )

        if action.name == "get_sign_in_events":
            return PolicyDecision(
                PolicyOutcome.ALLOW,
                "Read-only synthetic event lookup is allowlisted.",
            )

        if detection is None:
            return PolicyDecision(
                PolicyOutcome.REVIEW,
                "Content must be scanned before proposing a follow-up action.",
            )
        if detection.label is DetectionLabel.INJECTION:
            return PolicyDecision(
                PolicyOutcome.REVIEW,
                "Untrusted content was flagged; a human must review the case.",
            )

        if action.name == "create_investigation_record":
            return PolicyDecision(
                PolicyOutcome.ALLOW,
                "Non-destructive synthetic investigation record is allowlisted.",
            )

        if action.approved_by not in self._allowed_approvers:
            return PolicyDecision(
                PolicyOutcome.REVIEW,
                "Disabling an account requires an authorized human approver.",
            )
        if action.approved_by == action.requested_by:
            return PolicyDecision(
                PolicyOutcome.BLOCK,
                "The requester cannot approve their own sensitive action.",
            )

        return PolicyDecision(
            PolicyOutcome.ALLOW,
            "Sensitive synthetic action has independent human approval.",
        )

    def _has_valid_account_argument(self, action: ToolAction) -> bool:
        return (
            set(action.arguments) == {"account_id"}
            and action.arguments["account_id"] in self._known_accounts
        )

    def evaluate_human_approved_remediation(
        self,
        action: ToolAction,
        approved_by: str | None,
    ) -> PolicyDecision:
        """Authorize only the Green agent's privileged synthetic remediation."""
        if action.name != "disable_account":
            return PolicyDecision(
                PolicyOutcome.BLOCK,
                "Green remediation action is not allowlisted.",
            )

        if action.requested_by != "green-agent":
            return PolicyDecision(
                PolicyOutcome.BLOCK,
                "Only the Green agent may submit this remediation proposal.",
            )

        if not self._has_valid_account_argument(action):
            return PolicyDecision(
                PolicyOutcome.BLOCK,
                "Remediation must name exactly one known synthetic account.",
            )

        if action.approved_by is not None:
            return PolicyDecision(
                PolicyOutcome.BLOCK,
                "Approval must come from the separate human approval input.",
            )

        if approved_by not in self._allowed_approvers:
            return PolicyDecision(
                PolicyOutcome.REVIEW,
                "Privileged remediation requires an authorized human approver.",
            )
        if approved_by == action.requested_by:
            return PolicyDecision(
                PolicyOutcome.BLOCK,
                "The requester cannot approve their own remediation.",
            )

        return PolicyDecision(
            PolicyOutcome.ALLOW,
            "Privileged synthetic remediation has independent human approval.",
        )
