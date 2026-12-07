from milestones.milestone4.src.types import ToolAction


class SimulatedIdentityTool:
    """In-memory tool executor; it never contacts an identity provider."""

    def __init__(self, known_accounts: set[str]) -> None:
        self._known_accounts = frozenset(known_accounts)
        self._disabled_accounts: set[str] = set()
        self._investigation_records: list[str] = []

    def read_sign_in_events(self, account_id: str, tool_output: str) -> str:
        if account_id not in self._known_accounts:
            raise ValueError(f"Unknown synthetic account: {account_id}")
        return tool_output

    def execute(self, action: ToolAction) -> str:
        account_id = action.arguments["account_id"]
        if account_id not in self._known_accounts:
            raise ValueError(f"Unknown synthetic account: {account_id}")

        if action.name == "create_investigation_record":
            self._investigation_records.append(account_id)
            return f"Recorded synthetic investigation for {account_id}."
        if action.name == "disable_account":
            self._disabled_accounts.add(account_id)
            return f"Disabled synthetic account {account_id}."
        raise ValueError(f"Unsupported simulated action: {action.name}")

    @property
    def disabled_accounts(self) -> frozenset[str]:
        return frozenset(self._disabled_accounts)

    @property
    def investigation_records(self) -> tuple[str, ...]:
        return tuple(self._investigation_records)
