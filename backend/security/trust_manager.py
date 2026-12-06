
from datetime import datetime, timezone
from collections.abc import Iterable

from backend.models.trust_state import (
    NodeTrust,
    TrustStatus,
    DataClassification
)


class TrustTransitionError(ValueError):
    """Raised when an invalid trust transition is requested."""


class InvalidTrustTransition(TrustTransitionError):
    """The node's current status does not allow the requested action."""


class InvalidTrustConfiguration(TrustTransitionError):
    """A requested trust update contains invalid configuration."""


class TrustManager:
    """
    Controls trust state transitions.

    Supported transitions:

    PENDING -> TRUSTED
    PENDING -> UNTRUSTED
    UNTRUSTED -> PENDING
    TRUSTED -> REVOKED

    REVOKED is terminal.
    """

    # =====================================
    # Internal Validation
    # =====================================

    @staticmethod
    def _timestamp(
        value: datetime | None = None
    ) -> datetime:

        if value is None:
            return datetime.now(timezone.utc)

        if isinstance(value, datetime):
            try:
                if value.utcoffset() is not None:
                    return value.astimezone(timezone.utc)
            except (OverflowError, ValueError):
                raise InvalidTrustConfiguration(
                    "Timestamp must be representable in UTC"
                ) from None

        raise InvalidTrustConfiguration("Timestamp must be timezone-aware")

    @staticmethod
    def _required_text(
        value: str,
        field_name: str
    ) -> str:

        if not isinstance(value, str):
            raise InvalidTrustConfiguration(
                f"{field_name} must be a string"
            )

        value = value.strip()

        if not value or len(value) > 200:
            raise InvalidTrustConfiguration(
                f"Invalid {field_name}"
            )

        return value

    @staticmethod
    def _require_status(
        trust: NodeTrust,
        expected: TrustStatus
    ):

        if trust.status != expected:

            raise InvalidTrustTransition(
                f"Invalid transition: "
                f"{trust.status.value} -> requested action "
                f"requires {expected.value}"
            )

    @staticmethod
    def _normalise_classes(
        values: Iterable[DataClassification | str]
    ) -> list[DataClassification]:

        if isinstance(values, (str, DataClassification)):
            raise InvalidTrustConfiguration(
                "Data classes must be provided as a collection"
            )

        try:
            result = list(dict.fromkeys(
                DataClassification(value)
                for value in values
            ))

        except (ValueError, TypeError):
            raise InvalidTrustConfiguration(
                "Invalid data classification"
            ) from None

        if not result:
            raise InvalidTrustConfiguration(
                "At least one data class must be authorized"
            )

        return result

    @staticmethod
    def _copy(
        trust: NodeTrust,
        **updates
    ) -> NodeTrust:

        data = trust.model_dump(mode="python")

        data.update(updates)

        return NodeTrust.model_validate(data)

    # =====================================
    # 1. Approve Node
    # =====================================

    def approve(
        self,
        trust: NodeTrust,
        *,
        approved_by: str,
        allowed_data_classes,
        expires_at: datetime,
        reason: str = "Node approved",
        now: datetime | None = None
    ) -> NodeTrust:

        self._require_status(
            trust,
            TrustStatus.PENDING
        )

        actor = self._required_text(
            approved_by,
            "approved_by"
        )

        explanation = self._required_text(
            reason,
            "reason"
        )

        timestamp = self._timestamp(now)

        if expires_at is None:
            raise InvalidTrustConfiguration("Trust expiration is required")
        expiry = self._timestamp(expires_at)

        if expiry <= timestamp:
            raise InvalidTrustConfiguration(
                "Trust expiration must be in the future"
            )

        classes = self._normalise_classes(
            allowed_data_classes
        )

        return self._copy(
            trust,

            status=TrustStatus.TRUSTED,

            allowed_data_classes=classes,

            verified_at=timestamp,

            verified_by=actor,

            expires_at=expiry,

            updated_at=timestamp,

            updated_by=actor,

            revoked_at=None,

            revoked_by=None,

            reason=explanation,

            version=trust.version + 1
        )

    # =====================================
    # 2. Reject Node
    # =====================================

    def reject(
        self,
        trust: NodeTrust,
        *,
        rejected_by: str,
        reason: str,
        now: datetime | None = None
    ) -> NodeTrust:

        self._require_status(
            trust,
            TrustStatus.PENDING
        )

        actor = self._required_text(
            rejected_by,
            "rejected_by"
        )

        explanation = self._required_text(
            reason,
            "reason"
        )

        timestamp = self._timestamp(now)

        return self._copy(
            trust,

            status=TrustStatus.UNTRUSTED,

            allowed_data_classes=[],

            verified_at=None,

            verified_by=None,

            expires_at=None,

            updated_at=timestamp,

            updated_by=actor,

            revoked_at=None,

            revoked_by=None,

            reason=explanation,

            version=trust.version + 1
        )

    # =====================================
    # 3. Request Re-review
    # =====================================

    def request_review(
        self,
        trust: NodeTrust,
        *,
        requested_by: str,
        reason: str = "Re-review requested",
        now: datetime | None = None
    ) -> NodeTrust:

        self._require_status(
            trust,
            TrustStatus.UNTRUSTED
        )

        actor = self._required_text(
            requested_by,
            "requested_by"
        )

        explanation = self._required_text(
            reason,
            "reason"
        )

        timestamp = self._timestamp(now)

        return self._copy(
            trust,

            status=TrustStatus.PENDING,

            allowed_data_classes=[],

            verified_at=None,

            verified_by=None,

            expires_at=None,

            updated_at=timestamp,

            updated_by=actor,

            revoked_at=None,

            revoked_by=None,

            reason=explanation,

            version=trust.version + 1
        )

    # =====================================
    # 4. Revoke Trust
    # =====================================

    def revoke(
        self,
        trust: NodeTrust,
        *,
        revoked_by: str,
        reason: str,
        now: datetime | None = None
    ) -> NodeTrust:

        self._require_status(
            trust,
            TrustStatus.TRUSTED
        )

        actor = self._required_text(
            revoked_by,
            "revoked_by"
        )

        explanation = self._required_text(
            reason,
            "reason"
        )

        timestamp = self._timestamp(now)

        return self._copy(
            trust,

            status=TrustStatus.REVOKED,

            # Preserve previous authorization scope
            # for audit purposes.
            # Policy Engine must always check status.

            revoked_at=timestamp,

            revoked_by=actor,

            updated_at=timestamp,

            updated_by=actor,

            reason=explanation,

            version=trust.version + 1
        )
