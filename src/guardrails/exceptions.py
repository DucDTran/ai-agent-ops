from __future__ import annotations


class GuardrailViolation(ValueError):
    pass


class InvalidCustomerIdError(GuardrailViolation):
    pass


class DiscountPolicyViolationError(GuardrailViolation):
    pass


class InvalidItemCodeError(GuardrailViolation):
    pass

